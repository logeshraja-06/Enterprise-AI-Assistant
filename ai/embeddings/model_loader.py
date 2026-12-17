"""
Thread-safe singleton loader and lifecycle manager for SentenceTransformer
(`sentence-transformers/all-MiniLM-L6-v2`).

- Loads once per process, enforces model.eval() + requires_grad_(False).
- Bounds concurrent inference requests with a semaphore.
- Supports configurable device selection: 'auto', 'cpu', 'cuda'.
- Prefers safetensors, disables trust_remote_code, caches in storage/model_cache/,
  and supports offline loading once downloaded.
"""

from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Optional

from ai.embeddings.config import (
    DEFAULT_EMBEDDING_MODEL_ID,
    PINNED_MODEL_REVISION,
)


class EmbeddingModelError(Exception):
    """Structured error raised when model loading, device selection, or inference fails."""

    def __init__(self, code: str, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def resolve_device(preference: str = "auto") -> Dict[str, Any]:
    """Resolve target PyTorch device ('cpu' or 'cuda') safely without fabricating GPU support."""
    pref = (preference or "auto").lower()
    if pref not in ("auto", "cpu", "cuda"):
        raise EmbeddingModelError(
            "INVALID_DEVICE",
            f"Unsupported device preference '{preference}'. Use 'auto', 'cpu', or 'cuda'.",
            status_code=400,
        )

    try:
        import torch
    except Exception as exc:
        if pref == "cuda":
            raise EmbeddingModelError(
                "PYTORCH_UNAVAILABLE",
                f"PyTorch could not be imported: {exc}",
                status_code=503,
            ) from exc
        return {
            "device": "cpu",
            "cuda_available": False,
            "fallback_reason": f"PyTorch unavailable ({exc})",
            "torch_version": None,
            "cuda_runtime_version": None,
            "gpu_name": None,
            "vram_total_mib": None,
        }

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    vram_total_mib: Optional[int] = None
    if cuda_ok:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_mib = int(round(props.total_memory / (1024 * 1024)))
        except Exception:
            pass

    if pref == "cuda" and not cuda_ok:
        raise EmbeddingModelError(
            "CUDA_UNAVAILABLE",
            "CUDA device was explicitly requested, but torch.cuda.is_available() is False.",
            status_code=503,
        )

    resolved = "cuda" if (pref == "cuda" or (pref == "auto" and cuda_ok)) else "cpu"
    fallback_reason = None
    if pref == "auto" and not cuda_ok:
        fallback_reason = "torch.cuda.is_available() returned False; falling back to CPU."

    return {
        "device": resolved,
        "cuda_available": cuda_ok,
        "fallback_reason": fallback_reason,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "vram_total_mib": vram_total_mib,
    }


class MiniLMEmbeddingModelManager:
    """Process-wide singleton manager for pretrained all-MiniLM-L6-v2 inference."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
        revision: str = PINNED_MODEL_REVISION,
        cache_dir: Optional[Path] = None,
        device_preference: str = "auto",
        max_concurrent_inference: int = 2,
    ) -> None:
        self.model_id = model_id
        self.pinned_revision = revision
        self.cache_dir = cache_dir
        self.device_preference = device_preference
        self._load_lock = threading.Lock()
        self._inference_semaphore = threading.Semaphore(max_concurrent_inference)

        self._model = None
        self._active_device: Optional[str] = None
        self._cold_load_ms: Optional[float] = None
        self._resolved_revision: Optional[str] = None
        self._load_error: Optional[str] = None
        self._loaded_from_offline_cache: bool = False

    def _resolve_cache_dir(self) -> Path:
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return self.cache_dir
        default_dir = Path(__file__).resolve().parents[2] / "storage" / "model_cache"
        default_dir.mkdir(parents=True, exist_ok=True)
        return default_dir

    def _get_snapshot_dir(self) -> Optional[Path]:
        cache_path = self._resolve_cache_dir()
        slug = f"models--{self.model_id.replace('/', '--')}"
        snap_root = cache_path / slug / "snapshots"
        if not snap_root.exists():
            return None
        pinned_snap = snap_root / self.pinned_revision
        if pinned_snap.exists():
            return pinned_snap
        snaps = [p for p in snap_root.iterdir() if p.is_dir()]
        return snaps[0] if snaps else None

    def get_cache_size_bytes(self) -> int:
        cache_path = self._resolve_cache_dir()
        total = 0
        for p in cache_path.rglob("*"):
            if p.is_file() and not p.is_symlink() and p.name != ".gitkeep":
                total += p.stat().st_size
        return total

    def get_weights_size_bytes(self) -> int:
        snap = self._get_snapshot_dir()
        if not snap:
            return 0
        safef = snap / "model.safetensors"
        if safef.exists():
            return safef.stat().st_size
        binf = snap / "pytorch_model.bin"
        if binf.exists():
            return binf.stat().st_size
        return 0

    def _extract_license_from_cache(self) -> str:
        snap = self._get_snapshot_dir()
        if not snap:
            return "unknown (model not yet cached)"
        readme = snap / "README.md"
        if readme.exists():
            text = readme.read_text(encoding="utf-8", errors="ignore")[:1500]
            m = re.search(r"license:\s*([A-Za-z0-9._-]+)", text, re.IGNORECASE)
            if m:
                return m.group(1)
        return "apache-2.0 (see model card)"

    def is_loaded(self) -> bool:
        return self._model is not None

    def get_model(self, requested_device: Optional[str] = None):
        """
        Lazily initialize and return the singleton SentenceTransformer model.

        If requested_device differs from the currently active device, moves the
        existing model instance cleanly instead of keeping duplicate copies on GPU.
        """
        dev_info = resolve_device(requested_device or self.device_preference)
        target_device = dev_info["device"]

        if self._model is not None:
            if self._active_device != target_device:
                with self._load_lock:
                    if self._model is not None and self._active_device != target_device:
                        import torch

                        self._model.to(target_device)
                        self._model.eval()
                        self._active_device = target_device
                        if target_device == "cpu" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            started = time.perf_counter()
            cache_path = self._resolve_cache_dir()

            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except Exception as exc:
                self._load_error = str(exc)
                raise EmbeddingModelError(
                    "DEPENDENCY_IMPORT_ERROR",
                    f"Failed to import torch or sentence_transformers: {exc}",
                    status_code=503,
                ) from exc

            model = None
            last_exc: Optional[Exception] = None
            offline_used = False

            # Try local cache first (offline), then official Hugging Face Hub download
            # (fetching only safetensors + config/tokenizer files, excluding onnx/openvino/bin bloat)
            for local_only in (True, False):
                try:
                    if not local_only:
                        from huggingface_hub import snapshot_download

                        snapshot_download(
                            repo_id=self.model_id,
                            revision=self.pinned_revision,
                            cache_dir=str(cache_path),
                            ignore_patterns=[
                                "onnx/*",
                                "openvino/*",
                                "pytorch_model.bin",
                                "rust_model.ot",
                                "tf_model.h5",
                                "flax_model.msgpack",
                            ],
                        )
                    model = SentenceTransformer(
                        self.model_id,
                        revision=self.pinned_revision,
                        device=target_device,
                        cache_folder=str(cache_path),
                        trust_remote_code=False,
                        local_files_only=True if not local_only else local_only,
                        model_kwargs={"use_safetensors": True},
                    )
                    offline_used = local_only
                    break
                except Exception as exc:
                    last_exc = exc

            if model is None:
                self._load_error = str(last_exc)
                raise EmbeddingModelError(
                    "MODEL_LOAD_FAILED",
                    f"Could not load '{self.model_id}' (rev {self.pinned_revision}): {last_exc}",
                    status_code=503,
                )

            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

            snap = self._get_snapshot_dir()
            self._resolved_revision = snap.name if snap else self.pinned_revision
            self._model = model
            self._active_device = target_device
            self._cold_load_ms = round((time.perf_counter() - started) * 1000, 3)
            self._loaded_from_offline_cache = offline_used
            self._load_error = None
            return self._model

    def inference_guard(self):
        """Context manager bounding concurrent model forward passes."""
        return self._inference_semaphore

    def get_status(self) -> Dict[str, Any]:
        dev = resolve_device(self.device_preference)
        return {
            "model_identifier": self.model_id,
            "pinned_revision": self.pinned_revision,
            "resolved_revision": self._resolved_revision,
            "loaded": self._model is not None,
            "active_device": self._active_device,
            "resolved_device": dev["device"],
            "device_preference": self.device_preference,
            "cuda_available": dev["cuda_available"],
            "torch_version": dev["torch_version"],
            "cuda_runtime_version": dev["cuda_runtime_version"],
            "gpu_name": dev["gpu_name"],
            "vram_total_mib": dev["vram_total_mib"],
            "fallback_reason": dev["fallback_reason"],
            "cold_load_time_ms": self._cold_load_ms,
            "loaded_from_offline_cache": self._loaded_from_offline_cache,
            "load_error": self._load_error,
        }

    def get_model_info(self, load_if_needed: bool = True) -> Dict[str, Any]:
        """Inspect actual model architecture, parameters, pooling, and cache metrics."""
        if load_if_needed and self._model is None:
            self.get_model()

        status = self.get_status()
        if self._model is None:
            return {
                **status,
                "architecture_details": None,
                "cache_size_bytes": self.get_cache_size_bytes(),
                "weights_size_bytes": self.get_weights_size_bytes(),
                "license": self._extract_license_from_cache(),
            }

        model = self._model
        transformer_mod = model[0]
        auto_model = transformer_mod.auto_model
        cfg = auto_model.config

        pooling_config: Dict[str, Any] = {}
        has_normalize_layer = False
        module_pipeline = []
        for idx, mod in enumerate(model):
            cls_name = mod.__class__.__name__
            module_pipeline.append(f"{idx}: {cls_name}")
            if cls_name == "Pooling":
                mod_cfg = mod.get_config_dict() if hasattr(mod, "get_config_dict") else {}
                p_mode = mod_cfg.get("pooling_mode") or getattr(mod, "pooling_mode", None)
                pooling_config = {
                    "pooling_mode": p_mode or (
                        "mean" if getattr(mod, "pooling_mode_mean_tokens", False) else "unknown"
                    ),
                    "pooling_mode_mean_tokens": bool(
                        p_mode == "mean" or getattr(mod, "pooling_mode_mean_tokens", False)
                    ),
                    "pooling_mode_cls_token": bool(
                        p_mode == "cls" or getattr(mod, "pooling_mode_cls_token", False)
                    ),
                    "pooling_mode_max_tokens": bool(
                        p_mode == "max" or getattr(mod, "pooling_mode_max_tokens", False)
                    ),
                    "word_embedding_dimension": int(
                        mod_cfg.get("word_embedding_dimension")
                        or getattr(mod, "word_embedding_dimension", cfg.hidden_size)
                    ),
                }
            if cls_name == "Normalize":
                has_normalize_layer = True

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        emb_dim = (
            model.get_embedding_dimension()
            if hasattr(model, "get_embedding_dimension")
            else model.get_sentence_embedding_dimension()
        )

        return {
            **status,
            "embedding_dimension": int(emb_dim),
            "effective_max_seq_length": int(model.max_seq_length),
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "architecture_details": {
                "model_type": getattr(cfg, "model_type", "bert"),
                "architectures": getattr(cfg, "architectures", []),
                "num_hidden_layers": int(cfg.num_hidden_layers),
                "num_attention_heads": int(cfg.num_attention_heads),
                "hidden_size": int(cfg.hidden_size),
                "intermediate_size": int(cfg.intermediate_size),
                "vocab_size": int(cfg.vocab_size),
                "max_position_embeddings": int(cfg.max_position_embeddings),
                "hidden_act": getattr(cfg, "hidden_act", "gelu"),
                "layer_norm_eps": float(getattr(cfg, "layer_norm_eps", 1e-12)),
                "module_pipeline": module_pipeline,
                "pooling": pooling_config,
                "has_l2_normalize_module": has_normalize_layer,
            },
            "cache_size_bytes": self.get_cache_size_bytes(),
            "weights_size_bytes": self.get_weights_size_bytes(),
            "offline_ready": self.get_weights_size_bytes() > 0,
            "license": self._extract_license_from_cache(),
            "limitations": [
                "English-centric training corpus; non-English text produces lower semantic fidelity.",
                "Effective maximum sequence length is 256 WordPiece tokens; longer passages require chunking.",
                "Vector similarity captures topical relatedness, not factual truth, numeric equality, or negation polarity.",
            ],
        }


_DEFAULT_EMBEDDING_MANAGER: Optional[MiniLMEmbeddingModelManager] = None
_DEFAULT_MANAGER_LOCK = threading.Lock()


def get_embedding_model_manager(
    cache_dir: Optional[Path] = None,
    device_preference: str = "auto",
) -> MiniLMEmbeddingModelManager:
    """Return process-wide singleton embedding model manager."""
    global _DEFAULT_EMBEDDING_MANAGER
    if _DEFAULT_EMBEDDING_MANAGER is None:
        with _DEFAULT_MANAGER_LOCK:
            if _DEFAULT_EMBEDDING_MANAGER is None:
                _DEFAULT_EMBEDDING_MANAGER = MiniLMEmbeddingModelManager(
                    cache_dir=cache_dir,
                    device_preference=device_preference,
                )
    return _DEFAULT_EMBEDDING_MANAGER

