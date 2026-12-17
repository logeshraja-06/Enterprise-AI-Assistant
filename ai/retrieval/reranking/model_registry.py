"""Thread-safe singleton loader & lifecycle manager for CrossEncoder (`ms-marco-MiniLM-L6-v2`)."""

from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

from ai.embeddings.model_loader import EmbeddingModelError, resolve_device
from ai.retrieval.reranking.config import (
    DEFAULT_RERANKER_LICENSE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_ID,
    PINNED_RERANKER_REVISION,
)


class RerankerModelError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class CrossEncoderModelManager:
    """Manages singleton loading, offline fallback, device resolution & inspection of CrossEncoder."""

    def __init__(
        self,
        cache_dir: Path,
        model_id: str = DEFAULT_RERANKER_MODEL_ID,
        revision: str = PINNED_RERANKER_REVISION,
        device_preference: str = "cpu",
        max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_id = model_id
        self.revision = revision
        self.device_preference = (device_preference or "cpu").lower()
        self.max_length = int(max_length)
        self._lock = threading.Lock()
        self._inference_sem = threading.BoundedSemaphore(1)
        self._model: Any = None
        self._active_device: Optional[str] = None
        self._load_time_ms: Optional[float] = None
        self._loaded_offline: Optional[bool] = None
        self._last_error: Optional[str] = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self, device_override: Optional[str] = None) -> Any:
        pref = (device_override or self.device_preference).lower()
        try:
            dev_info = resolve_device(pref)
        except EmbeddingModelError as exc:
            raise RerankerModelError(exc.code, exc.message, exc.status_code) from exc
        target_dev = dev_info["device"]

        with self._lock:
            if self._model is not None:
                if self._active_device == target_dev:
                    return self._model
                # Move existing model cleanly between CPU/CUDA if caller overrides device
                try:
                    self._model.model.to(target_dev)
                    self._active_device = target_dev
                    return self._model
                except Exception:
                    self._model = None

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            from sentence_transformers import CrossEncoder

            loaded_offline = True
            try:
                model = CrossEncoder(
                    self.model_id,
                    revision=self.revision,
                    max_length=self.max_length,
                    device=target_dev,
                    cache_folder=str(self.cache_dir),
                    trust_remote_code=False,
                    local_files_only=True,
                )
            except Exception:
                loaded_offline = False
                try:
                    model = CrossEncoder(
                        self.model_id,
                        revision=self.revision,
                        max_length=self.max_length,
                        device=target_dev,
                        cache_folder=str(self.cache_dir),
                        trust_remote_code=False,
                        local_files_only=False,
                    )
                except Exception as exc:
                    self._last_error = str(exc)
                    raise RerankerModelError(
                        "RERANKER_LOAD_FAILED",
                        f"Failed to load CrossEncoder '{self.model_id}': {exc}",
                        status_code=503,
                    ) from exc

            model.model.eval()
            for p in model.model.parameters():
                p.requires_grad_(False)

            self._model = model
            self._active_device = target_dev
            self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._loaded_offline = loaded_offline
            self._last_error = None
            return self._model

    def status(self) -> Dict[str, Any]:
        params_count = None
        num_layers = None
        if self._model is not None:
            try:
                params_count = sum(p.numel() for p in self._model.model.parameters())
                num_layers = getattr(self._model.model.config, "num_hidden_layers", None)
            except Exception:
                pass
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "license": DEFAULT_RERANKER_LICENSE,
            "loaded": self._model is not None,
            "active_device": self._active_device,
            "configured_device": self.device_preference,
            "max_length": self.max_length,
            "loaded_offline": self._loaded_offline,
            "load_time_ms": self._load_time_ms,
            "parameter_count": params_count,
            "num_hidden_layers": num_layers,
            "last_error": self._last_error,
            "role_note": "Pairwise relevance reranker only (not an embedding model or entailment proof).",
        }


_REGISTRY_LOCK = threading.Lock()
_RERANKER_MANAGER: Optional[CrossEncoderModelManager] = None


def get_reranker_model_manager(
    cache_dir: Path,
    model_id: str = DEFAULT_RERANKER_MODEL_ID,
    revision: str = PINNED_RERANKER_REVISION,
    device_preference: str = "cpu",
    max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
) -> CrossEncoderModelManager:
    global _RERANKER_MANAGER
    with _REGISTRY_LOCK:
        if (
            _RERANKER_MANAGER is None
            or _RERANKER_MANAGER.cache_dir != Path(cache_dir)
            or _RERANKER_MANAGER.model_id != model_id
            or _RERANKER_MANAGER.revision != revision
        ):
            _RERANKER_MANAGER = CrossEncoderModelManager(
                cache_dir=Path(cache_dir),
                model_id=model_id,
                revision=revision,
                device_preference=device_preference,
                max_length=max_length,
            )
        return _RERANKER_MANAGER

