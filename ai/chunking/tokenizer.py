"""
Hugging Face AutoTokenizer wrapper for sentence-transformers/all-MiniLM-L6-v2.

Strictly loads ONLY tokenizer and lightweight configuration JSON files
(no embedding model weights, no PyTorch, no remote code execution).
Caches locally in storage/tokenizer_cache/ and supports offline reuse.
"""

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ai.chunking.models import (
    DEFAULT_EFFECTIVE_MAX_SEQ_LENGTH,
    DEFAULT_TOKENIZER_ID,
    TokenInfo,
    TokenizationResult,
)


class TokenizerInitializationError(Exception):
    """Raised when the Hugging Face tokenizer cannot be loaded or initialized."""


class MiniLMTokenizerManager:
    """Thread-safe singleton manager for the MiniLM WordPiece tokenizer."""

    def __init__(
        self,
        model_id: str = DEFAULT_TOKENIZER_ID,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._tokenizer = None
        self._revision: str = "unknown"
        self._cold_load_ms: Optional[float] = None
        self._embedding_effective_max_length: int = DEFAULT_EFFECTIVE_MAX_SEQ_LENGTH
        self._advertised_max_length: int = 512

    def _resolve_cache_dir(self) -> Path:
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return self.cache_dir
        default_dir = Path(__file__).resolve().parents[2] / "storage" / "tokenizer_cache"
        default_dir.mkdir(parents=True, exist_ok=True)
        return default_dir

    def _inspect_config_files(self, cache_path: Path) -> None:
        """
        Download/read ONLY small JSON config files (never model weights)
        to extract the resolved commit revision and embedding model max_seq_length.
        """
        try:
            from huggingface_hub import hf_hub_download
        except Exception:
            return

        # Try offline cache first, then hub download for tiny JSON files only
        for local_only in (True, False):
            try:
                cfg_path = hf_hub_download(
                    repo_id=self.model_id,
                    filename="config.json",
                    cache_dir=str(cache_path),
                    local_files_only=local_only,
                )
                cfg_data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                if isinstance(cfg_data.get("max_position_embeddings"), int):
                    self._advertised_max_length = cfg_data["max_position_embeddings"]

                # Extract resolved revision hash from HF cache snapshot path
                parts = Path(cfg_path).parts
                if "snapshots" in parts:
                    snap_idx = parts.index("snapshots")
                    if snap_idx + 1 < len(parts):
                        self._revision = parts[snap_idx + 1]

                # sentence_bert_config.json holds SentenceTransformers effective max_seq_length (256)
                sbert_path = hf_hub_download(
                    repo_id=self.model_id,
                    filename="sentence_bert_config.json",
                    cache_dir=str(cache_path),
                    local_files_only=local_only,
                )
                sbert_data = json.loads(Path(sbert_path).read_text(encoding="utf-8"))
                if isinstance(sbert_data.get("max_seq_length"), int):
                    self._embedding_effective_max_length = sbert_data["max_seq_length"]
                return
            except Exception:
                if not local_only:
                    return

    def get_tokenizer(self):
        """Load the fast WordPiece tokenizer once (offline-first if cached)."""
        if self._tokenizer is not None:
            return self._tokenizer

        with self._lock:
            if self._tokenizer is not None:
                return self._tokenizer

            started = time.perf_counter()
            cache_path = self._resolve_cache_dir()

            try:
                from transformers import AutoTokenizer
            except Exception as exc:
                raise TokenizerInitializationError(
                    f"Failed to import Hugging Face transformers AutoTokenizer: {exc}"
                ) from exc

            last_exc: Optional[Exception] = None
            tokenizer = None
            # Try local cache first so offline execution works seamlessly
            for local_only in (True, False):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_id,
                        use_fast=True,
                        trust_remote_code=False,
                        cache_dir=str(cache_path),
                        local_files_only=local_only,
                    )
                    break
                except Exception as exc:
                    last_exc = exc

            if tokenizer is None:
                raise TokenizerInitializationError(
                    f"Unable to initialize tokenizer '{self.model_id}' from cache or Hub: {last_exc}"
                )

            self._inspect_config_files(cache_path)
            if (
                isinstance(getattr(tokenizer, "model_max_length", None), int)
                and tokenizer.model_max_length < 100000
            ):
                self._advertised_max_length = tokenizer.model_max_length

            self._cold_load_ms = round((time.perf_counter() - started) * 1000, 3)
            self._tokenizer = tokenizer
            return self._tokenizer

    def is_loaded(self) -> bool:
        return self._tokenizer is not None

    def get_cache_size_bytes(self) -> int:
        cache_path = self._resolve_cache_dir()
        total = 0
        for item in cache_path.rglob("*"):
            if item.is_file() and item.name != ".gitkeep":
                total += item.stat().st_size
        return total

    def get_info(self) -> Dict[str, Any]:
        tok = self.get_tokenizer()
        special_map = {
            name: {
                "token": getattr(tok, f"{name}_token", None),
                "id": getattr(tok, f"{name}_token_id", None),
            }
            for name in ("cls", "sep", "pad", "unk", "mask")
        }
        return {
            "model_identifier": self.model_id,
            "tokenizer_revision": self._revision,
            "tokenizer_class": tok.__class__.__name__,
            "tokenizer_algorithm": "WordPiece",
            "is_fast": bool(getattr(tok, "is_fast", False)),
            "vocab_size": int(tok.vocab_size),
            "special_tokens": special_map,
            "all_special_tokens": list(tok.all_special_tokens),
            "all_special_ids": list(tok.all_special_ids),
            "tokenizer_advertised_max_length": int(self._advertised_max_length),
            "embedding_effective_max_length": int(self._embedding_effective_max_length),
            "max_content_tokens_without_special": int(
                self._embedding_effective_max_length - 2
            ),
            "cold_load_time_ms": self._cold_load_ms,
            "cache_size_bytes": self.get_cache_size_bytes(),
            "offline_cached": self.get_cache_size_bytes() > 0,
            "language_suitability_note": (
                "Trained primarily on English corpora (BERT WordPiece uncased 30,522-token vocab); "
                "non-English scripts or domain-specific codes fragment into more subword tokens."
            ),
        }

    def encode_with_offsets(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> Tuple[List[int], List[str], List[Tuple[int, int]]]:
        """Encode text into token IDs, token strings, and character offsets without truncation."""
        tok = self.get_tokenizer()
        if not text:
            if add_special_tokens:
                encoded = tok(
                    "",
                    add_special_tokens=True,
                    return_offsets_mapping=True,
                    truncation=False,
                )
                ids = list(encoded["input_ids"])
                tokens = tok.convert_ids_to_tokens(ids)
                offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
                return ids, tokens, offsets
            return [], [], []

        encoded = tok(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
            truncation=False,
        )
        ids = [int(i) for i in encoded["input_ids"]]
        tokens = tok.convert_ids_to_tokens(ids)
        offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
        return ids, tokens, offsets

    def count_tokens(self, text: str, add_special_tokens: bool = False) -> int:
        """Count exact model tokens (never uses whitespace splitting)."""
        ids, _, _ = self.encode_with_offsets(text, add_special_tokens=add_special_tokens)
        return len(ids)

    def decode_tokens(
        self, token_ids: List[int], skip_special_tokens: bool = True
    ) -> str:
        tok = self.get_tokenizer()
        return tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def inspect_text(
        self, text: str, include_special_tokens: bool = False
    ) -> TokenizationResult:
        """Tokenize text and return full educational diagnostics and latency."""
        started = time.perf_counter()
        tok = self.get_tokenizer()

        ids, tokens, offsets = self.encode_with_offsets(
            text, add_special_tokens=include_special_tokens
        )
        special_id_set = set(tok.all_special_ids)
        token_items = [
            TokenInfo(
                index=idx,
                token=t,
                token_id=tid,
                char_start=off[0],
                char_end=off[1],
                is_special=(tid in special_id_set),
            )
            for idx, (t, tid, off) in enumerate(zip(tokens, ids, offsets))
        ]

        decoded = self.decode_tokens(ids, skip_special_tokens=True)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

        info = self.get_info()
        return TokenizationResult(
            text=text,
            char_count=len(text),
            word_count=len(text.split()) if text.strip() else 0,
            token_count=len(ids),
            tokens=tokens,
            token_ids=ids,
            offsets=offsets,
            special_tokens=info["special_tokens"],
            vocab_size=info["vocab_size"],
            model_identifier=self.model_id,
            tokenizer_revision=self._revision,
            tokenizer_algorithm="WordPiece",
            model_advertised_max_length=self._advertised_max_length,
            embedding_effective_max_length=self._embedding_effective_max_length,
            is_fast=info["is_fast"],
            decoded_text=decoded,
            latency_ms=elapsed_ms,
            token_items=token_items,
        )

    def demonstrate_padding_and_truncation(
        self, text: str, demo_max_length: int = 12
    ) -> Dict[str, Any]:
        """
        Educational demo ONLY showing how fixed-batch padding & truncation work.
        Never used on the primary policy corpus.
        """
        tok = self.get_tokenizer()
        unpadded = tok(text, add_special_tokens=True, truncation=False)
        padded_trunc = tok(
            text,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=demo_max_length,
        )
        return {
            "demo_max_length": demo_max_length,
            "original_token_count_with_special": len(unpadded["input_ids"]),
            "truncated": len(unpadded["input_ids"]) > demo_max_length,
            "padded_token_ids": list(padded_trunc["input_ids"]),
            "padded_tokens": tok.convert_ids_to_tokens(padded_trunc["input_ids"]),
            "attention_mask": list(padded_trunc["attention_mask"]),
            "decoded_after_truncation": tok.decode(
                padded_trunc["input_ids"], skip_special_tokens=True
            ),
        }


_DEFAULT_MANAGER: Optional[MiniLMTokenizerManager] = None
_DEFAULT_LOCK = threading.Lock()


def get_tokenizer_manager(
    cache_dir: Optional[Path] = None,
) -> MiniLMTokenizerManager:
    """Return shared singleton tokenizer manager."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_MANAGER is None:
                _DEFAULT_MANAGER = MiniLMTokenizerManager(cache_dir=cache_dir)
    return _DEFAULT_MANAGER

