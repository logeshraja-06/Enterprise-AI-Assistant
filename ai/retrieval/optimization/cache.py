"""Thread-safe bounded LRU + TTL cache with strict corpus-fingerprint invalidation."""

from collections import OrderedDict
import hashlib
import json
import threading
import time
from typing import Any, Dict, Optional


class _BoundedLRUTTLStore:
    """Thread-safe LRU + TTL store for a single cache namespace (never persists generated answers)."""

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 900.0) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._data: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.invalidations = 0

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            expires_at, val = item
            if now >= expires_at:
                del self._data[key]
                self.misses += 1
                self.evictions += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key: str, value: Any) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (expires_at, value)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self.evictions += 1

    def clear(self, count_as_invalidation: bool = False) -> int:
        with self._lock:
            n = len(self._data)
            self._data.clear()
            if count_as_invalidation and n > 0:
                self.invalidations += n
            return n

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._data),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "evictions": self.evictions,
                "invalidations": self.invalidations,
            }


class RetrievalCacheManager:
    """
    Coordinates bounded caches across query embeddings, dense results, sparse BM25 results,
    hybrid fusion rankings, and Cross-Encoder scores.
    Automatically flushes corpus-dependent caches whenever `corpus_fingerprint` changes.
    """

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 900.0) -> None:
        self._lock = threading.Lock()
        self._last_corpus_fingerprint: Optional[str] = None
        self.stores = {
            "query_embeddings": _BoundedLRUTTLStore(max_entries=max_entries, ttl_seconds=ttl_seconds),
            "dense_results": _BoundedLRUTTLStore(max_entries=max_entries, ttl_seconds=ttl_seconds),
            "sparse_results": _BoundedLRUTTLStore(max_entries=max_entries, ttl_seconds=ttl_seconds),
            "hybrid_results": _BoundedLRUTTLStore(max_entries=max_entries, ttl_seconds=ttl_seconds),
            "reranker_scores": _BoundedLRUTTLStore(max_entries=max_entries, ttl_seconds=ttl_seconds),
        }

    @staticmethod
    def build_key(**parts: Any) -> str:
        serialized = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def sync_corpus_fingerprint(self, corpus_fingerprint: str) -> bool:
        """Invalidate corpus-tied caches immediately if active documents/chunks mutated."""
        with self._lock:
            if self._last_corpus_fingerprint is None:
                self._last_corpus_fingerprint = corpus_fingerprint
                return False
            if self._last_corpus_fingerprint != corpus_fingerprint:
                for name in ("dense_results", "sparse_results", "hybrid_results", "reranker_scores"):
                    self.stores[name].clear(count_as_invalidation=True)
                self._last_corpus_fingerprint = corpus_fingerprint
                return True
            return False

    def get(self, namespace: str, key: str) -> Optional[Any]:
        return self.stores[namespace].get(key)

    def put(self, namespace: str, key: str, value: Any) -> None:
        self.stores[namespace].put(key, value)

    def clear_all(self, reason: str = "manual_clear") -> Dict[str, Any]:
        counts = {name: store.clear(count_as_invalidation=(reason == "corpus_changed")) for name, store in self.stores.items()}
        return {"cleared": True, "reason": reason, "cleared_entries": counts}

    def stats(self) -> Dict[str, Any]:
        return {
            "corpus_fingerprint": self._last_corpus_fingerprint,
            "caches": {name: store.stats() for name, store in self.stores.items()},
            "security_note": "Local development caches only; never caches final generated answers or crosses multi-tenant boundaries (Phase 9 RBAC).",
        }

