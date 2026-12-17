"""Persistent ChromaDB client lifecycle wrapper with telemetry disabled."""

import gc
from pathlib import Path
import threading
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings


class ChromaClientManager:
    """Manages local PersistentClient under storage/vector_db/chroma/."""

    def __init__(self, chroma_dir: Path) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._client = None

    def get_client(self):
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                self.chroma_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.chroma_dir),
                    settings=ChromaSettings(
                        anonymized_telemetry=False,
                        allow_reset=True,
                    ),
                )
        return self._client

    def reset_client(self) -> None:
        """Close local handle and clear Chroma shared system cache cleanly (Windows-safe)."""
        with self._lock:
            if self._client is not None:
                try:
                    sys_obj = getattr(self._client, "_system", None)
                    if sys_obj is not None and hasattr(sys_obj, "stop"):
                        sys_obj.stop()
                except Exception:
                    pass
                self._client = None
            try:
                chromadb.api.client.SharedSystemClient.clear_system_cache()
            except Exception:
                pass
            gc.collect()

    def get_storage_size_bytes(self) -> int:
        if not self.chroma_dir.exists():
            return 0
        total = 0
        for p in self.chroma_dir.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def get_chroma_version(self) -> str:
        return str(getattr(chromadb, "__version__", "unknown"))

