"""Atomic sparse BM25 index persistence & corpus-hash invalidation."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_corpus_fingerprint(records: List[Dict[str, Any]], config_dict: Dict[str, Any]) -> str:
    """Compute stable SHA-256 fingerprint over sorted active chunks + BM25 parameters."""
    h = hashlib.sha256()
    h.update(json.dumps(config_dict, sort_keys=True).encode("utf-8"))
    for rec in sorted(records, key=lambda r: r["chunk_id"]):
        row_sig = f"{rec['chunk_id']}:{rec['chunk_content_hash']}:{rec.get('policy_id')}:{rec.get('policy_version')}"
        h.update(row_sig.encode("utf-8"))
    return h.hexdigest()


class SparseIndexStorage:
    """Writes/reads serialized BM25 statistics atomically alongside SQLite corpus fingerprint."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = Path(index_path)

    def load_if_valid(self, expected_fingerprint: str) -> Optional[Dict[str, Any]]:
        if not self.index_path.exists():
            return None
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            if payload.get("corpus_fingerprint") != expected_fingerprint:
                return None
            return payload
        except (OSError, json.JSONDecodeError):
            return None

    def save_atomic(self, corpus_fingerprint: str, state: Dict[str, Any]) -> int:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "8.0.0",
            "corpus_fingerprint": corpus_fingerprint,
            "built_at": datetime.now(timezone.utc).isoformat(),
            **state,
        }
        tmp_path = self.index_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, self.index_path)
        return self.index_path.stat().st_size

