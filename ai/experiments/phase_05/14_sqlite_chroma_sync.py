"""
Experiment 14: SQLite-to-ChromaDB Synchronization, Outbox Jobs & Round-Trip Verification

Concept:
SQLite stores the authoritative records and sync outbox table (`vector_sync_jobs`).
ChromaDB is verified to match SQLite counts, metadata, and vectors within float32 tolerance.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.config import RetrievalConfig
from ai.retrieval.index_manager import VectorIndexManager


def main() -> None:
    print("=== Experiment 14: SQLite-Chroma Synchronization & Round-Trip ===")
    cfg = RetrievalConfig()
    idx = VectorIndexManager(ROOT / "storage" / "database" / "enterprise_ai.db", ROOT / "storage" / "vector_db" / "chroma", cfg)

    sync_res = idx.sync(job_type="manual_experiment_sync")
    rt = idx.verify_roundtrip_consistency()
    stats = idx.get_index_stats()
    print("Idempotent sync skipped_count:", sync_res["skipped_count"], "| status:", sync_res["status"])
    print("Roundtrip consistent:", rt["consistent"], "| checked:", rt["checked_vectors"], "| max_abs_diff:", rt["max_abs_difference"])
    print("Outbox recent jobs:", len(stats["recent_sync_jobs"]))
    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()
