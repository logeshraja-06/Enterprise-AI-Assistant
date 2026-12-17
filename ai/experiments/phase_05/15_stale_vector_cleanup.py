"""
Experiment 15: Stale Vector Exclusion & Safe Deletion Cleanup (Isolated Temporary Store)

Concept:
If a document or chunk is marked stale or deleted in SQLite, synchronization removes orphaned
vector IDs from ChromaDB, and candidate validation double-checks active SQLite status.
"""

import pathlib
import sqlite3
import sys
import tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.filters import serialize_page_numbers


def main() -> None:
    print("=== Experiment 15: Stale Vector Cleanup Simulation ===")
    cfg = RetrievalConfig()
    with tempfile.TemporaryDirectory() as tmp:
        cdir = pathlib.Path(tmp) / "chroma"
        mgr = ChromaClientManager(cdir)
        col = ChromaCollectionManager(mgr).get_or_create_collection("stale_cleanup_demo", cfg)

        v1 = np.ones(384, dtype=np.float32)
        v1 /= np.linalg.norm(v1)
        col.upsert(
            ids=["emb_active", "emb_stale"],
            embeddings=[v1.tolist(), v1.tolist()],
            documents=["Active policy rule", "Old stale policy version"],
            metadatas=[{"chunk_id": "c1", "source_page_numbers": serialize_page_numbers([1])},
                       {"chunk_id": "c2", "source_page_numbers": serialize_page_numbers([1])}],
        )
        print("Before cleanup Chroma count:", col.count())
        active_ids_in_sqlite = {"emb_active"}
        indexed_ids = set(col.get(include=[])["ids"])
        orphan_ids = sorted(indexed_ids - active_ids_in_sqlite)
        col.delete(ids=orphan_ids)
        print("Deleted orphans:", orphan_ids, "| After cleanup Chroma count:", col.count())
        mgr.reset_client()


if __name__ == "__main__":
    main()

