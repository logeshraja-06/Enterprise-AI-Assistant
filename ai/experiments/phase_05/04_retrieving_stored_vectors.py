"""
Experiment 04: Retrieving Stored Vectors & Verifying Round-Trip Parity

Concept:
Fetches stored float vectors back from ChromaDB (`include=['embeddings', 'metadatas']`)
and verifies exact floating-point equality against SQLite float32 BLOBs.
"""

import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.config import RetrievalConfig
from ai.retrieval.index_manager import VectorIndexManager


def main() -> None:
    print("=== Experiment 04: Retrieving Stored Vectors ===")
    cfg = RetrievalConfig()
    mgr = VectorIndexManager(
        db_path=ROOT / "storage" / "database" / "enterprise_ai.db",
        chroma_dir=ROOT / "storage" / "vector_db" / "chroma",
        config=cfg,
    )
    report = mgr.verify_roundtrip_consistency()
    print("Roundtrip report:", report)
    mgr.client_manager.reset_client()


if __name__ == "__main__":
    main()

