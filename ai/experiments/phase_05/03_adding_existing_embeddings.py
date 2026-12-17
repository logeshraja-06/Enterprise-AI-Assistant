"""
Experiment 03: Adding Existing Validated Embeddings to ChromaDB

Concept:
Demonstrates reading precomputed normalized float32 vectors from Phase 4 and upserting
them into ChromaDB without re-running the Transformer encoder.

Common Mistakes:
- Re-embedding the entire corpus every time the vector store is initialized.
"""

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore


def main() -> None:
    print("=== Experiment 03: Adding Existing Embeddings to ChromaDB ===")
    db_path = ROOT / "storage" / "database" / "enterprise_ai.db"
    cfg = RetrievalConfig()
    records = AuthoritativeSQLiteStore(db_path).load_active_compatible_records(cfg)
    print(f"Loaded {len(records)} active validated float32 embeddings from SQLite.")

    with tempfile.TemporaryDirectory() as td:
        client_mgr = ChromaClientManager(pathlib.Path(td) / "chroma")
        col = ChromaCollectionManager(client_mgr, cfg).get_or_create_collection("exp03_upsert")
        sample = records[:8]
        col.upsert(
            ids=[r["embedding_id"] for r in sample],
            embeddings=[r["vector"].tolist() for r in sample],
            documents=[r["chunk_text"] for r in sample],
            metadatas=[{"policy_id": r["policy_id"] or "", "chunk_id": r["chunk_id"]} for r in sample],
        )
        print("Chroma collection count after batch upsert:", col.count())
        client_mgr.reset_client()


if __name__ == "__main__":
    main()

