"""
Experiment 11: HNSW Graph Configuration and Scaling Inspection

Concept:
Hierarchical Navigable Small World (HNSW) builds a multi-layer proximity graph so search
traverses upper skip-layers before refining locally at layer 0, yielding sub-linear latency
as corpus size grows at the cost of approximate (rather than guaranteed 100%) recall.
"""

import pathlib
import sys
import tempfile
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.index_manager import VectorIndexManager


def main() -> None:
    print("=== Experiment 11: HNSW Graph Configuration & Synthetic Scaling ===")
    cfg = RetrievalConfig()
    idx = VectorIndexManager(
        ROOT / "storage" / "database" / "enterprise_ai.db",
        ROOT / "storage" / "vector_db" / "chroma",
        cfg,
    )
    stats = idx.get_index_stats()
    print("Production HNSW config:", stats.get("hnsw_configuration"))
    idx.client_manager.reset_client()

    rng = np.random.default_rng(7)
    n = 1000
    vecs = rng.normal(size=(n, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = rng.normal(size=(384,)).astype(np.float32)
    q /= np.linalg.norm(q)

    exact_top5 = set(int(i) for i in np.argsort(vecs @ q)[::-1][:5])
    with tempfile.TemporaryDirectory() as tmp:
        client = ChromaClientManager(pathlib.Path(tmp) / "chroma")
        col = ChromaCollectionManager(client).get_or_create_collection("hnsw_demo_1k", cfg)
        col.upsert(ids=[str(i) for i in range(n)], embeddings=vecs.tolist())
        t0 = time.perf_counter()
        res = col.query(query_embeddings=[q.tolist()], n_results=5, include=["distances"])
        ms = (time.perf_counter() - t0) * 1000
        hnsw_top5 = set(int(x) for x in res["ids"][0])
        client.reset_client()

    print(f"Synthetic 1,000-vector HNSW query: {ms:.3f} ms | Recall@5 vs exact NumPy: {len(exact_top5 & hnsw_top5)/5:.2f}")


if __name__ == "__main__":
    main()
