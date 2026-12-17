"""
Experiment 06: Manual Exact Nearest-Neighbor Search (NumPy Reference)

Concept:
Computes exact dot-product cosine similarity across all 54 stored unit vectors using NumPy
without using any HNSW index, serving as ground-truth reference for vector DB parity.
"""

import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore, ExactNumpySearcher


def main() -> None:
    print("=== Experiment 06: Manual Exact Nearest-Neighbor Search ===")
    cfg = RetrievalConfig(device_preference="auto")
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    searcher = ExactNumpySearcher(
        store=AuthoritativeSQLiteStore(ROOT / "storage" / "database" / "enterprise_ai.db"),
        model_manager=mgr,
        config=cfg,
    )
    res = searcher.search("How many unused PTO days carry over to next year?", top_k=3)
    for r in res["results"]:
        print(f"#{r.rank} [{r.policy_id}] sim={r.cosine_similarity:.4f} | {r.section_heading}")


if __name__ == "__main__":
    main()

