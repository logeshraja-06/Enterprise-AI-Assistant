"""
Experiment 10: ChromaDB HNSW vs. Exact NumPy Reference Comparison
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.diagnostics import compare_chroma_vs_exact
from ai.retrieval.exact_search import AuthoritativeSQLiteStore, ExactNumpySearcher
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.semantic_search import SemanticSearchPipeline


def main() -> None:
    print("=== Experiment 10: ChromaDB vs. Exact NumPy Comparison ===")
    db_path = ROOT / "storage" / "database" / "enterprise_ai.db"
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    idx = VectorIndexManager(db_path, ROOT / "storage" / "vector_db" / "chroma", cfg)
    pipe = SemanticSearchPipeline(idx, mgr, cfg)
    ex = ExactNumpySearcher(AuthoritativeSQLiteStore(db_path), mgr, cfg)

    cmp_res = compare_chroma_vs_exact("When must security incidents be reported?", pipe, ex, top_k=5)
    print("Agreement:", cmp_res["agreement"])
    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()

