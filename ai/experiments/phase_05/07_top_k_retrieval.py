"""
Experiment 07: Top-K Retrieval Trade-offs (K = 1, 3, 5, 10)

Concept:
Shows how increasing Top-K improves Recall@K (catching relevant evidence) while reducing
Precision@K and increasing future LLM prompt token budget.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.semantic_search import SemanticSearchPipeline


def main() -> None:
    print("=== Experiment 07: Top-K Retrieval ===")
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    idx = VectorIndexManager(ROOT / "storage" / "database" / "enterprise_ai.db", ROOT / "storage" / "vector_db" / "chroma", cfg)
    pipe = SemanticSearchPipeline(idx, mgr, cfg)

    q = "What percentage of health insurance and 401k match does Nexora cover?"
    for k in (1, 3, 5, 10):
        res = pipe.search(q, top_k=k)
        pols = [f"{r.policy_id}:{r.cosine_similarity:.3f}" for r in res["results"]]
        print(f"K={k:2d} ({res['vector_search_latency_ms']} ms) -> {pols}")
    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()

