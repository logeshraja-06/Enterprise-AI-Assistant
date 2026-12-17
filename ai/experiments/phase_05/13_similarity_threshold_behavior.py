"""
Experiment 13: Similarity Threshold Behavior Across Answerable, Ambiguous, and Unanswerable Queries

Concept:
Nearest-neighbor vector search ALWAYS returns Top-K matches unless filtered. Cosine similarity
is NOT factual probability: unanswerable queries still return non-zero scores against policy text.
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
    print("=== Experiment 13: Similarity Scores & Threshold Behavior ===")
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    idx = VectorIndexManager(ROOT / "storage" / "database" / "enterprise_ai.db", ROOT / "storage" / "vector_db" / "chroma", cfg)
    pipe = SemanticSearchPipeline(idx, mgr, cfg)

    probes = [
        ("answerable", "How many annual PTO days do full-time employees receive?"),
        ("ambiguous", "Am I eligible for the bonus?"),
        ("unanswerable", "What is the company cafeteria menu on Fridays?"),
    ]
    for kind, query in probes:
        res = pipe.search(query, top_k=3)
        scores = [round(r.cosine_similarity, 4) for r in res["results"]]
        top_pol = res["results"][0].policy_id if res["results"] else None
        filtered_05 = [r for r in res["results"] if r.cosine_similarity >= 0.5]
        print(f"[{kind:12s}] top1_pol={top_pol} | top3_scores={scores} | surviving>=0.5: {len(filtered_05)}")

    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()

