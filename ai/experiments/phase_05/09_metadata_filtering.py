"""
Experiment 09: Metadata Filtering Before Vector Scoring

Concept:
Scopes ChromaDB search using structured `where` predicates (`policy_id`, `category`).
Note: Filtering scopes retrieval only — it does NOT substitute for RBAC authorization.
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
    print("=== Experiment 09: Metadata Filtering ===")
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    idx = VectorIndexManager(ROOT / "storage" / "database" / "enterprise_ai.db", ROOT / "storage" / "vector_db" / "chroma", cfg)
    pipe = SemanticSearchPipeline(idx, mgr, cfg)

    q = "What approvals are needed?"
    unfiltered = pipe.search(q, top_k=3)
    filtered = pipe.search(q, top_k=3, filters={"policy_id": "POL-FIN-001"})
    print("Unfiltered policies:", [(r.policy_id, round(r.cosine_similarity, 3)) for r in unfiltered["results"]])
    print("Filtered POL-FIN-001:", [(r.policy_id, r.section_heading, round(r.cosine_similarity, 3)) for r in filtered["results"]])
    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()

