"""
Experiment 12: ChromaDB Cosine Distance vs. Manual Cosine Similarity

Concept:
In cosine space, ChromaDB returns cosine_distance = 1 - cosine_similarity for normalized vectors.
For unit vectors u and v, dot(u, v) == cosine_similarity(u, v) == 1 - cosine_distance.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.similarity import cosine_distance_to_similarity, cosine_similarity


def main() -> None:
    print("=== Experiment 12: Cosine Distance vs. Manual Similarity ===")
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    idx = VectorIndexManager(ROOT / "storage" / "database" / "enterprise_ai.db", ROOT / "storage" / "vector_db" / "chroma", cfg)
    col = idx.collection_manager.get_or_create_collection(config=cfg)

    q_vec, _ = encode_search_query("full disk encryption BitLocker FileVault", mgr, cfg)
    res = col.query(query_embeddings=[q_vec.tolist()], n_results=3, include=["distances", "embeddings"])

    for rank, (eid, dist, emb) in enumerate(zip(res["ids"][0], res["distances"][0], res["embeddings"][0]), start=1):
        manual_sim = cosine_similarity(q_vec, emb)
        derived_sim = cosine_distance_to_similarity(float(dist))
        print(f"Rank {rank}: {eid} | chroma_dist={dist:.6f} | 1-dist={derived_sim:.6f} | manual={manual_sim:.6f} | diff={abs(manual_sim - derived_sim):.8f}")

    idx.client_manager.reset_client()


if __name__ == "__main__":
    main()

