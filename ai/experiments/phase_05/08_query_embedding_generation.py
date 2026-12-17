"""
Experiment 08: Query Embedding Generation & Sequence Limit Enforcement

Concept:
Encodes queries via the exact pinned MiniLM revision (L2 normalized, no truncation > 256).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.query_encoder import QueryValidationError, encode_search_query


def main() -> None:
    print("=== Experiment 08: Query Embedding Generation ===")
    cfg = RetrievalConfig()
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    vec, meta = encode_search_query("Password minimum length and MFA rules", mgr, cfg)
    print("Query vector shape:", vec.shape, "dtype:", vec.dtype, "norm:", meta["vector_norm"])
    print("Tokens:", meta["token_count"], "device:", meta["device_used"], "latency ms:", meta["query_embedding_latency_ms"])

    try:
        encode_search_query("   ", mgr, cfg)
    except QueryValidationError as exc:
        print("Empty query rejected cleanly:", exc.code)


if __name__ == "__main__":
    main()

