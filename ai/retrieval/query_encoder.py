"""Query input validation and neural query encoding for Phase 5 semantic search."""

import time
from typing import Any, Dict, Tuple
import numpy as np

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import EmbeddingModelError, MiniLMEmbeddingModelManager
from ai.retrieval.config import MAX_QUERY_CHARS, RetrievalConfig


class QueryValidationError(Exception):
    """Structured error raised for empty, oversized, or invalid search queries."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def encode_search_query(
    query: str,
    model_manager: MiniLMEmbeddingModelManager,
    config: RetrievalConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validate and encode a user query using the exact same MiniLM revision and
    L2 normalization as the indexed corpus. Never silently truncates oversized queries.
    """
    if not isinstance(query, str) or not query.strip():
        raise QueryValidationError(
            "EMPTY_QUERY", "Search query must be a non-empty string.", 400
        )

    cleaned_query = query.strip()
    if len(cleaned_query) > MAX_QUERY_CHARS:
        raise QueryValidationError(
            "QUERY_TOO_LONG",
            f"Query character length ({len(cleaned_query)}) exceeds limit {MAX_QUERY_CHARS}.",
            400,
        )

    started = time.perf_counter()
    try:
        vecs, meta = encode_texts(
            manager=model_manager,
            texts=[cleaned_query],
            batch_size=1,
            normalize_embeddings=(config.normalization_method == "l2"),
            device_preference=config.device_preference,
            max_seq_length=config.max_seq_length,
        )
    except EmbeddingModelError as exc:
        raise QueryValidationError(exc.code, exc.message, exc.status_code) from exc

    query_latency_ms = round((time.perf_counter() - started) * 1000, 3)
    return vecs[0].astype(np.float32), {
        "normalized_query_text": cleaned_query,
        "token_count": int(meta["token_counts"][0]),
        "device_used": meta["device_used"],
        "query_embedding_latency_ms": query_latency_ms,
        "model_identifier": config.model_identifier,
        "model_revision": config.model_revision,
        "vector_norm": round(float(np.linalg.norm(vecs[0])), 6),
    }

