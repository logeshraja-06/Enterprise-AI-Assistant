"""Phase 8 Cross-Encoder Reranking Package."""

from ai.retrieval.reranking.config import (
    DEFAULT_RERANK_CANDIDATE_LIMIT,
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_LICENSE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_ID,
    PINNED_RERANKER_REVISION,
    RerankerConfig,
)
from ai.retrieval.reranking.cross_encoder import CrossEncoderReranker
from ai.retrieval.reranking.model_registry import CrossEncoderModelManager, get_reranker_model_manager

__all__ = [
    "DEFAULT_RERANK_CANDIDATE_LIMIT",
    "DEFAULT_RERANKER_BATCH_SIZE",
    "DEFAULT_RERANKER_LICENSE",
    "DEFAULT_RERANKER_MAX_LENGTH",
    "DEFAULT_RERANKER_MODEL_ID",
    "PINNED_RERANKER_REVISION",
    "RerankerConfig",
    "CrossEncoderReranker",
    "CrossEncoderModelManager",
    "get_reranker_model_manager",
]

