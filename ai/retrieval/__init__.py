"""Phase 5 Vector Database & Semantic Retrieval package."""

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager, EmbeddingSpaceMismatchError
from ai.retrieval.config import INDEX_SCHEMA_VERSION, RetrievalConfig
from ai.retrieval.diagnostics import compare_chroma_vs_exact, run_retrieval_benchmarks
from ai.retrieval.evaluation import (
    build_and_persist_relevance_labels,
    evaluate_retrieval_over_corpus,
    run_chunking_strategy_ablation,
)
from ai.retrieval.exact_search import AuthoritativeSQLiteStore, ExactNumpySearcher
from ai.retrieval.filters import MetadataFilterError, validate_filters
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.query_encoder import QueryValidationError, encode_search_query
from ai.retrieval.semantic_search import IndexNotReadyError, SemanticSearchPipeline
from ai.retrieval.synchronization import VectorSynchronizationManager

__all__ = [
    "INDEX_SCHEMA_VERSION",
    "RetrievalConfig",
    "ChromaClientManager",
    "ChromaCollectionManager",
    "EmbeddingSpaceMismatchError",
    "AuthoritativeSQLiteStore",
    "ExactNumpySearcher",
    "VectorSynchronizationManager",
    "VectorIndexManager",
    "SemanticSearchPipeline",
    "IndexNotReadyError",
    "QueryValidationError",
    "MetadataFilterError",
    "encode_search_query",
    "validate_filters",
    "compare_chroma_vs_exact",
    "run_retrieval_benchmarks",
    "build_and_persist_relevance_labels",
    "evaluate_retrieval_over_corpus",
    "run_chunking_strategy_ablation",
]
