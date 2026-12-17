"""Phase 8 Retrieval Optimization Package (MMR, Coverage, HNSW Tuning, Caching, Diagnostics)."""

from ai.retrieval.optimization.cache import RetrievalCacheManager
from ai.retrieval.optimization.coverage import compute_required_evidence_coverage
from ai.retrieval.optimization.diversity import select_with_mmr

__all__ = [
    "RetrievalCacheManager",
    "compute_required_evidence_coverage",
    "select_with_mmr",
]

