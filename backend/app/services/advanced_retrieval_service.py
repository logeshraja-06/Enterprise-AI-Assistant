"""Phase 8 backend service bridging Sparse BM25, Hybrid RRF, Cross-Encoder, MMR, HNSW & Caching."""

import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from ai.embeddings.model_loader import EmbeddingModelError
from ai.retrieval.collection_manager import EmbeddingSpaceMismatchError
from ai.retrieval.filters import MetadataFilterError
from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline, RETRIEVAL_MODES
from ai.retrieval.optimization.cache import RetrievalCacheManager
from ai.retrieval.optimization.hnsw_tuning import run_hnsw_tuning_study
from ai.retrieval.query_encoder import QueryValidationError
from ai.retrieval.reranking.config import (
    DEFAULT_RERANKER_LICENSE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_ID,
    PINNED_RERANKER_REVISION,
    RerankerConfig,
)
from ai.retrieval.reranking.cross_encoder import CrossEncoderReranker
from ai.retrieval.reranking.model_registry import RerankerModelError, get_reranker_model_manager
from ai.retrieval.semantic_search import IndexNotReadyError
from ai.retrieval.sparse.bm25 import BM25Config
from ai.retrieval.sparse.index import SparseIndexManager
from app.core.config import Settings
from app.core.exceptions import AppException
from app.services import retrieval_service

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_SHARED_CACHE_MANAGER: Optional[RetrievalCacheManager] = None

# Empirically frozen Phase 8 default selected on 10-question development split before unseen holdout
PHASE8_FROZEN_DEFAULT_CONFIG = {
    "retrieval_mode": "hybrid_reranked",
    "rrf_k": 60,
    "dense_top_k": 10,
    "sparse_top_k": 10,
    "fused_limit": 15,
    "top_k": 5,
    "reranker_model_id": DEFAULT_RERANKER_MODEL_ID,
    "reranker_revision": PINNED_RERANKER_REVISION,
    "rerank_device": "auto",  # Resolves CUDA on RTX 4050 (~36.5ms vs ~451ms CPU)
    "enable_mmr": False,  # Disabled by default: reduced dev accuracy (5/7 vs 7/7); retained as optional toggle
    "enable_decomposition": True,  # Conservative selective splitter (activates only on multi-clause queries)
    "enable_multi_hop": True,  # Triggers only when len(subqueries) > 1 (max 2 sequential hops)
    "enable_compression": True,  # Extractive compression removes intra-chunk noise & speeds Qwen prefill
    "bm25_k1": 1.5,
    "bm25_b": 0.75,
}


def get_shared_cache_manager() -> RetrievalCacheManager:
    global _SHARED_CACHE_MANAGER
    with _CACHE_LOCK:
        if _SHARED_CACHE_MANAGER is None:
            _SHARED_CACHE_MANAGER = RetrievalCacheManager(max_entries=128, ttl_seconds=900.0)
        return _SHARED_CACHE_MANAGER


def _sparse_dir(settings: Settings) -> Path:
    return settings.storage_vector_db_dir / "sparse"


def build_advanced_retrieval_pipeline(
    settings: Settings,
    rerank_device: str = "auto",
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> AdvancedRetrievalPipeline:
    dense_pipe = retrieval_service.build_semantic_pipeline(settings) if hasattr(retrieval_service, "build_semantic_pipeline") else _make_dense_pipeline(settings)
    sparse_mgr = SparseIndexManager(
        db_path=settings.storage_database_path,
        sparse_dir=_sparse_dir(settings),
        config=BM25Config(k1=bm25_k1, b=bm25_b),
    )
    ce_cfg = RerankerConfig(device_preference=rerank_device or "auto")
    ce_mgr = get_reranker_model_manager(
        cache_dir=settings.storage_model_cache_dir,
        device_preference=rerank_device or "auto",
    )
    reranker = CrossEncoderReranker(model_manager=ce_mgr, config=ce_cfg)
    cache_mgr = get_shared_cache_manager()
    return AdvancedRetrievalPipeline(
        dense_pipeline=dense_pipe,
        sparse_manager=sparse_mgr,
        reranker=reranker,
        cache_manager=cache_mgr,
    )


def _make_dense_pipeline(settings: Settings):
    from ai.retrieval.semantic_search import SemanticSearchPipeline

    cfg = retrieval_service._build_retrieval_config(settings)
    idx_mgr = retrieval_service.build_index_manager(settings)
    mgr = retrieval_service._get_model_manager(settings)
    return SemanticSearchPipeline(idx_mgr, mgr, cfg)


def wrap_dense_pipeline(settings: Settings, dense_pipe: Any) -> AdvancedRetrievalPipeline:
    """Wrap an already-constructed Phase 5 SemanticSearchPipeline cleanly for RAG."""
    sparse_mgr = SparseIndexManager(
        db_path=settings.storage_database_path,
        sparse_dir=_sparse_dir(settings),
        config=BM25Config(k1=1.5, b=0.75),
    )
    ce_mgr = get_reranker_model_manager(
        cache_dir=settings.storage_model_cache_dir,
        device_preference="auto",
    )
    reranker = CrossEncoderReranker(model_manager=ce_mgr, config=RerankerConfig(device_preference="auto"))
    return AdvancedRetrievalPipeline(
        dense_pipeline=dense_pipe,
        sparse_manager=sparse_mgr,
        reranker=reranker,
        cache_manager=get_shared_cache_manager(),
    )


def _map_retrieval_error(exc: Exception) -> None:
    if isinstance(exc, (ValueError, QueryValidationError, MetadataFilterError)):
        code = getattr(exc, "code", "INVALID_RETRIEVAL_INPUT")
        raise AppException(str(exc), code=code, status_code=400) from exc
    if isinstance(exc, (IndexNotReadyError, EmbeddingSpaceMismatchError, EmbeddingModelError, RerankerModelError)):
        code = getattr(exc, "code", "RETRIEVAL_UNAVAILABLE")
        status_code = getattr(exc, "status_code", 503)
        raise AppException(str(exc), code=code, status_code=status_code) from exc
    raise exc


def get_advanced_status(settings: Settings) -> Dict[str, Any]:
    sparse_mgr = SparseIndexManager(db_path=settings.storage_database_path, sparse_dir=_sparse_dir(settings))
    sparse_info = sparse_mgr.get_status()
    ce_mgr = get_reranker_model_manager(cache_dir=settings.storage_model_cache_dir, device_preference="auto")
    cache_stats = get_shared_cache_manager().stats()
    return {
        "phase": "Phase 8 — Advanced Retrieval, Sparse BM25, Hybrid RRF & Cross-Encoder",
        "modes_available": list(RETRIEVAL_MODES),
        "frozen_default_mode": PHASE8_FROZEN_DEFAULT_CONFIG["retrieval_mode"],
        "sparse_bm25": {
            "chunk_count": sparse_info["indexed_chunks"],
            "vocabulary_terms": sparse_info["vocabulary_terms"],
            "avg_doc_length_tokens": sparse_info["avg_doc_length_tokens"],
            "k1": sparse_info["k1"],
            "b": sparse_info["b"],
            "corpus_fingerprint": sparse_info["corpus_fingerprint"],
            "index_size_bytes": sparse_info["index_size_bytes"],
            "loaded_from_disk": sparse_info["loaded_from_disk"],
        },
        "cross_encoder": ce_mgr.status(),
        "cache": cache_stats,
    }


def get_advanced_config(settings: Settings) -> Dict[str, Any]:
    return {
        "frozen_defaults": PHASE8_FROZEN_DEFAULT_CONFIG,
        "available_modes": list(RETRIEVAL_MODES),
        "reranker_metadata": {
            "model_id": DEFAULT_RERANKER_MODEL_ID,
            "pinned_revision": PINNED_RERANKER_REVISION,
            "license": DEFAULT_RERANKER_LICENSE,
            "max_length": DEFAULT_RERANKER_MAX_LENGTH,
        },
        "bounds": {
            "top_k": [1, 20],
            "rrf_k": [1, 200],
            "bm25_k1": [0.1, 4.0],
            "bm25_b": [0.0, 1.0],
            "mmr_lambda": [0.1, 1.0],
        },
    }


def run_sparse_search(
    settings: Settings,
    query: str,
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
    filters: Optional[Dict[str, Optional[str]]] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    try:
        pipe = build_advanced_retrieval_pipeline(settings, bm25_k1=k1, bm25_b=b)
        return pipe.search(
            query=query,
            mode="sparse_only",
            top_k=top_k,
            sparse_top_k=top_k,
            filters=filters,
            use_cache=use_cache,
        )
    except Exception as exc:
        _map_retrieval_error(exc)


def run_hybrid_search(
    settings: Settings,
    query: str,
    mode: str = "hybrid_reranked",
    top_k: int = 5,
    dense_top_k: int = 10,
    sparse_top_k: int = 10,
    fused_limit: int = 15,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    filters: Optional[Dict[str, Optional[str]]] = None,
    enable_mmr: bool = False,
    mmr_lambda: float = 0.70,
    rerank_device: Optional[str] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    try:
        pipe = build_advanced_retrieval_pipeline(settings, rerank_device=rerank_device or "auto")
        return pipe.search(
            query=query,
            mode=mode,
            top_k=top_k,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            fused_limit=fused_limit,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            filters=filters,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            rerank_device=rerank_device,
            use_cache=use_cache,
        )
    except Exception as exc:
        _map_retrieval_error(exc)


def run_rerank_endpoint(
    settings: Settings,
    query: str,
    top_k: int = 5,
    source_mode: str = "hybrid_rrf",
    candidate_limit: int = 15,
    filters: Optional[Dict[str, Optional[str]]] = None,
    device: Optional[str] = "auto",
) -> Dict[str, Any]:
    try:
        pipe = build_advanced_retrieval_pipeline(settings, rerank_device=device or "auto")
        stage1 = pipe.search(
            query=query,
            mode=source_mode,
            top_k=candidate_limit,
            dense_top_k=candidate_limit,
            sparse_top_k=candidate_limit,
            fused_limit=candidate_limit,
            filters=filters,
            use_cache=False,
        )
        ranked, diag = pipe.reranker.rerank(
            query=query,
            candidates=stage1["results"],
            top_k=top_k,
            device_override=device,
        )
        return {
            "query": query,
            "source_mode": source_mode,
            "candidate_count": len(stage1["results"]),
            "top_k": top_k,
            "reranker_diagnostics": diag,
            "before_ids": [c["chunk_id"] for c in stage1["results"][:top_k]],
            "after_ids": [c["chunk_id"] for c in ranked],
            "results": ranked,
        }
    except Exception as exc:
        _map_retrieval_error(exc)


def compare_retrieval_strategies(
    settings: Settings,
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    filters: Optional[Dict[str, Optional[str]]] = None,
    enable_mmr: bool = False,
    rerank_device: Optional[str] = "auto",
) -> Dict[str, Any]:
    try:
        pipe = build_advanced_retrieval_pipeline(settings, rerank_device=rerank_device or "auto")
        comparisons = {}
        for mode in ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranked"):
            comparisons[mode] = pipe.search(
                query=query,
                mode=mode,
                top_k=top_k,
                rrf_k=rrf_k,
                filters=filters,
                enable_mmr=enable_mmr if mode != "dense_only" else False,
                rerank_device=rerank_device,
                use_cache=False,
            )
        return {
            "query": query,
            "top_k": top_k,
            "rrf_k": rrf_k,
            "enable_mmr": enable_mmr,
            "comparisons": comparisons,
        }
    except Exception as exc:
        _map_retrieval_error(exc)


def run_hnsw_benchmark_service(
    settings: Settings,
    vector_count: int = 1000,
    distribution: str = "clustered",
    query_sample_count: int = 12,
    top_k: int = 5,
) -> Dict[str, Any]:
    exp_dir = settings.storage_vector_db_dir / "chroma_experimental_benchmark"
    res = run_hnsw_tuning_study(
        experimental_dir=exp_dir,
        db_path=settings.storage_database_path,
        sizes=[vector_count],
        n_queries=query_sample_count,
        top_k=top_k,
        seed=42,
    )
    # Filter summary rows for requested distribution while returning full telemetry
    filtered_rows = [
        r for r in res.get("synthetic_scaling_benchmarks", [])
        if r.get("distribution") == distribution
    ]
    return {
        **res,
        "requested_vector_count": vector_count,
        "requested_distribution": distribution,
        "matching_rows": filtered_rows,
    }


def get_cache_stats(settings: Settings) -> Dict[str, Any]:
    sparse_mgr = SparseIndexManager(db_path=settings.storage_database_path, sparse_dir=_sparse_dir(settings))
    fp = sparse_mgr.get_corpus_fingerprint()
    mgr = get_shared_cache_manager()
    mgr.sync_corpus_fingerprint(fp)
    return mgr.stats()


def clear_all_caches() -> Dict[str, Any]:
    mgr = get_shared_cache_manager()
    mgr.clear_all()
    return {"cleared": True, "stats": mgr.stats()}
