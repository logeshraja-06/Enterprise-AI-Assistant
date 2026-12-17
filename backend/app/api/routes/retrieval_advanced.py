"""Phase 8 FastAPI endpoints for Sparse BM25, Hybrid RRF, Cross-Encoder Reranking, HNSW Benchmarks & Caches."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.retrieval_advanced import (
    AdvancedCompareRequest,
    HNSWBenchmarkRequest,
    HybridSearchRequest,
    RerankRequest,
    SparseSearchRequest,
)
from app.services import advanced_retrieval_service

router = APIRouter(prefix="/retrieval", tags=["Phase 8 Advanced Retrieval & Optimization"])


@router.get("/advanced/status", summary="Inspect Phase 8 Sparse BM25 index, Cross-Encoder & retrieval cache status")
async def get_advanced_retrieval_status(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(advanced_retrieval_service.get_advanced_status, settings)


@router.get("/advanced/config", summary="Get empirically frozen Phase 8 defaults, model metadata & parameter bounds")
async def get_advanced_retrieval_config(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(advanced_retrieval_service.get_advanced_config, settings)


@router.post(
    "/sparse/search",
    responses={400: {"model": ErrorResponse}},
    summary="Execute Okapi BM25 sparse lexical search over active SQLite chunks",
)
async def sparse_search_endpoint(
    payload: SparseSearchRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        advanced_retrieval_service.run_sparse_search,
        settings,
        payload.query,
        payload.top_k,
        payload.k1,
        payload.b,
        payload.filters,
        payload.use_cache,
    )


@router.post(
    "/hybrid/search",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Execute Dense / Sparse / Hybrid RRF / Cross-Encoder / MMR retrieval search",
)
async def hybrid_search_endpoint(
    payload: HybridSearchRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        advanced_retrieval_service.run_hybrid_search,
        settings,
        payload.query,
        payload.mode,
        payload.top_k,
        payload.dense_top_k,
        payload.sparse_top_k,
        payload.fused_limit,
        payload.rrf_k,
        payload.dense_weight,
        payload.sparse_weight,
        payload.filters,
        payload.enable_mmr,
        payload.mmr_lambda,
        payload.rerank_device,
        payload.use_cache,
    )


@router.post(
    "/rerank",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Execute Cross-Encoder reranking (`ms-marco-MiniLM-L6-v2`) with rank shift & truncation inspection",
)
async def rerank_endpoint(
    payload: RerankRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        advanced_retrieval_service.run_rerank_endpoint,
        settings,
        payload.query,
        payload.top_k,
        payload.source_mode,
        payload.candidate_limit,
        payload.filters,
        payload.device,
    )


@router.post(
    "/advanced/compare",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Compare Dense, Sparse BM25, Hybrid RRF & Hybrid+Reranked retrieval side-by-side",
)
async def compare_advanced_methods(
    payload: AdvancedCompareRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        advanced_retrieval_service.compare_retrieval_strategies,
        settings,
        payload.query,
        payload.top_k,
        payload.rrf_k,
        payload.filters,
        payload.enable_mmr,
        payload.rerank_device,
    )


@router.post(
    "/hnsw/benchmark",
    summary="Run isolated ChromaDB HNSW parameter scaling benchmark without touching live policy vectors",
)
async def run_hnsw_benchmark(
    payload: HNSWBenchmarkRequest = HNSWBenchmarkRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        advanced_retrieval_service.run_hnsw_benchmark_service,
        settings,
        payload.vector_count,
        payload.distribution,
        payload.query_sample_count,
        payload.top_k,
    )


@router.get("/cache/stats", summary="Inspect LRU/TTL retrieval & reranker cache hit/miss/invalidation metrics")
async def get_cache_stats(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(advanced_retrieval_service.get_cache_stats, settings)


@router.post("/cache/clear", summary="Flush all in-memory retrieval & reranker caches")
async def clear_cache():
    return await run_in_threadpool(advanced_retrieval_service.clear_all_caches)

