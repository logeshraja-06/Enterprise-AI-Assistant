"""Phase 5 ChromaDB Vector Index, Semantic Search, Evaluation & Benchmark API routes.

NOTE: Local development only until authentication and authorization are implemented.
Metadata filtering does NOT substitute for authorization.
"""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.retrieval import (
    RetrievalBenchmarkRequest,
    RetrievalCollectionsResponse,
    RetrievalCompareResponse,
    RetrievalEvaluationRequest,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    RetrievalStatusResponse,
    SyncIndexRequest,
    SyncResultResponse,
)
from app.services import retrieval_service

router = APIRouter(prefix="/retrieval", tags=["Vector Database & Semantic Retrieval"])


@router.get(
    "/status",
    response_model=RetrievalStatusResponse,
    summary="Check ChromaDB persistence, HNSW config, and SQLite sync status",
)
async def get_retrieval_status(
    settings: Settings = Depends(get_settings),
) -> RetrievalStatusResponse:
    return await run_in_threadpool(retrieval_service.get_status, settings)


@router.get(
    "/collections",
    response_model=RetrievalCollectionsResponse,
    summary="List versioned ChromaDB collections with metadata & HNSW configuration",
)
async def list_retrieval_collections(
    settings: Settings = Depends(get_settings),
) -> RetrievalCollectionsResponse:
    return await run_in_threadpool(retrieval_service.list_collections, settings)


@router.get(
    "/index/stats",
    summary="Inspect detailed index statistics, per-doc vector counts, outbox jobs & roundtrip parity",
)
async def get_index_stats(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(retrieval_service.get_index_stats, settings)


@router.post(
    "/index/sync",
    response_model=SyncResultResponse,
    responses={409: {"model": ErrorResponse}},
    summary="Idempotently reconcile ChromaDB with active validated SQLite embeddings",
)
async def sync_vector_index(
    payload: SyncIndexRequest = SyncIndexRequest(),
    settings: Settings = Depends(get_settings),
) -> SyncResultResponse:
    return await run_in_threadpool(
        retrieval_service.sync_index,
        settings,
        payload.job_type,
        payload.document_id,
    )


@router.post(
    "/index/rebuild",
    response_model=SyncResultResponse,
    responses={409: {"model": ErrorResponse}},
    summary="Drop derived ChromaDB collection and rebuild from authoritative SQLite embeddings",
)
async def rebuild_vector_index(
    settings: Settings = Depends(get_settings),
) -> SyncResultResponse:
    return await run_in_threadpool(retrieval_service.rebuild_index, settings)


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Semantic vector search via ChromaDB HNSW + authoritative SQLite resolution (no LLM)",
)
async def semantic_search_endpoint(
    payload: RetrievalSearchRequest,
    settings: Settings = Depends(get_settings),
) -> RetrievalSearchResponse:
    return await run_in_threadpool(
        retrieval_service.semantic_search,
        settings,
        payload.query,
        payload.top_k,
        payload.filters,
        payload.similarity_threshold,
        payload.device_preference,
    )


@router.post(
    "/exact-search",
    response_model=RetrievalSearchResponse,
    responses={400: {"model": ErrorResponse}},
    summary="Educational exact nearest-neighbor brute-force NumPy search over active SQLite matrix",
)
async def exact_search_endpoint(
    payload: RetrievalSearchRequest,
    settings: Settings = Depends(get_settings),
) -> RetrievalSearchResponse:
    return await run_in_threadpool(
        retrieval_service.exact_search,
        settings,
        payload.query,
        payload.top_k,
        payload.filters,
        payload.similarity_threshold,
        payload.device_preference,
    )


@router.post(
    "/compare",
    response_model=RetrievalCompareResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Side-by-side comparison of ChromaDB HNSW vs. Exact NumPy reference search",
)
async def compare_search_endpoint(
    payload: RetrievalSearchRequest,
    settings: Settings = Depends(get_settings),
) -> RetrievalCompareResponse:
    return await run_in_threadpool(
        retrieval_service.compare_search_methods,
        settings,
        payload.query,
        payload.top_k,
        payload.filters,
        payload.similarity_threshold,
        payload.device_preference,
    )


@router.get(
    "/evaluation/questions",
    summary="Retrieve 36-question benchmark dataset paired with provisional relevance annotations",
)
async def get_evaluation_annotations(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(
        retrieval_service.get_evaluation_questions_with_annotations, settings
    )


@router.post(
    "/evaluation/run",
    responses={503: {"model": ErrorResponse}},
    summary="Execute retrieval evaluation (Hit@K, P@K, R@K, MRR, nDCG@K) & optional chunking ablation",
)
async def run_retrieval_evaluation_endpoint(
    payload: RetrievalEvaluationRequest = RetrievalEvaluationRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        retrieval_service.run_evaluation,
        settings,
        payload.ks,
        payload.include_chunking_ablation,
    )


@router.get(
    "/evaluation/results",
    summary="Fetch latest executed retrieval evaluation metrics without fabricating scores",
)
async def get_latest_evaluation_results(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(
        retrieval_service.get_latest_evaluation_results, settings
    )


@router.post(
    "/benchmark",
    summary="Run retrieval performance & isolated synthetic vector scaling benchmarks",
)
async def run_retrieval_benchmarks_endpoint(
    payload: RetrievalBenchmarkRequest = RetrievalBenchmarkRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        retrieval_service.run_benchmarks,
        settings,
        payload.repetitions,
        payload.include_synthetic_scaling,
        payload.synthetic_sizes,
    )

