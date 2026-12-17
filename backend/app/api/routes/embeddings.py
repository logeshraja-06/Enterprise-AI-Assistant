"""Phase 4 pretrained embedding model, inference, inspection, similarity, and PCA routes.

NOTE: Local development only until authentication & authorization are added.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.embeddings import (
    BenchmarkRequest,
    ChunkEmbeddingSchema,
    EmbeddingListResponse,
    EmbeddingModelInfoResponse,
    EmbeddingModelStatusResponse,
    EmbeddingStatsResponse,
    EncodeTextRequest,
    EncodeTextResponse,
    GenerateEmbeddingsRequest,
    GenerateEmbeddingsResponse,
    ModelLoadRequest,
    PCAVisualizationResponse,
    PairwiseCompareRequest,
    PairwiseCompareResponse,
    TransformerInspectRequest,
    TransformerInspectResponse,
)
from app.services import embedding_service

router = APIRouter(prefix="/embeddings", tags=["Embeddings & Transformer Inference"])


# ---------------------------------------------------------------------------
# Static routes registered BEFORE dynamic /{embedding_id}
# ---------------------------------------------------------------------------


@router.get(
    "/model/status",
    response_model=EmbeddingModelStatusResponse,
    summary="Check model readiness, PyTorch version, and CUDA device status",
)
async def get_model_status(
    settings: Settings = Depends(get_settings),
) -> EmbeddingModelStatusResponse:
    return await run_in_threadpool(embedding_service.get_model_status, settings)


@router.get(
    "/model/info",
    response_model=EmbeddingModelInfoResponse,
    summary="Inspect actual model architecture, parameter count, pooling, and cache",
)
async def get_model_info(
    load: bool = Query(default=False, description="Lazily load model if not yet loaded"),
    settings: Settings = Depends(get_settings),
) -> EmbeddingModelInfoResponse:
    return await run_in_threadpool(
        embedding_service.get_model_info, settings, load
    )


@router.post(
    "/model/load",
    response_model=EmbeddingModelInfoResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Explicitly initialize/load pretrained all-MiniLM-L6-v2 onto cpu/cuda",
)
async def load_embedding_model(
    payload: ModelLoadRequest = ModelLoadRequest(),
    settings: Settings = Depends(get_settings),
) -> EmbeddingModelInfoResponse:
    return await run_in_threadpool(
        embedding_service.load_model, settings, payload.device_preference
    )


@router.post(
    "/encode",
    response_model=EncodeTextResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Encode one or more user texts into 384-d FP32 vectors",
)
async def encode_texts_endpoint(
    payload: EncodeTextRequest,
    settings: Settings = Depends(get_settings),
) -> EncodeTextResponse:
    return await run_in_threadpool(
        embedding_service.encode_user_texts,
        settings,
        payload.texts,
        payload.device_preference,
        payload.batch_size,
        payload.normalize_embeddings,
        payload.include_full_vectors,
    )


@router.post(
    "/inspect",
    response_model=TransformerInspectResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Educational Transformer forward-pass inspection (shapes, layers, pooling)",
)
async def inspect_transformer(
    payload: TransformerInspectRequest,
    settings: Settings = Depends(get_settings),
) -> TransformerInspectResponse:
    return await run_in_threadpool(
        embedding_service.inspect_transformer,
        settings,
        payload.text,
        payload.device_preference,
    )


@router.post(
    "/compare",
    response_model=PairwiseCompareResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Educational pairwise similarity playground (cosine, dot, Euclidean)",
)
async def compare_pairwise(
    payload: PairwiseCompareRequest,
    settings: Settings = Depends(get_settings),
) -> PairwiseCompareResponse:
    return await run_in_threadpool(
        embedding_service.compare_pairwise_texts,
        settings,
        payload.text_a,
        payload.text_b,
        payload.device_preference,
    )


@router.post(
    "/generate",
    response_model=GenerateEmbeddingsResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Generate and persist FP32 embeddings for all active corpus chunks",
)
async def generate_corpus_embeddings(
    payload: GenerateEmbeddingsRequest = GenerateEmbeddingsRequest(),
    settings: Settings = Depends(get_settings),
) -> GenerateEmbeddingsResponse:
    return await run_in_threadpool(
        embedding_service.generate_embeddings,
        settings,
        payload.device_preference,
        payload.batch_size,
        payload.input_mode,
        payload.normalize_embeddings,
        payload.force_regenerate,
        None,
    )


@router.get(
    "/stats",
    response_model=EmbeddingStatsResponse,
    summary="Get active/stale embedding counts, vector norms, and SQLite/disk storage metrics",
)
async def get_embeddings_stats(
    settings: Settings = Depends(get_settings),
) -> EmbeddingStatsResponse:
    return await run_in_threadpool(embedding_service.get_embedding_stats, settings)


@router.get(
    "/visualization",
    response_model=PCAVisualizationResponse,
    summary="Compute 2D PCA projection on active corpus embeddings",
)
async def get_embeddings_pca_visualization(
    settings: Settings = Depends(get_settings),
) -> PCAVisualizationResponse:
    return await run_in_threadpool(embedding_service.get_pca_visualization, settings)


@router.post(
    "/benchmark",
    summary="Benchmark CPU vs. CUDA inference across batch sizes 1, 8, 16, and 32",
)
async def run_embeddings_benchmark(
    payload: BenchmarkRequest = BenchmarkRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(
        embedding_service.run_benchmark,
        settings,
        payload.repetitions,
        payload.include_fp16_cuda,
    )


# ---------------------------------------------------------------------------
# Paginated collection & dynamic /{embedding_id}
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=EmbeddingListResponse,
    summary="List persisted chunk embeddings with pagination and filters",
)
async def list_embeddings(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    document_id: Optional[str] = Query(default=None),
    policy_id: Optional[str] = Query(default=None),
    active_only: bool = Query(default=True),
    settings: Settings = Depends(get_settings),
) -> EmbeddingListResponse:
    return await run_in_threadpool(
        embedding_service.list_embeddings,
        settings,
        page,
        page_size,
        document_id,
        policy_id,
        active_only,
    )


@router.get(
    "/{embedding_id}",
    response_model=ChunkEmbeddingSchema,
    responses={404: {"model": ErrorResponse}},
    summary="Get full metadata and vector values for one embedding",
)
async def get_embedding_detail(
    embedding_id: str,
    include_full_vector: bool = Query(default=True),
    settings: Settings = Depends(get_settings),
) -> ChunkEmbeddingSchema:
    return await run_in_threadpool(
        embedding_service.get_embedding_detail,
        settings,
        embedding_id,
        include_full_vector,
    )

