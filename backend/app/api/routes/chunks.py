"""Phase 3 chunk preview, generation, listing, inspection, and strategy comparison routes.

NOTE: Management routes remain local-development-only until authentication and
role-based authorization are added in a later security phase.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.chunks import (
    ChunkComparisonResponse,
    ChunkCompareRequest,
    ChunkGenerateRequest,
    ChunkGenerateResponse,
    ChunkListResponse,
    ChunkPreviewRequest,
    ChunkPreviewResponse,
    ChunkRecordSchema,
    ChunkStatsResponse,
)
from app.schemas.common import ErrorResponse
from app.schemas.embeddings import ChunkEmbeddingSchema
from app.services import chunk_service, embedding_service

router = APIRouter(prefix="/chunks", tags=["Chunking & Tokenization"])


# Static routes registered BEFORE dynamic /{chunk_id}


@router.post(
    "/preview",
    response_model=ChunkPreviewResponse,
    responses={400: {"model": ErrorResponse}},
    summary="Stateless chunking preview (does not modify database)",
)
async def preview_chunking(
    payload: ChunkPreviewRequest,
    settings: Settings = Depends(get_settings),
) -> ChunkPreviewResponse:
    return await run_in_threadpool(
        chunk_service.preview_chunks,
        settings,
        payload.text,
        payload,
        payload.title,
    )


@router.post(
    "/generate",
    response_model=ChunkGenerateResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Generate and persist chunks for processed documents",
)
async def generate_chunks(
    payload: ChunkGenerateRequest = ChunkGenerateRequest(),
    settings: Settings = Depends(get_settings),
) -> ChunkGenerateResponse:
    return await run_in_threadpool(
        chunk_service.generate_chunks,
        settings,
        payload,
        payload.document_ids,
        payload.force_regenerate,
    )


@router.post(
    "/compare-strategies",
    response_model=ChunkComparisonResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Compare fixed-size, recursive, and structure-aware chunking",
)
async def compare_chunking_strategies(
    payload: ChunkCompareRequest = ChunkCompareRequest(),
    settings: Settings = Depends(get_settings),
) -> ChunkComparisonResponse:
    return await run_in_threadpool(
        chunk_service.compare_strategies,
        settings,
        payload.chunk_size_tokens,
        payload.chunk_overlap_tokens,
        payload.min_chunk_tokens,
        payload.document_id,
    )


@router.get(
    "/stats",
    response_model=ChunkStatsResponse,
    summary="Get active and stale chunk statistics",
)
async def get_chunks_stats(
    settings: Settings = Depends(get_settings),
) -> ChunkStatsResponse:
    return await run_in_threadpool(chunk_service.get_chunk_stats, settings)


@router.get(
    "/{chunk_id}/embedding",
    response_model=ChunkEmbeddingSchema,
    responses={404: {"model": ErrorResponse}},
    summary="Get active embedding metadata and vector preview for a specific chunk",
)
async def get_chunk_embedding(
    chunk_id: str,
    include_full_vector: bool = Query(default=False),
    settings: Settings = Depends(get_settings),
) -> ChunkEmbeddingSchema:
    return await run_in_threadpool(
        embedding_service.get_chunk_embedding,
        settings,
        chunk_id,
        include_full_vector,
    )


@router.get(
    "",
    response_model=ChunkListResponse,
    summary="List persisted chunks with pagination and filters",
)
async def list_chunks(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    document_id: Optional[str] = Query(default=None),
    policy_id: Optional[str] = Query(default=None),
    strategy: Optional[str] = Query(default=None),
    active_only: bool = Query(default=True),
    search: Optional[str] = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> ChunkListResponse:
    return await run_in_threadpool(
        chunk_service.list_chunks,
        settings,
        page,
        page_size,
        document_id,
        policy_id,
        strategy,
        active_only,
        search,
    )


@router.get(
    "/{chunk_id}",
    response_model=ChunkRecordSchema,
    responses={404: {"model": ErrorResponse}},
    summary="Get single chunk metadata and text",
)
async def get_chunk_detail(
    chunk_id: str,
    settings: Settings = Depends(get_settings),
) -> ChunkRecordSchema:
    return await run_in_threadpool(chunk_service.get_chunk_by_id, settings, chunk_id)

