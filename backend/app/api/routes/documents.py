"""Phase 2 document ingestion, inspection, reprocessing, and deletion routes.

NOTE: These endpoints are restricted to local development until authentication
and role-based authorization are added in a later security phase.
"""

from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.chunks import (
    ChunkConfigInput,
    ChunkGenerateResponse,
    DocumentChunksResponse,
)
from app.schemas.common import ErrorResponse
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentContentResponse,
    DocumentListResponse,
    DocumentPreviewResponse,
    DocumentRecordSchema,
    DocumentStatsResponse,
    DocumentUploadResponse,
    SampleIngestionResponse,
)
from app.schemas.embeddings import (
    EmbeddingListResponse,
    GenerateEmbeddingsRequest,
    GenerateEmbeddingsResponse,
)
from app.services import chunk_service, document_service, embedding_service

router = APIRouter(prefix="/documents", tags=["Documents & Ingestion"])


# ---------------------------------------------------------------------------
# Static routes registered BEFORE dynamic /{document_id} routes
# ---------------------------------------------------------------------------


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Upload and ingest one or more documents",
    description="Supports PDF, DOCX, TXT, and Markdown files (local development only).",
)
async def upload_documents(
    files: List[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    files_payload: List[Tuple[str, bytes]] = []
    for upload in files:
        content = await upload.read()
        files_payload.append((upload.filename or "unnamed", content))
        await upload.close()

    return await run_in_threadpool(
        document_service.ingest_uploaded_files, settings, files_payload
    )


@router.post(
    "/ingest-samples",
    response_model=SampleIngestionResponse,
    summary="Idempotently ingest all 8 Nexora sample policy PDFs",
    description="Processes canonical synthetic PDFs from storage/documents/ and checks Markdown alignment.",
)
async def ingest_sample_policies(
    settings: Settings = Depends(get_settings),
) -> SampleIngestionResponse:
    return await run_in_threadpool(document_service.ingest_samples, settings)


@router.get(
    "/stats",
    response_model=DocumentStatsResponse,
    summary="Document ingestion statistics",
    description="Returns real counts of processed, OCR-required, and failed documents.",
)
async def get_documents_stats(
    settings: Settings = Depends(get_settings),
) -> DocumentStatsResponse:
    return await run_in_threadpool(document_service.get_document_stats, settings)


# ---------------------------------------------------------------------------
# Collection & dynamic document routes
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List ingested documents with pagination and filters",
)
async def list_ingested_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    file_type: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> DocumentListResponse:
    return await run_in_threadpool(
        document_service.list_documents,
        settings,
        page,
        page_size,
        search,
        status,
        file_type,
        source_type,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentRecordSchema,
    responses={404: {"model": ErrorResponse}},
    summary="Get document ingestion metadata and quality report",
)
async def get_document(
    document_id: str,
    settings: Settings = Depends(get_settings),
) -> DocumentRecordSchema:
    return await run_in_threadpool(
        document_service.get_document_detail, settings, document_id
    )


@router.get(
    "/{document_id}/content",
    response_model=DocumentContentResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Get raw and/or cleaned extracted text",
)
async def get_document_content(
    document_id: str,
    view: str = Query(default="cleaned", description="raw, cleaned, or both"),
    page: Optional[int] = Query(default=None, ge=1),
    settings: Settings = Depends(get_settings),
) -> DocumentContentResponse:
    return await run_in_threadpool(
        document_service.get_document_content, settings, document_id, view, page
    )


@router.get(
    "/{document_id}/preview",
    response_model=DocumentPreviewResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get unit-by-unit raw vs cleaned preview",
)
async def get_document_preview(
    document_id: str,
    settings: Settings = Depends(get_settings),
) -> DocumentPreviewResponse:
    return await run_in_threadpool(
        document_service.get_document_preview, settings, document_id
    )


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentRecordSchema,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Reprocess document from immutable original file",
)
async def reprocess_document(
    document_id: str,
    settings: Settings = Depends(get_settings),
) -> DocumentRecordSchema:
    return await run_in_threadpool(
        document_service.reprocess_document, settings, document_id
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    responses={403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Safely delete an uploaded document (sample policies are protected)",
)
async def delete_document(
    document_id: str,
    settings: Settings = Depends(get_settings),
) -> DeleteDocumentResponse:
    return await run_in_threadpool(
        document_service.delete_document, settings, document_id
    )


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    responses={404: {"model": ErrorResponse}},
    summary="List chunks and chunk status for a specific document",
)
async def get_document_chunks(
    document_id: str,
    active_only: bool = Query(default=True),
    settings: Settings = Depends(get_settings),
) -> DocumentChunksResponse:
    return await run_in_threadpool(
        chunk_service.get_document_chunks, settings, document_id, active_only
    )


@router.post(
    "/{document_id}/chunks/regenerate",
    response_model=ChunkGenerateResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Regenerate chunks for a document using specified strategy/config",
)
async def regenerate_document_chunks(
    document_id: str,
    payload: ChunkConfigInput = ChunkConfigInput(),
    settings: Settings = Depends(get_settings),
) -> ChunkGenerateResponse:
    return await run_in_threadpool(
        chunk_service.regenerate_document_chunks, settings, document_id, payload
    )


@router.get(
    "/{document_id}/embeddings",
    response_model=EmbeddingListResponse,
    responses={404: {"model": ErrorResponse}},
    summary="List active embeddings for a specific document",
)
async def get_document_embeddings(
    document_id: str,
    settings: Settings = Depends(get_settings),
) -> EmbeddingListResponse:
    return await run_in_threadpool(
        embedding_service.get_document_embeddings, settings, document_id
    )


@router.post(
    "/{document_id}/embeddings/regenerate",
    response_model=GenerateEmbeddingsResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Regenerate embeddings for a document's active chunks",
)
async def regenerate_document_embeddings(
    document_id: str,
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
        True,
        document_id,
    )

