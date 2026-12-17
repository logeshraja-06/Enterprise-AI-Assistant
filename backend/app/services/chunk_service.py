"""Backend service wrapper bridging FastAPI routes and ai.chunking."""

from dataclasses import asdict
import math
from typing import Optional

from fastapi import status

from ai.chunking.models import ChunkConfig
from ai.chunking.pipeline import ChunkingPipelineError, DocumentChunkingPipeline
from ai.chunking.storage import ChunkStorageRepository
from ai.chunking.tokenizer import (
    MiniLMTokenizerManager,
    TokenizerInitializationError,
    get_tokenizer_manager,
)
from ai.ingestion.storage import DocumentStorageRepository
from app.core.config import Settings
from app.core.exceptions import AppException, ResourceNotFoundError
from app.schemas.chunks import (
    ChunkComparisonResponse,
    ChunkConfigInput,
    ChunkGenerateResponse,
    ChunkListResponse,
    ChunkPreviewResponse,
    ChunkRecordSchema,
    ChunkStatsResponse,
    DocumentChunksResponse,
    TokenItemSchema,
    TokenizerInfoResponse,
    TokenizeResponse,
)


def _get_tokenizer(settings: Settings) -> MiniLMTokenizerManager:
    return get_tokenizer_manager(cache_dir=settings.storage_tokenizer_cache_dir)


def build_chunk_pipeline(settings: Settings) -> DocumentChunkingPipeline:
    doc_repo = DocumentStorageRepository(
        db_path=settings.storage_database_path,
        documents_dir=settings.storage_documents_dir,
        processed_dir=settings.storage_processed_dir,
    )
    chunk_repo = ChunkStorageRepository(db_path=settings.storage_database_path)
    return DocumentChunkingPipeline(
        doc_repo=doc_repo,
        chunk_repo=chunk_repo,
        tokenizer_manager=_get_tokenizer(settings),
    )


def _to_chunk_config(
    settings: Settings, params: ChunkConfigInput
) -> ChunkConfig:
    tok_info = get_tokenizer_info(settings)
    cfg = ChunkConfig(
        strategy=params.strategy,
        chunk_size_tokens=params.chunk_size_tokens,
        chunk_overlap_tokens=params.chunk_overlap_tokens,
        min_chunk_tokens=params.min_chunk_tokens,
        max_encoded_sequence_length=tok_info.embedding_effective_max_length,
    )
    try:
        cfg.validate()
    except ValueError as exc:
        raise AppException(
            message=str(exc),
            code="INVALID_CHUNK_CONFIG",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc
    return cfg


def get_tokenizer_info(settings: Settings) -> TokenizerInfoResponse:
    try:
        mgr = _get_tokenizer(settings)
        return TokenizerInfoResponse(**mgr.get_info())
    except TokenizerInitializationError as exc:
        raise AppException(
            message=str(exc),
            code="TOKENIZER_INIT_ERROR",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ) from exc


def tokenize_sample_text(
    settings: Settings,
    text: str,
    include_special_tokens: bool = False,
    include_padding_truncation_demo: bool = True,
    demo_max_length: int = 12,
) -> TokenizeResponse:
    if len(text) > settings.max_tokenize_input_chars:
        raise AppException(
            message=f"Input exceeds max limit of {settings.max_tokenize_input_chars} characters.",
            code="INPUT_TOO_LARGE",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        mgr = _get_tokenizer(settings)
        res = mgr.inspect_text(text, include_special_tokens=include_special_tokens)
        demo = (
            mgr.demonstrate_padding_and_truncation(text, demo_max_length=demo_max_length)
            if include_padding_truncation_demo
            else None
        )
    except TokenizerInitializationError as exc:
        raise AppException(
            message=str(exc),
            code="TOKENIZER_INIT_ERROR",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ) from exc

    return TokenizeResponse(
        text=res.text,
        char_count=res.char_count,
        word_count=res.word_count,
        token_count=res.token_count,
        tokens=res.tokens,
        token_ids=res.token_ids,
        offsets=[[s, e] for s, e in res.offsets],
        special_tokens=res.special_tokens,
        vocab_size=res.vocab_size,
        model_identifier=res.model_identifier,
        tokenizer_revision=res.tokenizer_revision,
        tokenizer_algorithm=res.tokenizer_algorithm,
        model_advertised_max_length=res.model_advertised_max_length,
        embedding_effective_max_length=res.embedding_effective_max_length,
        is_fast=res.is_fast,
        decoded_text=res.decoded_text,
        latency_ms=res.latency_ms,
        token_items=[TokenItemSchema(**asdict(t)) for t in res.token_items],
        padding_truncation_demo=demo,
    )


def preview_chunks(
    settings: Settings,
    text: str,
    params: ChunkConfigInput,
    title: Optional[str] = None,
) -> ChunkPreviewResponse:
    cfg = _to_chunk_config(settings, params)
    pipeline = build_chunk_pipeline(settings)
    try:
        res = pipeline.preview_text(text=text, config=cfg, title=title)
    except ChunkingPipelineError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    return ChunkPreviewResponse(**res)


def generate_chunks(
    settings: Settings,
    params: ChunkConfigInput,
    document_ids: Optional[list[str]] = None,
    force_regenerate: bool = False,
) -> ChunkGenerateResponse:
    if document_ids and len(document_ids) > settings.max_chunk_batch_documents:
        raise AppException(
            message=f"Batch exceeds max limit of {settings.max_chunk_batch_documents} documents.",
            code="BATCH_SIZE_EXCEEDED",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    cfg = _to_chunk_config(settings, params)
    pipeline = build_chunk_pipeline(settings)
    try:
        res = pipeline.generate_for_corpus(
            config=cfg, document_ids=document_ids, force_regenerate=force_regenerate
        )
    except ChunkingPipelineError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    if res.get("newly_chunked_documents", 0) > 0:
        from app.services import retrieval_service

        retrieval_service.try_reconcile_on_lifecycle_change(
            settings,
            job_type="chunk_regeneration",
            document_id=document_ids[0] if document_ids and len(document_ids) == 1 else None,
        )
    return ChunkGenerateResponse(**res)


def regenerate_document_chunks(
    settings: Settings,
    document_id: str,
    params: ChunkConfigInput,
) -> ChunkGenerateResponse:
    return generate_chunks(
        settings=settings,
        params=params,
        document_ids=[document_id],
        force_regenerate=True,
    )


def list_chunks(
    settings: Settings,
    page: int = 1,
    page_size: int = 20,
    document_id: Optional[str] = None,
    policy_id: Optional[str] = None,
    strategy: Optional[str] = None,
    active_only: bool = True,
    search: Optional[str] = None,
) -> ChunkListResponse:
    pipeline = build_chunk_pipeline(settings)
    rows, total = pipeline.chunk_repo.list_chunks(
        page=page,
        page_size=page_size,
        document_id=document_id,
        policy_id=policy_id,
        strategy=strategy,
        active_only=active_only,
        search=search,
    )
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return ChunkListResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=[ChunkRecordSchema(**r) for r in rows],
    )


def get_chunk_by_id(settings: Settings, chunk_id: str) -> ChunkRecordSchema:
    pipeline = build_chunk_pipeline(settings)
    row = pipeline.chunk_repo.get_chunk_by_id(chunk_id)
    if not row:
        raise ResourceNotFoundError(
            message=f"Chunk '{chunk_id}' was not found.",
            details={"chunk_id": chunk_id},
        )
    return ChunkRecordSchema(**row)


def get_document_chunks(
    settings: Settings, document_id: str, active_only: bool = True
) -> DocumentChunksResponse:
    pipeline = build_chunk_pipeline(settings)
    doc = pipeline.doc_repo.get_by_id(document_id)
    if not doc:
        raise ResourceNotFoundError(
            message=f"Document '{document_id}' was not found.",
            details={"document_id": document_id},
        )

    status_info = pipeline.chunk_repo.get_document_chunk_status(document_id)
    rows, total = pipeline.chunk_repo.list_chunks(
        page=1, page_size=500, document_id=document_id, active_only=active_only
    )
    return DocumentChunksResponse(
        document_id=document_id,
        policy_id=doc["policy_id"],
        original_filename=doc["original_filename"],
        chunk_status=status_info["chunk_status"],
        stale_chunk_count=status_info["stale_chunk_count"],
        active_run=status_info["active_run"],
        total_chunks=total,
        chunks=[ChunkRecordSchema(**r) for r in rows],
    )


def get_chunk_stats(settings: Settings) -> ChunkStatsResponse:
    pipeline = build_chunk_pipeline(settings)
    return ChunkStatsResponse(**pipeline.chunk_repo.get_stats())


def compare_strategies(
    settings: Settings,
    chunk_size_tokens: int = 200,
    chunk_overlap_tokens: int = 30,
    min_chunk_tokens: int = 40,
    document_id: Optional[str] = None,
) -> ChunkComparisonResponse:
    pipeline = build_chunk_pipeline(settings)
    try:
        res = pipeline.compare_strategies(
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            min_chunk_tokens=min_chunk_tokens,
            document_id=document_id,
        )
    except ChunkingPipelineError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    return ChunkComparisonResponse(**res)

