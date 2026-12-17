"""Backend service wrapper bridging FastAPI routes and ai.ingestion pipeline."""

from dataclasses import asdict
import math
from typing import Any, Dict, List, Optional, Tuple

from fastapi import status

from ai.embeddings.storage import EmbeddingStorageRepository
from ai.ingestion.pipeline import DocumentIngestionPipeline, IngestionError
from ai.ingestion.preprocessing import preprocess_text
from ai.ingestion.storage import DocumentStorageRepository
from app.core.config import Settings
from app.core.exceptions import AppException, ResourceNotFoundError
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentContentResponse,
    DocumentListResponse,
    DocumentPreviewResponse,
    DocumentPreviewUnitSchema,
    DocumentRecordSchema,
    DocumentStatsResponse,
    DocumentUnitSchema,
    DocumentUploadItemSchema,
    DocumentUploadResponse,
    NLPPreprocessResponse,
    PreprocessingOperationSchema,
    SampleIngestionResponse,
)


def build_pipeline(settings: Settings) -> DocumentIngestionPipeline:
    """Create repository + ingestion pipeline bound to current Settings."""
    repo = DocumentStorageRepository(
        db_path=settings.storage_database_path,
        documents_dir=settings.storage_documents_dir,
        processed_dir=settings.storage_processed_dir,
    )
    return DocumentIngestionPipeline(
        repository=repo,
        manifest_path=settings.policies_dir / "manifest.json",
        policies_dir=settings.policies_dir,
        max_file_size_bytes=settings.max_upload_file_size_bytes,
    )


def _strip_internal_fields(doc: Dict[str, Any]) -> DocumentRecordSchema:
    """Convert internal repository record into safe API schema (no disk paths)."""
    safe = {k: v for k, v in doc.items() if k != "storage_rel_path"}
    return DocumentRecordSchema(**safe)


def ingest_uploaded_files(
    settings: Settings,
    files_payload: List[Tuple[str, bytes]],
) -> DocumentUploadResponse:
    """Process single or batch uploaded files synchronously (run via threadpool)."""
    if not files_payload:
        raise AppException(
            message="No files provided for upload.",
            code="EMPTY_UPLOAD_BATCH",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if len(files_payload) > settings.max_upload_batch_size:
        raise AppException(
            message=(
                f"Batch size ({len(files_payload)}) exceeds maximum allowed batch "
                f"limit of {settings.max_upload_batch_size} files."
            ),
            code="BATCH_SIZE_EXCEEDED",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    pipeline = build_pipeline(settings)
    results: List[DocumentUploadItemSchema] = []
    processed_count = 0
    duplicate_count = 0
    failed_count = 0

    for filename, content in files_payload:
        try:
            outcome = pipeline.ingest_uploaded_bytes(
                filename=filename,
                content=content,
                source_type="uploaded",
            )
            doc_schema = _strip_internal_fields(outcome["document"])
            if outcome["duplicate"]:
                duplicate_count += 1
                results.append(
                    DocumentUploadItemSchema(
                        filename=filename,
                        status="duplicate",
                        duplicate=True,
                        message=outcome["message"],
                        document=doc_schema,
                    )
                )
            else:
                processed_count += 1
                doc_status = (
                    "ocr_required"
                    if doc_schema.processing_status == "OCR_REQUIRED"
                    else "processed"
                )
                results.append(
                    DocumentUploadItemSchema(
                        filename=filename,
                        status=doc_status,
                        duplicate=False,
                        message=outcome["message"],
                        document=doc_schema,
                    )
                )
        except IngestionError as exc:
            # For single-file uploads, surface clear HTTP error status directly
            if len(files_payload) == 1:
                raise AppException(
                    message=exc.message,
                    code=exc.code,
                    status_code=exc.status_code,
                ) from exc
            failed_count += 1
            results.append(
                DocumentUploadItemSchema(
                    filename=filename,
                    status="failed",
                    duplicate=False,
                    message=exc.message,
                    error_code=exc.code,
                )
            )

    return DocumentUploadResponse(
        total_submitted=len(files_payload),
        processed_count=processed_count,
        duplicate_count=duplicate_count,
        failed_count=failed_count,
        results=results,
    )


def ingest_samples(settings: Settings) -> SampleIngestionResponse:
    """Idempotently ingest all 8 Nexora sample policy PDFs."""
    pipeline = build_pipeline(settings)
    try:
        report = pipeline.ingest_sample_policy_pdfs()
    except IngestionError as exc:
        raise AppException(
            message=exc.message,
            code=exc.code,
            status_code=exc.status_code,
        ) from exc
    return SampleIngestionResponse(**report)


def list_documents(
    settings: Settings,
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    processing_status: Optional[str] = None,
    file_type: Optional[str] = None,
    source_type: Optional[str] = None,
) -> DocumentListResponse:
    pipeline = build_pipeline(settings)
    rows, total = pipeline.repo.list_documents(
        page=page,
        page_size=page_size,
        search=search,
        status=processing_status,
        file_type=file_type,
        source_type=source_type,
    )
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return DocumentListResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=[_strip_internal_fields(r) for r in rows],
    )


def get_document_detail(
    settings: Settings, document_id: str
) -> DocumentRecordSchema:
    pipeline = build_pipeline(settings)
    doc = pipeline.repo.get_by_id(document_id)
    if not doc:
        raise ResourceNotFoundError(
            message=f"Document '{document_id}' was not found.",
            details={"document_id": document_id},
        )
    return _strip_internal_fields(doc)


def get_document_content(
    settings: Settings,
    document_id: str,
    view: str = "cleaned",
    page_number: Optional[int] = None,
) -> DocumentContentResponse:
    pipeline = build_pipeline(settings)
    doc = pipeline.repo.get_by_id(document_id)
    if not doc:
        raise ResourceNotFoundError(
            message=f"Document '{document_id}' was not found.",
            details={"document_id": document_id},
        )

    normalized_view = view.lower()
    if normalized_view not in {"raw", "cleaned", "both"}:
        raise AppException(
            message="Query parameter 'view' must be 'raw', 'cleaned', or 'both'.",
            code="INVALID_VIEW_PARAMETER",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    units = pipeline.repo.get_document_units(document_id, page_number=page_number)
    if page_number is not None and not units:
        raise ResourceNotFoundError(
            message=f"Page {page_number} was not found for document '{document_id}'.",
            details={"document_id": document_id, "page": page_number},
        )

    raw_json = pipeline.repo.get_processed_json(document_id, "raw") or {}
    cleaned_json = pipeline.repo.get_processed_json(document_id, "cleaned") or {}

    raw_full = raw_json.get("raw_text", "") if normalized_view in {"raw", "both"} else None
    cleaned_full = (
        cleaned_json.get("cleaned_text", "")
        if normalized_view in {"cleaned", "both"}
        else None
    )

    unit_schemas = [
        DocumentUnitSchema(
            unit_index=u["unit_index"],
            unit_type=u["unit_type"],
            page_number=u["page_number"],
            section_title=u["section_title"],
            line_start=u["line_start"],
            line_end=u["line_end"],
            raw_text=u["raw_text"] if normalized_view in {"raw", "both"} else None,
            cleaned_text=(
                u["cleaned_text"] if normalized_view in {"cleaned", "both"} else None
            ),
            char_count=u["char_count"],
            cleaned_char_count=u["cleaned_char_count"],
            word_count=u["word_count"],
            warnings=u["warnings"],
        )
        for u in units
    ]

    return DocumentContentResponse(
        document_id=doc["document_id"],
        original_filename=doc["original_filename"],
        file_type=doc["file_type"],
        processing_status=doc["processing_status"],
        preprocessing_version=doc["preprocessing_version"],
        view=normalized_view,
        page_count=doc["page_count"],
        raw_text=raw_full,
        cleaned_text=cleaned_full,
        units=unit_schemas,
    )


def get_document_preview(
    settings: Settings, document_id: str
) -> DocumentPreviewResponse:
    pipeline = build_pipeline(settings)
    doc = pipeline.repo.get_by_id(document_id)
    if not doc:
        raise ResourceNotFoundError(
            message=f"Document '{document_id}' was not found.",
            details={"document_id": document_id},
        )

    units = pipeline.repo.get_document_units(document_id)
    return DocumentPreviewResponse(
        document_id=doc["document_id"],
        original_filename=doc["original_filename"],
        file_type=doc["file_type"],
        processing_status=doc["processing_status"],
        page_count=doc["page_count"],
        raw_character_count=doc["character_count"],
        cleaned_character_count=doc["cleaned_character_count"],
        raw_word_count=doc["word_count"],
        cleaned_word_count=doc["cleaned_word_count"],
        units=[
            DocumentPreviewUnitSchema(
                unit_index=u["unit_index"],
                unit_type=u["unit_type"],
                page_number=u["page_number"],
                section_title=u["section_title"],
                line_start=u["line_start"],
                line_end=u["line_end"],
                raw_text=u["raw_text"],
                cleaned_text=u["cleaned_text"],
                raw_char_count=u["char_count"],
                cleaned_char_count=u["cleaned_char_count"],
                warnings=u["warnings"],
            )
            for u in units
        ],
    )


def reprocess_document(
    settings: Settings, document_id: str
) -> DocumentRecordSchema:
    pipeline = build_pipeline(settings)
    try:
        updated = pipeline.reprocess_document(document_id)
    except IngestionError as exc:
        raise AppException(
            message=exc.message,
            code=exc.code,
            status_code=exc.status_code,
        ) from exc
    from app.services import retrieval_service

    retrieval_service.try_reconcile_on_lifecycle_change(
        settings, job_type="reprocess_document", document_id=document_id
    )
    return _strip_internal_fields(updated)


def delete_document(
    settings: Settings, document_id: str
) -> DeleteDocumentResponse:
    pipeline = build_pipeline(settings)
    try:
        deleted = pipeline.delete_document(document_id)
    except IngestionError as exc:
        raise AppException(
            message=exc.message,
            code=exc.code,
            status_code=exc.status_code,
        ) from exc
    if settings.storage_embeddings_dir.exists():
        emb_repo = EmbeddingStorageRepository(
            db_path=settings.storage_database_path,
            embeddings_dir=settings.storage_embeddings_dir,
        )
        emb_repo.cleanup_orphaned_artifacts()
    from app.services import retrieval_service

    retrieval_service.try_reconcile_on_lifecycle_change(
        settings, job_type="delete_document", document_id=document_id
    )
    return DeleteDocumentResponse(
        deleted=True,
        document_id=deleted["document_id"],
        original_filename=deleted["original_filename"],
        message=f"Safely deleted uploaded document '{deleted['original_filename']}'.",
    )


def get_document_stats(settings: Settings) -> DocumentStatsResponse:
    pipeline = build_pipeline(settings)
    return DocumentStatsResponse(**pipeline.repo.get_stats())


def run_nlp_playground(
    text: str, simulate_pdf_mode: bool = False
) -> NLPPreprocessResponse:
    """Run the exact backend preprocessing implementation for educational inspection."""
    result = preprocess_text(
        raw_text=text,
        unit_texts=None,
        file_type="pdf" if simulate_pdf_mode else "txt",
    )
    return NLPPreprocessResponse(
        raw_text=result.raw_text,
        cleaned_text=result.cleaned_text,
        raw_char_count=result.raw_char_count,
        cleaned_char_count=result.cleaned_char_count,
        raw_word_count=result.raw_word_count,
        cleaned_word_count=result.cleaned_word_count,
        preprocessing_version=result.preprocessing_version,
        preprocessing_time_ms=result.preprocessing_time_ms,
        operations=[
            PreprocessingOperationSchema(**asdict(op)) for op in result.operations
        ],
    )

