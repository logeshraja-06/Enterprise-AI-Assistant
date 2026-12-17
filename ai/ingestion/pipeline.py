"""
End-to-end Phase 2 Document Ingestion & NLP Preprocessing Pipeline.

Orchestrates:
Upload -> Validation -> Duplicate Detection -> Immutable Storage ->
Format Parsing -> NLP Preprocessing -> Metadata Extraction ->
Quality Validation -> Persistent SQLite & Atomic JSON Storage.
"""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional
import uuid

from ai.ingestion.metadata import extract_document_metadata, load_policy_manifest_index
from ai.ingestion.models import ParsedDocument
from ai.ingestion.parsers.docx_parser import DOCXParsingError, parse_docx_bytes
from ai.ingestion.parsers.markdown_parser import parse_markdown_bytes
from ai.ingestion.parsers.pdf_parser import PDFParsingError, parse_pdf_bytes
from ai.ingestion.parsers.txt_parser import parse_txt_bytes
from ai.ingestion.preprocessing import preprocess_text
from ai.ingestion.quality import validate_document_quality
from ai.ingestion.storage import DocumentStorageRepository
from ai.ingestion.validators import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    validate_document_bytes,
)


class IngestionError(Exception):
    """Structured pipeline failure raised on validation or parsing errors."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _dispatch_parser(
    file_type: str, content: bytes, filename: str
) -> ParsedDocument:
    if file_type == "pdf":
        return parse_pdf_bytes(content, filename=filename)
    if file_type == "docx":
        return parse_docx_bytes(content, filename=filename)
    if file_type == "txt":
        return parse_txt_bytes(content, filename=filename)
    if file_type == "markdown":
        return parse_markdown_bytes(content, filename=filename)
    raise IngestionError(
        "UNSUPPORTED_FILE_TYPE",
        f"No parser registered for file type '{file_type}'.",
        status_code=400,
    )


class DocumentIngestionPipeline:
    """Modular, idempotent Phase 2 document ingestion service."""

    def __init__(
        self,
        repository: DocumentStorageRepository,
        manifest_path: Optional[Path] = None,
        policies_dir: Optional[Path] = None,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        self.repo = repository
        self.manifest_path = manifest_path
        self.policies_dir = policies_dir
        self.max_file_size_bytes = max_file_size_bytes

    def _run_parse_clean_quality(
        self,
        document_id: str,
        filename: str,
        file_type: str,
        file_size_bytes: int,
        sha256: str,
        storage_rel_path: str,
        content: bytes,
        upload_timestamp: str,
        source_type: str,
        is_reprocess: bool = False,
    ) -> Dict[str, Any]:
        total_start = time.perf_counter()

        try:
            parsed = _dispatch_parser(file_type, content, filename)
        except (PDFParsingError, DOCXParsingError) as exc:
            raise IngestionError(exc.code, exc.message, status_code=422) from exc

        preprocessed = preprocess_text(
            raw_text=parsed.raw_text,
            unit_texts=[u.raw_text for u in parsed.units],
            file_type=file_type,
        )

        # Attach per-unit cleaned text
        for unit, cleaned_u in zip(parsed.units, preprocessed.unit_cleaned_texts):
            unit.cleaned_text = cleaned_u

        metadata = extract_document_metadata(
            filename=filename,
            cleaned_text=preprocessed.cleaned_text,
            source_metadata=parsed.source_metadata,
            manifest_path=self.manifest_path,
            is_sample_policy=(source_type == "sample_policy"),
        )

        quality = validate_document_quality(parsed, preprocessed, metadata)

        if parsed.ocr_required:
            processing_status = "OCR_REQUIRED"
        elif quality.passed:
            processing_status = "PROCESSED"
        else:
            processing_status = "FAILED"

        total_ms = round((time.perf_counter() - total_start) * 1000, 3)
        now_iso = datetime.now(timezone.utc).isoformat()

        record: Dict[str, Any] = {
            "document_id": document_id,
            "original_filename": filename,
            "storage_rel_path": storage_rel_path,
            "file_type": file_type,
            "file_size_bytes": file_size_bytes,
            "sha256": sha256,
            "policy_id": metadata.policy_id,
            "policy_title": metadata.policy_title,
            "policy_version": metadata.policy_version,
            "effective_date": metadata.effective_date,
            "owner": metadata.owner,
            "category": metadata.category,
            "upload_timestamp": upload_timestamp,
            "processing_timestamp": now_iso,
            "page_count": parsed.page_count,
            "character_count": preprocessed.raw_char_count,
            "cleaned_character_count": preprocessed.cleaned_char_count,
            "word_count": preprocessed.raw_word_count,
            "cleaned_word_count": preprocessed.cleaned_word_count,
            "processing_status": processing_status,
            "extraction_warnings": quality.warnings,
            "quality_checks": [asdict(c) for c in quality.checks],
            "preprocessing_operations": [asdict(op) for op in preprocessed.operations],
            "preprocessing_version": preprocessed.preprocessing_version,
            "source_type": source_type,
            "extraction_time_ms": parsed.extraction_time_ms,
            "preprocessing_time_ms": preprocessed.preprocessing_time_ms,
            "total_time_ms": total_ms,
        }

        raw_json_payload = {
            "document_id": document_id,
            "original_filename": filename,
            "file_type": file_type,
            "sha256": sha256,
            "processing_status": processing_status,
            "raw_text": preprocessed.raw_text,
            "units": [
                {
                    "unit_index": u.unit_index,
                    "unit_type": u.unit_type,
                    "page_number": u.page_number,
                    "section_title": u.section_title,
                    "line_start": u.line_start,
                    "line_end": u.line_end,
                    "raw_text": u.raw_text,
                    "warnings": u.warnings,
                }
                for u in parsed.units
            ],
        }

        cleaned_json_payload = {
            "document_id": document_id,
            "original_filename": filename,
            "file_type": file_type,
            "sha256": sha256,
            "preprocessing_version": preprocessed.preprocessing_version,
            "processing_status": processing_status,
            "metadata": asdict(metadata),
            "cleaned_text": preprocessed.cleaned_text,
            "units": [
                {
                    "unit_index": u.unit_index,
                    "unit_type": u.unit_type,
                    "page_number": u.page_number,
                    "section_title": u.section_title,
                    "line_start": u.line_start,
                    "line_end": u.line_end,
                    "cleaned_text": u.cleaned_text,
                }
                for u in parsed.units
            ],
        }

        self.repo.save_processed_document(
            record=record,
            units=parsed.units,
            raw_payload=raw_json_payload,
            cleaned_payload=cleaned_json_payload,
            is_reprocess=is_reprocess,
        )
        return record

    def ingest_uploaded_bytes(
        self,
        filename: str,
        content: bytes,
        source_type: str = "uploaded",
        fixed_rel_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Validate, check duplicates via SHA-256, store original file immutably,
        parse, clean, validate quality, and persist results.
        """
        validation = validate_document_bytes(
            filename=filename,
            content=content,
            max_file_size_bytes=self.max_file_size_bytes,
        )
        if not validation.is_valid:
            raise IngestionError(
                validation.error_code or "VALIDATION_ERROR",
                validation.error_message or "File validation failed.",
                status_code=400,
            )

        # Duplicate detection via SHA-256
        existing = self.repo.get_by_sha256(validation.sha256)
        if existing is not None:
            return {
                "duplicate": True,
                "message": (
                    f"Duplicate content detected (identical SHA-256 to '{existing['original_filename']}'). "
                    "Skipped creating a duplicate record."
                ),
                "document": existing,
            }

        document_id = f"doc_{uuid.uuid4().hex[:12]}"
        ext = Path(validation.sanitized_filename).suffix.lower()

        if fixed_rel_path is not None:
            storage_rel_path = fixed_rel_path
            saved_new_upload = False
        else:
            storage_rel_path = self.repo.save_uploaded_original(
                document_id=document_id, extension=ext, content=content
            )
            saved_new_upload = True

        upload_ts = datetime.now(timezone.utc).isoformat()
        try:
            record = self._run_parse_clean_quality(
                document_id=document_id,
                filename=validation.sanitized_filename,
                file_type=validation.file_type,
                file_size_bytes=validation.file_size_bytes,
                sha256=validation.sha256,
                storage_rel_path=storage_rel_path,
                content=content,
                upload_timestamp=upload_ts,
                source_type=source_type,
                is_reprocess=False,
            )
        except Exception:
            # Clean up orphan uploaded file so failed processing leaves zero inconsistent state
            if saved_new_upload:
                try:
                    uploaded_file = self.repo.resolve_original_file_path(
                        storage_rel_path
                    )
                    uploaded_file.unlink(missing_ok=True)
                except Exception:
                    pass
            raise

        return {
            "duplicate": False,
            "message": f"Successfully ingested '{validation.sanitized_filename}'.",
            "document": record,
        }

    def reprocess_document(self, document_id: str) -> Dict[str, Any]:
        """Re-run parsing, preprocessing, metadata, and quality checks from immutable original."""
        existing = self.repo.get_by_id(document_id)
        if not existing:
            raise IngestionError(
                "RESOURCE_NOT_FOUND",
                f"Document '{document_id}' was not found.",
                status_code=404,
            )

        original_path = self.repo.resolve_original_file_path(
            existing["storage_rel_path"]
        )
        if not original_path.exists():
            raise IngestionError(
                "SOURCE_FILE_MISSING",
                f"Immutable source file for '{document_id}' is missing from storage.",
                status_code=404,
            )

        content = original_path.read_bytes()
        return self._run_parse_clean_quality(
            document_id=existing["document_id"],
            filename=existing["original_filename"],
            file_type=existing["file_type"],
            file_size_bytes=existing["file_size_bytes"],
            sha256=existing["sha256"],
            storage_rel_path=existing["storage_rel_path"],
            content=content,
            upload_timestamp=existing["upload_timestamp"],
            source_type=existing["source_type"],
            is_reprocess=True,
        )

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        """Safely delete an uploaded document; protect canonical sample policies."""
        existing = self.repo.get_by_id(document_id)
        if not existing:
            raise IngestionError(
                "RESOURCE_NOT_FOUND",
                f"Document '{document_id}' was not found.",
                status_code=404,
            )

        if existing["source_type"] == "sample_policy":
            raise IngestionError(
                "PROTECTED_SAMPLE_DOCUMENT",
                "Canonical Nexora synthetic sample policy documents cannot be deleted.",
                status_code=403,
            )

        self.repo.delete_document(document_id)
        return existing

    def ingest_sample_policy_pdfs(self) -> Dict[str, Any]:
        """
        Idempotently ingest all canonical Nexora Technologies policy PDFs
        from storage/documents/ and compare extracted text against Markdown sources.
        """
        if not self.manifest_path or not self.manifest_path.exists():
            raise IngestionError(
                "MANIFEST_NOT_FOUND",
                "Policy manifest.json was not found.",
                status_code=404,
            )

        manifest_idx = load_policy_manifest_index(self.manifest_path)
        # Deduplicate entries from index (indexed by both file and ID)
        seen_ids = set()
        entries: List[dict] = []
        for val in manifest_idx.values():
            pid = val.get("policy_id")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                entries.append(val)
        entries.sort(key=lambda item: item["policy_id"])

        ingested_count = 0
        duplicate_count = 0
        failed_count = 0
        results: List[Dict[str, Any]] = []
        discrepancies: List[Dict[str, Any]] = []

        for entry in entries:
            pdf_name = entry["pdf_file"]
            pdf_path = self.repo.documents_dir / pdf_name
            if not pdf_path.exists():
                failed_count += 1
                discrepancies.append(
                    {
                        "policy_id": entry["policy_id"],
                        "issue": f"Sample PDF '{pdf_name}' missing from storage/documents/.",
                    }
                )
                continue

            content = pdf_path.read_bytes()
            outcome = self.ingest_uploaded_bytes(
                filename=pdf_name,
                content=content,
                source_type="sample_policy",
                fixed_rel_path=pdf_name,
            )
            doc = outcome["document"]
            if outcome["duplicate"]:
                duplicate_count += 1
            else:
                ingested_count += 1

            results.append(
                {
                    "policy_id": doc["policy_id"],
                    "document_id": doc["document_id"],
                    "filename": doc["original_filename"],
                    "duplicate_skipped": outcome["duplicate"],
                    "processing_status": doc["processing_status"],
                    "page_count": doc["page_count"],
                    "character_count": doc["character_count"],
                    "cleaned_character_count": doc["cleaned_character_count"],
                    "word_count": doc["cleaned_word_count"],
                    "total_time_ms": doc["total_time_ms"],
                }
            )

            # Compare PDF cleaned extraction against Markdown reference source
            if self.policies_dir:
                md_path = self.policies_dir / entry["markdown_file"]
                if md_path.exists():
                    md_text = md_path.read_text(encoding="utf-8")
                    cleaned_json = self.repo.get_processed_json(
                        doc["document_id"], "cleaned"
                    )
                    cleaned_text = (
                        cleaned_json.get("cleaned_text", "") if cleaned_json else ""
                    )
                    comparison = _compare_pdf_vs_markdown(
                        policy_id=entry["policy_id"],
                        version=entry["version"],
                        pdf_cleaned_text=cleaned_text,
                        markdown_text=md_text,
                    )
                    discrepancies.append(comparison)

        return {
            "total_sample_policies": len(entries),
            "newly_ingested": ingested_count,
            "already_present_skipped": duplicate_count,
            "failed": failed_count,
            "documents": results,
            "markdown_comparison": discrepancies,
        }


def _compare_pdf_vs_markdown(
    policy_id: str,
    version: str,
    pdf_cleaned_text: str,
    markdown_text: str,
) -> Dict[str, Any]:
    """Compare PDF cleaned extraction vs Markdown reference without altering content."""
    notes: List[str] = []
    if policy_id not in pdf_cleaned_text:
        notes.append(f"Policy ID '{policy_id}' missing in PDF cleaned text.")
    if version not in pdf_cleaned_text:
        notes.append(f"Version '{version}' missing in PDF cleaned text.")

    # Check key numbers (currency/day counts) from Markdown exist in PDF extraction
    md_tokens = set(re.findall(r"\$\d+(?:,\d+)?|\b\d+\b", markdown_text))
    pdf_tokens = set(re.findall(r"\$\d+(?:,\d+)?|\b\d+\b", pdf_cleaned_text))
    missing_nums = sorted(md_tokens - pdf_tokens)
    if missing_nums:
        notes.append(f"Numeric/currency tokens present in Markdown but absent in PDF: {missing_nums}")

    return {
        "policy_id": policy_id,
        "markdown_chars": len(markdown_text),
        "pdf_cleaned_chars": len(pdf_cleaned_text),
        "policy_id_preserved": policy_id in pdf_cleaned_text,
        "version_preserved": version in pdf_cleaned_text,
        "missing_numeric_tokens": missing_nums,
        "status": "consistent" if not notes else "discrepancy_detected",
        "notes": notes
        if notes
        else ["PDF extraction matches Markdown key identifiers, versions, and numeric facts; minor char delta reflects PDF layout/headers vs Markdown syntax."],
    }

