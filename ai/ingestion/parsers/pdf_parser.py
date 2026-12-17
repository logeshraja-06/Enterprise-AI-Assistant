"""PDF text and page-level metadata parser built on PyPDF."""

import io
import time
from typing import Any, Dict, List

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ai.ingestion.models import ContentUnit, ParsedDocument


class PDFParsingError(Exception):
    """Raised when a PDF is corrupted or password-protected."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def parse_pdf_bytes(content: bytes, filename: str = "document.pdf") -> ParsedDocument:
    """
    Extract page-by-page text and metadata from PDF bytes using PyPDF.

    - Preserves 1-based PDF page numbers and page boundaries.
    - Rejects password-protected or corrupted PDFs cleanly.
    - Detects scanned / image-only PDFs and flags `ocr_required=True`
      without running OCR.
    """
    started = time.perf_counter()
    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise PDFParsingError(
            "CORRUPTED_FILE",
            f"Unable to parse PDF '{filename}': file appears corrupted ({exc}).",
        ) from exc

    if reader.is_encrypted:
        raise PDFParsingError(
            "PASSWORD_PROTECTED_FILE",
            f"PDF '{filename}' is encrypted/password-protected and cannot be ingested without decryption.",
        )

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise PDFParsingError(
            "CORRUPTED_FILE",
            f"Unable to read PDF page tree in '{filename}': {exc}.",
        ) from exc

    if page_count == 0:
        raise PDFParsingError(
            "CORRUPTED_FILE",
            f"PDF '{filename}' contains 0 pages.",
        )

    raw_meta: Dict[str, Any] = {}
    if reader.metadata:
        for key in ("/Title", "/Author", "/Subject", "/Creator", "/Producer"):
            val = reader.metadata.get(key)
            if val:
                raw_meta[key.lstrip("/").lower()] = str(val).strip()

    units: List[ContentUnit] = []
    doc_warnings: List[str] = []
    total_non_ws_chars = 0
    total_images = 0

    for idx, page in enumerate(reader.pages, start=1):
        page_warnings: List[str] = []
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            page_text = ""
            warn = f"Page {idx}: text extraction raised an error ({exc})."
            page_warnings.append(warn)
            doc_warnings.append(warn)

        non_ws = len("".join(page_text.split()))
        total_non_ws_chars += non_ws

        try:
            page_image_count = len(page.images)
        except Exception:
            page_image_count = 0
        total_images += page_image_count

        if non_ws == 0:
            if page_image_count > 0:
                warn = (
                    f"Page {idx}: no selectable text found ({page_image_count} image object(s) detected); "
                    "likely scanned content."
                )
            else:
                warn = f"Page {idx}: no extractable text found."
            page_warnings.append(warn)
            doc_warnings.append(warn)

        units.append(
            ContentUnit(
                unit_index=idx - 1,
                unit_type="page",
                raw_text=page_text,
                page_number=idx,
                section_title=f"Page {idx}",
                warnings=page_warnings,
            )
        )

    # Detect scanned / image-only PDFs (no OCR implemented in Phase 2)
    ocr_required = total_non_ws_chars < 20 or (
        total_images > 0 and (total_non_ws_chars / max(page_count, 1)) < 15
    )
    if ocr_required:
        doc_warnings.append(
            "OCR_REQUIRED: Minimal or zero selectable text extracted across PDF pages. "
            "Document appears scanned or image-only; OCR is not implemented in Phase 2."
        )

    combined_raw = "\n\n".join(unit.raw_text for unit in units if unit.raw_text)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

    return ParsedDocument(
        file_type="pdf",
        raw_text=combined_raw,
        units=units,
        page_count=page_count,
        source_metadata=raw_meta,
        warnings=doc_warnings,
        ocr_required=ocr_required,
        extraction_time_ms=elapsed_ms,
    )

