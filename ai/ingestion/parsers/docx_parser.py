"""DOCX parser using python-docx preserving headings, paragraphs, and tables."""

import io
import time
from typing import Any, Dict, List

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from ai.ingestion.models import ContentUnit, ParsedDocument


class DOCXParsingError(Exception):
    """Raised when a DOCX file cannot be parsed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _iter_block_items(doc: Document):
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def parse_docx_bytes(content: bytes, filename: str = "document.docx") -> ParsedDocument:
    """
    Extract ordered headings, paragraphs, tables, and core properties from DOCX.

    Does NOT fabricate page numbers because DOCX pagination depends on rendering;
    records section_title and unit_index references instead.
    """
    started = time.perf_counter()
    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DOCXParsingError(
            "CORRUPTED_FILE",
            f"Unable to parse DOCX '{filename}': {exc}.",
        ) from exc

    source_meta: Dict[str, Any] = {}
    props = doc.core_properties
    if props.title:
        source_meta["title"] = props.title.strip()
    if props.author:
        source_meta["author"] = props.author.strip()
    if props.subject:
        source_meta["subject"] = props.subject.strip()
    if props.created:
        source_meta["created"] = props.created.isoformat()

    units: List[ContentUnit] = []
    warnings: List[str] = []
    current_section = "Document Body"
    unit_idx = 0

    for block in _iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = (block.text or "").strip()
            if not text:
                continue
            style_name = (block.style.name if block.style else "") or ""
            is_heading = style_name.lower().startswith("heading") or style_name.lower() == "title"
            if is_heading:
                current_section = text
                unit_type = "section"
            else:
                unit_type = "paragraph"

            units.append(
                ContentUnit(
                    unit_index=unit_idx,
                    unit_type=unit_type,
                    raw_text=text,
                    page_number=None,  # Never fabricate DOCX page numbers
                    section_title=current_section,
                )
            )
            unit_idx += 1

        elif isinstance(block, Table):
            rows_text: List[str] = []
            for row in block.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows_text.append("| " + " | ".join(cells) + " |")
            if rows_text:
                units.append(
                    ContentUnit(
                        unit_index=unit_idx,
                        unit_type="table",
                        raw_text="\n".join(rows_text),
                        page_number=None,
                        section_title=current_section,
                    )
                )
                unit_idx += 1

    if not units:
        warnings.append("DOCX document contained no non-empty paragraphs or tables.")

    combined_raw = "\n\n".join(u.raw_text for u in units)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

    return ParsedDocument(
        file_type="docx",
        raw_text=combined_raw,
        units=units,
        page_count=None,
        source_metadata=source_meta,
        warnings=warnings,
        ocr_required=False,
        extraction_time_ms=elapsed_ms,
    )

