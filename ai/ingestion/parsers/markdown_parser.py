"""Markdown parser preserving headings, tables, paragraphs, and line references."""

import re
import time
from typing import List

from ai.ingestion.models import ContentUnit, ParsedDocument
from ai.ingestion.parsers.txt_parser import decode_text_safely

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown_bytes(
    content: bytes, filename: str = "document.md"
) -> ParsedDocument:
    """
    Parse Markdown preserving ATX headings, Markdown tables, paragraphs,
    and 1-based line references.
    """
    started = time.perf_counter()
    text, warnings = decode_text_safely(content)
    lines = text.splitlines()

    units: List[ContentUnit] = []
    current_section = "Document Header"
    buf: List[str] = []
    buf_start = 1
    buf_type = "paragraph"
    unit_idx = 0

    def flush_buffer(end_line: int) -> None:
        nonlocal unit_idx, buf
        if buf:
            units.append(
                ContentUnit(
                    unit_index=unit_idx,
                    unit_type=buf_type,
                    raw_text="\n".join(buf),
                    page_number=None,
                    section_title=current_section,
                    line_start=buf_start,
                    line_end=end_line,
                )
            )
            unit_idx += 1
            buf = []

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        heading_match = HEADING_RE.match(stripped)

        if heading_match:
            flush_buffer(line_no - 1)
            current_section = heading_match.group(2).strip()
            units.append(
                ContentUnit(
                    unit_index=unit_idx,
                    unit_type="section",
                    raw_text=stripped,
                    page_number=None,
                    section_title=current_section,
                    line_start=line_no,
                    line_end=line_no,
                )
            )
            unit_idx += 1
            buf_start = line_no + 1
            buf_type = "paragraph"
            continue

        if stripped == "":
            flush_buffer(line_no - 1)
            buf_start = line_no + 1
            buf_type = "paragraph"
            continue

        is_table_line = stripped.startswith("|") and "|" in stripped[1:]
        if not buf:
            buf_start = line_no
            buf_type = "table" if is_table_line else "paragraph"
        elif is_table_line and buf_type != "table":
            flush_buffer(line_no - 1)
            buf_start = line_no
            buf_type = "table"
        elif not is_table_line and buf_type == "table":
            flush_buffer(line_no - 1)
            buf_start = line_no
            buf_type = "paragraph"

        buf.append(line)

    flush_buffer(len(lines))

    if not text.strip():
        warnings.append(f"Markdown file '{filename}' contains only whitespace.")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return ParsedDocument(
        file_type="markdown",
        raw_text=text,
        units=units,
        page_count=None,
        source_metadata={},
        warnings=warnings,
        ocr_required=False,
        extraction_time_ms=elapsed_ms,
    )

