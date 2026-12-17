"""Plain-text (.txt) parser with UTF-8 / UTF-8-BOM support and line references."""

import time
from typing import List

from ai.ingestion.models import ContentUnit, ParsedDocument


def decode_text_safely(content: bytes) -> tuple[str, List[str]]:
    """Decode UTF-8 / UTF-8-BOM bytes safely, reporting replacement warnings if needed."""
    warnings: List[str] = []
    try:
        return content.decode("utf-8-sig"), warnings
    except UnicodeDecodeError:
        warnings.append(
            "Input bytes were not strict UTF-8; decoded using replacement characters (U+FFFD)."
        )
        return content.decode("utf-8-sig", errors="replace"), warnings


def parse_txt_bytes(content: bytes, filename: str = "document.txt") -> ParsedDocument:
    """Parse plain text preserving paragraph boundaries and 1-based line references."""
    started = time.perf_counter()
    text, warnings = decode_text_safely(content)
    lines = text.splitlines()

    units: List[ContentUnit] = []
    para_lines: List[str] = []
    para_start = 1
    unit_idx = 0

    for line_no, line in enumerate(lines, start=1):
        if line.strip() == "":
            if para_lines:
                units.append(
                    ContentUnit(
                        unit_index=unit_idx,
                        unit_type="paragraph",
                        raw_text="\n".join(para_lines),
                        page_number=None,
                        section_title=f"Lines {para_start}-{line_no - 1}",
                        line_start=para_start,
                        line_end=line_no - 1,
                    )
                )
                unit_idx += 1
                para_lines = []
            para_start = line_no + 1
        else:
            if not para_lines:
                para_start = line_no
            para_lines.append(line)

    if para_lines:
        units.append(
            ContentUnit(
                unit_index=unit_idx,
                unit_type="paragraph",
                raw_text="\n".join(para_lines),
                page_number=None,
                section_title=f"Lines {para_start}-{len(lines)}",
                line_start=para_start,
                line_end=len(lines),
            )
        )

    if not text.strip():
        warnings.append(f"Text file '{filename}' contains only whitespace.")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    return ParsedDocument(
        file_type="txt",
        raw_text=text,
        units=units,
        page_count=None,
        source_metadata={},
        warnings=warnings,
        ocr_required=False,
        extraction_time_ms=elapsed_ms,
    )

