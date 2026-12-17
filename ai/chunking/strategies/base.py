"""Shared source-span mapping and traceability helpers for chunking strategies."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class UnitSpan:
    """Global character range of a document unit inside canonical cleaned_text."""

    unit_index: int
    unit_type: str
    page_number: Optional[int]
    section_title: Optional[str]
    line_start: Optional[int]
    line_end: Optional[int]
    text: str
    char_start: int
    char_end: int


def build_canonical_unit_spans(
    units: List[Dict[str, Any]],
) -> Tuple[str, List[UnitSpan]]:
    """
    Build canonical cleaned document text and exact unit offset boundaries.

    Every non-empty unit is joined with '\\n\\n' so character offsets map
    1-to-1 back to unit_index, page_number, section_title, and line numbers.
    """
    spans: List[UnitSpan] = []
    parts: List[str] = []
    cursor = 0

    for u in units:
        text = (u.get("cleaned_text") or "").strip()
        if not text:
            continue
        if parts:
            cursor += 2  # Account for "\n\n" separator
        start = cursor
        end = start + len(text)
        parts.append(text)
        spans.append(
            UnitSpan(
                unit_index=int(u["unit_index"]),
                unit_type=str(u.get("unit_type", "paragraph")),
                page_number=u.get("page_number"),
                section_title=u.get("section_title"),
                line_start=u.get("line_start"),
                line_end=u.get("line_end"),
                text=text,
                char_start=start,
                char_end=end,
            )
        )
        cursor = end

    return "\n\n".join(parts), spans


def trim_span(
    full_text: str, start: int, end: int
) -> Tuple[str, int, int]:
    """Trim leading/trailing whitespace while keeping exact char_start/char_end."""
    s = max(0, start)
    e = min(len(full_text), end)
    while s < e and full_text[s].isspace():
        s += 1
    while e > s and full_text[e - 1].isspace():
        e -= 1
    return full_text[s:e], s, e


def resolve_source_references(
    unit_spans: List[UnitSpan],
    char_start: int,
    char_end: int,
) -> Tuple[List[int], List[int], List[Dict[str, Any]], Optional[str]]:
    """
    Map a global [char_start, char_end) span back to intersecting document units,
    sorted non-null PDF page numbers, detailed offset records, and dominant section title.
    """
    unit_ids: List[int] = []
    pages: List[int] = []
    offsets: List[Dict[str, Any]] = []
    section_title: Optional[str] = None

    for u in unit_spans:
        if u.char_end <= char_start or u.char_start >= char_end:
            continue
        inter_start = max(char_start, u.char_start)
        inter_end = min(char_end, u.char_end)
        unit_ids.append(u.unit_index)
        if u.page_number is not None and u.page_number not in pages:
            pages.append(u.page_number)
        if section_title is None and u.section_title and u.unit_type != "page":
            section_title = u.section_title

        offsets.append(
            {
                "unit_index": u.unit_index,
                "unit_type": u.unit_type,
                "page_number": u.page_number,
                "section_title": u.section_title,
                "line_start": u.line_start,
                "line_end": u.line_end,
                "global_char_start": inter_start,
                "global_char_end": inter_end,
                "unit_char_start": inter_start - u.char_start,
                "unit_char_end": inter_end - u.char_start,
            }
        )

    pages.sort()
    return unit_ids, pages, offsets, section_title


def build_contextual_heading(
    policy_id: Optional[str],
    policy_title: Optional[str],
    section_heading: Optional[str],
) -> Optional[str]:
    """Build optional contextual heading kept separate from original chunk_text."""
    parts = [p.strip() for p in (policy_id, policy_title, section_heading) if p and p.strip()]
    return " | ".join(parts) if parts else None

