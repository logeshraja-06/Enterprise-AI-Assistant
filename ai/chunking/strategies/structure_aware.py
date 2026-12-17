"""Strategy C: Structure-aware Policy Chunking (Default Phase 3 Strategy).

Preserves policy titles, numbered/Markdown section headings, paragraphs, bullet
conditions, and table rows together without inventing semantic embeddings.
Falls back safely to recursive splitting when a single section exceeds the
configured token budget.
"""

from dataclasses import dataclass
import re
from typing import List, Optional

from ai.chunking.models import ChunkConfig, DraftChunk
from ai.chunking.strategies.base import (
    UnitSpan,
    build_contextual_heading,
    resolve_source_references,
    trim_span,
)
from ai.chunking.strategies.recursive import (
    _recursive_atomic_spans,
    pack_spans_with_overlap,
)
from ai.chunking.tokenizer import MiniLMTokenizerManager

# Matches numbered policy headings (e.g., "1. Purpose and Scope") or Markdown ATX headings ("## 2. Paid Time Off")
NUMBERED_HEADING_RE = re.compile(r"^(?:#{1,6}\s+)?(\d+(?:\.\d+)?\.\s+[A-Z].{2,110})$")
MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.{2,120})$")


@dataclass
class _StructuralSection:
    heading: Optional[str]
    char_start: int
    char_end: int
    is_header_metadata: bool = False


def _detect_heading_title(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped:
        return None
    m_md = MARKDOWN_HEADING_RE.match(stripped)
    if m_md:
        return m_md.group(1).strip()
    m_num = NUMBERED_HEADING_RE.match(stripped)
    if m_num and not stripped.startswith("- "):
        # Avoid mistaking list item sentences ending in periods for headings
        if not stripped.endswith(".") and ":" not in stripped[:40]:
            return m_num.group(1).strip()
    return None


def _extract_structural_sections(
    full_text: str, unit_spans: List[UnitSpan]
) -> List[_StructuralSection]:
    """
    Segment cleaned document text into logical policy sections while keeping
    exact global character spans.
    """
    sections: List[_StructuralSection] = []
    lines = full_text.splitlines(keepends=True)
    if not lines:
        return []

    current_heading: Optional[str] = "Document Header & Metadata"
    sec_start = 0
    cursor = 0
    is_first = True

    # If units themselves are explicit non-page sections (e.g. DOCX/MD), respect boundaries
    for line in lines:
        line_len = len(line)
        heading = _detect_heading_title(line)
        if heading is not None and cursor > sec_start:
            _, ts, te = trim_span(full_text, sec_start, cursor)
            if ts < te:
                sections.append(
                    _StructuralSection(
                        heading=current_heading,
                        char_start=ts,
                        char_end=te,
                        is_header_metadata=is_first,
                    )
                )
                is_first = False
            current_heading = heading
            sec_start = cursor
        elif heading is not None and cursor == sec_start:
            current_heading = heading

        cursor += line_len

    _, ts, te = trim_span(full_text, sec_start, len(full_text))
    if ts < te:
        sections.append(
            _StructuralSection(
                heading=current_heading,
                char_start=ts,
                char_end=te,
                is_header_metadata=is_first,
            )
        )

    # Enrich heading from DOCX/MD unit metadata when no numbered heading was detected
    if len(sections) == 1 and unit_spans:
        doc_unit_sections = [
            u for u in unit_spans if u.unit_type != "page" and u.section_title
        ]
        if len(doc_unit_sections) > 1:
            # Group contiguous units sharing the same section_title
            grouped: List[_StructuralSection] = []
            cur_title = doc_unit_sections[0].section_title
            g_start = doc_unit_sections[0].char_start
            g_end = doc_unit_sections[0].char_end
            for u in unit_spans[1:]:
                u_title = u.section_title or cur_title
                if u.unit_type == "section" or u_title != cur_title:
                    _, gts, gte = trim_span(full_text, g_start, g_end)
                    if gts < gte:
                        grouped.append(
                            _StructuralSection(
                                heading=cur_title, char_start=gts, char_end=gte
                            )
                        )
                    cur_title = u_title
                    g_start = u.char_start
                    g_end = u.char_end
                else:
                    g_end = u.char_end
            _, gts, gte = trim_span(full_text, g_start, g_end)
            if gts < gte:
                grouped.append(
                    _StructuralSection(heading=cur_title, char_start=gts, char_end=gte)
                )
            if grouped:
                return grouped

    return sections


def chunk_structure_aware(
    full_text: str,
    unit_spans: List[UnitSpan],
    config: ChunkConfig,
    tokenizer: MiniLMTokenizerManager,
    policy_id: Optional[str] = None,
    policy_title: Optional[str] = None,
) -> List[DraftChunk]:
    """
    Structure-aware chunking:
    1. Segments document by policy sections (title/metadata, numbered headings, tables).
    2. Keeps standalone policy sections intact when within token budget (preserving
       meaningful rules/exceptions even if below min_chunk_tokens).
    3. Splits oversized sections recursively along paragraph/line/sentence boundaries
       with configured overlap, keeping contextual heading within the 256-token model limit.
    """
    if not full_text.strip():
        return []

    sections = _extract_structural_sections(full_text, unit_spans)
    chunks: List[DraftChunk] = []
    chunk_idx = 0

    for sec in sections:
        sec_text = full_text[sec.char_start : sec.char_end]
        ctx_heading = build_contextual_heading(policy_id, policy_title, sec.heading)
        heading_tokens = (
            tokenizer.count_tokens(ctx_heading + "\n", add_special_tokens=False)
            if ctx_heading
            else 0
        )
        effective_budget = min(
            config.chunk_size_tokens,
            max(16, config.max_encoded_sequence_length - 2 - heading_tokens),
        )

        sec_tokens = tokenizer.count_tokens(sec_text, add_special_tokens=False)
        if sec_tokens <= effective_budget:
            unit_ids, pages, char_offsets, _ = resolve_source_references(
                unit_spans, sec.char_start, sec.char_end
            )
            notes: List[str] = []
            if sec_tokens < config.min_chunk_tokens:
                notes.append(
                    f"Kept standalone policy section ({sec_tokens} tokens < min_preferred {config.min_chunk_tokens}) to avoid merging unrelated rules."
                )
            chunks.append(
                DraftChunk(
                    chunk_index=chunk_idx,
                    chunk_text=sec_text,
                    section_heading=sec.heading,
                    contextual_heading=ctx_heading,
                    source_unit_ids=unit_ids,
                    source_page_numbers=pages,
                    source_character_offsets=char_offsets,
                    overlap_token_count=0,
                    strategy_notes=notes,
                )
            )
            chunk_idx += 1
        else:
            # Oversized section: recursively split inside section boundaries
            atomic = _recursive_atomic_spans(
                full_text=full_text,
                start=sec.char_start,
                end=sec.char_end,
                max_tokens=effective_budget,
                tokenizer=tokenizer,
                level=0,
            )
            packed = pack_spans_with_overlap(
                full_text=full_text,
                atomic_spans=atomic,
                max_tokens=effective_budget,
                overlap_tokens=config.chunk_overlap_tokens,
                tokenizer=tokenizer,
            )
            for p_start, p_end, ov_tokens in packed:
                sub_text, ts, te = trim_span(full_text, p_start, p_end)
                if not sub_text:
                    continue
                unit_ids, pages, char_offsets, _ = resolve_source_references(
                    unit_spans, ts, te
                )
                chunks.append(
                    DraftChunk(
                        chunk_index=chunk_idx,
                        chunk_text=sub_text,
                        section_heading=sec.heading,
                        contextual_heading=ctx_heading,
                        source_unit_ids=unit_ids,
                        source_page_numbers=pages,
                        source_character_offsets=char_offsets,
                        overlap_token_count=ov_tokens,
                        strategy_notes=[
                            "Section exceeded token budget; split recursively along paragraph/sentence boundaries."
                        ],
                    )
                )
                chunk_idx += 1

    return chunks

