"""Strategy B: Recursive hierarchical chunking (paragraphs -> lines -> sentences -> words -> tokens)."""

import re
from typing import List, Optional, Tuple

from ai.chunking.models import ChunkConfig, DraftChunk
from ai.chunking.strategies.base import (
    UnitSpan,
    build_contextual_heading,
    resolve_source_references,
    trim_span,
)
from ai.chunking.tokenizer import MiniLMTokenizerManager

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_SPLIT_RE = re.compile(r"\s+")


def _split_span_by_regex(
    full_text: str, start: int, end: int, pattern: re.Pattern
) -> List[Tuple[int, int]]:
    """Split [start, end) using separator regex matches while preserving exact spans."""
    sub = full_text[start:end]
    pieces: List[Tuple[int, int]] = []
    cursor = 0
    for m in pattern.finditer(sub):
        p_start = start + cursor
        p_end = start + m.start()
        _, ts, te = trim_span(full_text, p_start, p_end)
        if ts < te:
            pieces.append((ts, te))
        cursor = m.end()
    if cursor < len(sub):
        _, ts, te = trim_span(full_text, start + cursor, end)
        if ts < te:
            pieces.append((ts, te))
    return pieces


def _split_span_by_delimiter(
    full_text: str, start: int, end: int, delim: str
) -> List[Tuple[int, int]]:
    sub = full_text[start:end]
    pieces: List[Tuple[int, int]] = []
    cursor = 0
    while True:
        idx = sub.find(delim, cursor)
        if idx == -1:
            break
        _, ts, te = trim_span(full_text, start + cursor, start + idx)
        if ts < te:
            pieces.append((ts, te))
        cursor = idx + len(delim)
    if cursor < len(sub):
        _, ts, te = trim_span(full_text, start + cursor, end)
        if ts < te:
            pieces.append((ts, te))
    return pieces


def _recursive_atomic_spans(
    full_text: str,
    start: int,
    end: int,
    max_tokens: int,
    tokenizer: MiniLMTokenizerManager,
    level: int = 0,
) -> List[Tuple[int, int]]:
    """
    Recursively decompose a span into pieces each fitting within max_tokens:
    level 0: paragraphs (\\n\\n)
    level 1: lines (\\n)
    level 2: sentences
    level 3: words
    level 4: exact token-offset slices
    """
    _, ts, te = trim_span(full_text, start, end)
    if ts >= te:
        return []

    if tokenizer.count_tokens(full_text[ts:te], add_special_tokens=False) <= max_tokens:
        return [(ts, te)]

    if level == 0:
        parts = _split_span_by_delimiter(full_text, ts, te, "\n\n")
    elif level == 1:
        parts = _split_span_by_delimiter(full_text, ts, te, "\n")
    elif level == 2:
        parts = _split_span_by_regex(full_text, ts, te, SENTENCE_SPLIT_RE)
    elif level == 3:
        parts = _split_span_by_regex(full_text, ts, te, WORD_SPLIT_RE)
    else:
        # Level 4: token-aware fallback for oversized unbroken strings
        _, _, offsets = tokenizer.encode_with_offsets(
            full_text[ts:te], add_special_tokens=False
        )
        if not offsets:
            return [(ts, te)]
        sliced: List[Tuple[int, int]] = []
        i = 0
        while i < len(offsets):
            j = min(len(offsets), i + max_tokens)
            s_off = ts + offsets[i][0]
            e_off = ts + offsets[j - 1][1]
            if s_off < e_off:
                sliced.append((s_off, e_off))
            i = j
        return sliced

    if len(parts) <= 1:
        return _recursive_atomic_spans(
            full_text, ts, te, max_tokens, tokenizer, level=level + 1
        )

    result: List[Tuple[int, int]] = []
    for p_start, p_end in parts:
        result.extend(
            _recursive_atomic_spans(
                full_text, p_start, p_end, max_tokens, tokenizer, level=level + 1
            )
        )
    return result


def pack_spans_with_overlap(
    full_text: str,
    atomic_spans: List[Tuple[int, int]],
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: MiniLMTokenizerManager,
) -> List[Tuple[int, int, int]]:
    """
    Greedily pack atomic spans into chunks <= max_tokens with trailing span overlap.

    Returns list of (char_start, char_end, overlap_token_count).
    """
    if not atomic_spans:
        return []

    packed: List[Tuple[int, int, int]] = []
    idx = 0
    n = len(atomic_spans)
    prev_end_idx = 0

    while idx < n:
        chunk_start_idx = idx
        end_idx = idx + 1

        while end_idx < n:
            cand_start = atomic_spans[chunk_start_idx][0]
            cand_end = atomic_spans[end_idx][1]
            cand_text = full_text[cand_start:cand_end]
            if tokenizer.count_tokens(cand_text, add_special_tokens=False) <= max_tokens:
                end_idx += 1
            else:
                break

        c_start = atomic_spans[chunk_start_idx][0]
        c_end = atomic_spans[end_idx - 1][1]

        # Compute actual overlap tokens carried from the previous chunk
        if chunk_start_idx < prev_end_idx and packed:
            ov_start = atomic_spans[chunk_start_idx][0]
            ov_end = atomic_spans[prev_end_idx - 1][1]
            ov_tokens = tokenizer.count_tokens(
                full_text[ov_start:ov_end], add_special_tokens=False
            )
        else:
            ov_tokens = 0

        packed.append((c_start, c_end, ov_tokens))

        if end_idx >= n:
            break

        # Compute trailing overlap index for next chunk while guaranteeing forward progress
        next_start_idx = end_idx
        if overlap_tokens > 0:
            acc_start_idx = end_idx - 1
            while acc_start_idx > chunk_start_idx:
                ov_cand = full_text[
                    atomic_spans[acc_start_idx][0] : atomic_spans[end_idx - 1][1]
                ]
                if tokenizer.count_tokens(ov_cand, add_special_tokens=False) <= overlap_tokens:
                    next_start_idx = acc_start_idx
                    acc_start_idx -= 1
                else:
                    break

        if next_start_idx <= chunk_start_idx:
            next_start_idx = chunk_start_idx + 1
            # Never start inside already-covered tail if no progress
            if next_start_idx < end_idx:
                next_start_idx = end_idx

        prev_end_idx = end_idx
        idx = next_start_idx

    return packed


def chunk_recursive(
    full_text: str,
    unit_spans: List[UnitSpan],
    config: ChunkConfig,
    tokenizer: MiniLMTokenizerManager,
    policy_id: Optional[str] = None,
    policy_title: Optional[str] = None,
) -> List[DraftChunk]:
    """Chunk an entire document recursively along natural hierarchical text boundaries."""
    if not full_text.strip():
        return []

    heading_reserve = tokenizer.count_tokens(
        build_contextual_heading(policy_id, policy_title, None) or "",
        add_special_tokens=False,
    )
    if heading_reserve > 0:
        heading_reserve += 1
    max_content_budget = min(
        config.chunk_size_tokens,
        max(16, config.max_encoded_sequence_length - 2 - heading_reserve),
    )

    atomic = _recursive_atomic_spans(
        full_text=full_text,
        start=0,
        end=len(full_text),
        max_tokens=max_content_budget,
        tokenizer=tokenizer,
        level=0,
    )
    packed = pack_spans_with_overlap(
        full_text=full_text,
        atomic_spans=atomic,
        max_tokens=max_content_budget,
        overlap_tokens=config.chunk_overlap_tokens,
        tokenizer=tokenizer,
    )

    chunks: List[DraftChunk] = []
    for chunk_idx, (c_start, c_end, ov_tokens) in enumerate(packed):
        chunk_text, ts, te = trim_span(full_text, c_start, c_end)
        if not chunk_text:
            continue
        unit_ids, pages, char_offsets, sec_title = resolve_source_references(
            unit_spans, ts, te
        )
        chunks.append(
            DraftChunk(
                chunk_index=chunk_idx,
                chunk_text=chunk_text,
                section_heading=sec_title,
                contextual_heading=build_contextual_heading(
                    policy_id, policy_title, sec_title
                ),
                source_unit_ids=unit_ids,
                source_page_numbers=pages,
                source_character_offsets=char_offsets,
                overlap_token_count=ov_tokens,
            )
        )
    return chunks

