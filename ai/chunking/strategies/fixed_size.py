"""Strategy A: Fixed-size Token Chunking using actual MiniLM token offsets."""

from typing import List, Optional

from ai.chunking.models import ChunkConfig, DraftChunk
from ai.chunking.strategies.base import (
    UnitSpan,
    build_contextual_heading,
    resolve_source_references,
    trim_span,
)
from ai.chunking.tokenizer import MiniLMTokenizerManager


def chunk_fixed_size(
    full_text: str,
    unit_spans: List[UnitSpan],
    config: ChunkConfig,
    tokenizer: MiniLMTokenizerManager,
    policy_id: Optional[str] = None,
    policy_title: Optional[str] = None,
) -> List[DraftChunk]:
    """
    Split text into fixed-size token windows with configurable token overlap.

    Uses tokenizer offset mapping to slice exact original source text and snaps
    chunk ends backward to word/whitespace boundaries where possible so words and
    identifiers (e.g., POL-HR-001) are not corrupted.
    """
    if not full_text.strip():
        return []

    token_ids, _, offsets = tokenizer.encode_with_offsets(
        full_text, add_special_tokens=False
    )
    total_tokens = len(token_ids)
    if total_tokens == 0:
        return []

    # Reserve room for contextual heading + [CLS]/[SEP] if needed so encoded_token_count stays safe
    heading_reserve = tokenizer.count_tokens(
        build_contextual_heading(policy_id, policy_title, None) or "",
        add_special_tokens=False,
    )
    if heading_reserve > 0:
        heading_reserve += 1  # newline separator token
    max_content_budget = min(
        config.chunk_size_tokens,
        max(16, config.max_encoded_sequence_length - 2 - heading_reserve),
    )

    chunks: List[DraftChunk] = []
    start_tok = 0
    prev_end_tok = 0
    chunk_idx = 0

    while start_tok < total_tokens:
        raw_end_tok = min(total_tokens, start_tok + max_content_budget)
        end_tok = raw_end_tok

        # Snap backward to a whitespace boundary to avoid slicing mid-word / mid-identifier
        if end_tok < total_tokens:
            min_snap = start_tok + max(1, max_content_budget // 2)
            snapped = None
            for candidate in range(end_tok, min_snap - 1, -1):
                c_end = offsets[candidate - 1][1]
                if c_end < len(full_text) and full_text[c_end].isspace():
                    snapped = candidate
                    break
            if snapped is not None:
                end_tok = snapped

        char_start = offsets[start_tok][0]
        char_end = offsets[end_tok - 1][1]
        chunk_text, trimmed_start, trimmed_end = trim_span(
            full_text, char_start, char_end
        )

        if chunk_text:
            unit_ids, pages, char_offsets, sec_title = resolve_source_references(
                unit_spans, trimmed_start, trimmed_end
            )
            overlap_tokens = max(0, prev_end_tok - start_tok) if chunk_idx > 0 else 0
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
                    overlap_token_count=overlap_tokens,
                )
            )
            chunk_idx += 1

        if end_tok >= total_tokens:
            break

        # Advance strictly forward to guarantee termination
        next_start = end_tok - config.chunk_overlap_tokens
        if next_start <= start_tok:
            next_start = start_tok + 1
        prev_end_tok = end_tok
        start_tok = next_start

    return chunks

