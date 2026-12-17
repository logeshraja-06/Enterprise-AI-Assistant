"""Chunk quality validation and source-span coverage verification (Phase 3)."""

import re
import statistics
from typing import Dict, List, Tuple

from ai.chunking.models import ChunkConfig, ChunkQualityReport, ChunkRecord
from ai.chunking.strategies.base import UnitSpan

POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]{2,6}-\d{3}\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
CURRENCY_RE = re.compile(r"\$\d+(?:,\d{3})*(?:\.\d{2})?")
DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
NEGATION_RE = re.compile(
    r"\b(not|never|cannot|can't|no|prohibited|excluded|ineligible|must not)\b",
    re.IGNORECASE,
)
RULE_EXCEPTION_HINT_RE = re.compile(
    r"\b(unless|except|however|provided that|subject to|only if)\b",
    re.IGNORECASE,
)


def _merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping [start, end) character intervals to measure true coverage."""
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: List[List[int]] = [[sorted_iv[0][0], sorted_iv[0][1]]]
    for s, e in sorted_iv[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def validate_chunk_set(
    document_id: str,
    source_full_text: str,
    unit_spans: List[UnitSpan],
    chunks: List[ChunkRecord],
    config: ChunkConfig,
) -> ChunkQualityReport:
    """
    Validate generated chunks against the source document:
    - Non-empty content & encoded token limit compliance (<= 256)
    - Source references & character-span coverage (accounting for overlap)
    - Duplicate chunk detection
    - Preservation of policy IDs, numbers, currency, dates, percentages, and negations
    - Warnings if a chunk ends right before a rule/exception boundary
    """
    warnings: List[str] = []
    if not source_full_text.strip():
        return ChunkQualityReport(
            document_id=document_id,
            strategy=config.strategy,
            passed=False,
            total_chunks=0,
            min_tokens=0,
            max_tokens=0,
            avg_tokens=0.0,
            median_tokens=0.0,
            total_chunk_tokens=0,
            overlap_duplicated_tokens=0,
            source_coverage_ratio=0.0,
            missing_source_spans=[],
            token_limit_violations=0,
            duplicate_chunk_count=0,
            preserved_policy_ids=True,
            preserved_numbers_count=(0, 0),
            preserved_negations_count=(0, 0),
            warnings=["Source cleaned text is empty; 0 chunks generated."],
        )

    if not chunks:
        return ChunkQualityReport(
            document_id=document_id,
            strategy=config.strategy,
            passed=False,
            total_chunks=0,
            min_tokens=0,
            max_tokens=0,
            avg_tokens=0.0,
            median_tokens=0.0,
            total_chunk_tokens=0,
            overlap_duplicated_tokens=0,
            source_coverage_ratio=0.0,
            missing_source_spans=[{"start": 0, "end": len(source_full_text)}],
            token_limit_violations=0,
            duplicate_chunk_count=0,
            preserved_policy_ids=False,
            preserved_numbers_count=(len(NUMBER_RE.findall(source_full_text)), 0),
            preserved_negations_count=(len(NEGATION_RE.findall(source_full_text)), 0),
            warnings=["Non-empty document yielded 0 chunks."],
        )

    token_counts = [c.token_count for c in chunks]
    overlap_tokens_total = sum(c.overlap_token_count for c in chunks)
    total_chunk_tokens = sum(token_counts)

    limit_violations = 0
    seen_hashes: Dict[str, int] = {}
    duplicate_chunks = 0
    covered_intervals: List[Tuple[int, int]] = []

    for c in chunks:
        if not c.chunk_text.strip():
            warnings.append(f"Chunk {c.chunk_index} is empty.")
        if c.encoded_token_count > config.max_encoded_sequence_length:
            limit_violations += 1
            msg = (
                f"Encoded token count ({c.encoded_token_count}) exceeds effective limit "
                f"{config.max_encoded_sequence_length}."
            )
            c.quality_warnings.append(msg)
            warnings.append(f"Chunk {c.chunk_index}: {msg}")
        if not c.source_unit_ids or not c.source_character_offsets:
            msg = "Missing source unit/character references."
            c.quality_warnings.append(msg)
            warnings.append(f"Chunk {c.chunk_index}: {msg}")

        for off in c.source_character_offsets:
            covered_intervals.append(
                (int(off["global_char_start"]), int(off["global_char_end"]))
            )

        if c.chunk_content_hash in seen_hashes:
            duplicate_chunks += 1
            msg = f"Duplicate chunk content matching chunk index {seen_hashes[c.chunk_content_hash]}."
            c.quality_warnings.append(msg)
            warnings.append(f"Chunk {c.chunk_index}: {msg}")
        else:
            seen_hashes[c.chunk_content_hash] = c.chunk_index

        # Warn when a chunk splits immediately before/at an exception clause
        tail = c.chunk_text[-80:]
        if (
            config.strategy == "fixed_size"
            and c.next_chunk_id is not None
            and RULE_EXCEPTION_HINT_RE.search(tail)
        ):
            msg = "Chunk ends near an exception/condition clause; fixed boundary may split a rule from its exception."
            c.quality_warnings.append(msg)

    # Compute true source-span coverage against non-whitespace unit spans
    merged_cov = _merge_intervals(covered_intervals)
    unit_intervals = _merge_intervals([(u.char_start, u.char_end) for u in unit_spans])

    total_unit_chars = sum(e - s for s, e in unit_intervals)
    covered_chars = 0
    missing_spans: List[Dict[str, int]] = []

    for u_s, u_e in unit_intervals:
        pos = u_s
        for c_s, c_e in merged_cov:
            if c_e <= pos:
                continue
            if c_s >= u_e:
                break
            if c_s > pos:
                gap = source_full_text[pos:c_s]
                if gap.strip():
                    missing_spans.append({"start": pos, "end": c_s})
            inter_s = max(pos, c_s)
            inter_e = min(u_e, c_e)
            if inter_e > inter_s:
                covered_chars += inter_e - inter_s
                pos = inter_e
        if pos < u_e:
            gap = source_full_text[pos:u_e]
            if gap.strip():
                missing_spans.append({"start": pos, "end": u_e})

    coverage_ratio = (
        round(min(1.0, covered_chars / total_unit_chars), 4)
        if total_unit_chars > 0
        else 1.0
    )
    if missing_spans:
        warnings.append(f"Detected {len(missing_spans)} uncovered source text span(s).")

    # Entity preservation checks (compare source set vs union of chunks)
    joined_chunks = "\n".join(c.chunk_text for c in chunks)

    src_pids = set(POLICY_ID_RE.findall(source_full_text))
    chk_pids = set(POLICY_ID_RE.findall(joined_chunks))
    pids_ok = src_pids.issubset(chk_pids)
    if not pids_ok:
        warnings.append(f"Missing policy IDs in chunks: {sorted(src_pids - chk_pids)}")

    for label, pattern in (
        ("currency values", CURRENCY_RE),
        ("dates", DATE_RE),
        ("percentages", PERCENT_RE),
    ):
        src_vals = set(pattern.findall(source_full_text))
        chk_vals = set(pattern.findall(joined_chunks))
        if not src_vals.issubset(chk_vals):
            warnings.append(
                f"Missing {label} in chunks: {sorted(src_vals - chk_vals)}"
            )

    src_nums = len(set(NUMBER_RE.findall(source_full_text)))
    chk_nums = len(set(NUMBER_RE.findall(joined_chunks)))
    src_negs = len(NEGATION_RE.findall(source_full_text))
    chk_negs = len(NEGATION_RE.findall(joined_chunks))
    if chk_negs < src_negs:
        warnings.append(
            f"Negation occurrences dropped ({src_negs} -> {chk_negs})."
        )

    passed = (
        limit_violations == 0
        and duplicate_chunks == 0
        and len(missing_spans) == 0
        and pids_ok
        and chk_negs >= src_negs
    )

    return ChunkQualityReport(
        document_id=document_id,
        strategy=config.strategy,
        passed=passed,
        total_chunks=len(chunks),
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        avg_tokens=round(statistics.mean(token_counts), 2),
        median_tokens=round(float(statistics.median(token_counts)), 2),
        total_chunk_tokens=total_chunk_tokens,
        overlap_duplicated_tokens=overlap_tokens_total,
        source_coverage_ratio=coverage_ratio,
        missing_source_spans=missing_spans,
        token_limit_violations=limit_violations,
        duplicate_chunk_count=duplicate_chunks,
        preserved_policy_ids=pids_ok,
        preserved_numbers_count=(src_nums, chk_nums),
        preserved_negations_count=(src_negs, chk_negs),
        warnings=warnings,
    )

