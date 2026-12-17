"""
Deterministic, rule-based NLP text preprocessing pipeline (Phase 2).

Strict preservation rules:
- Preserves dates, currency values, percentages, policy IDs, email addresses.
- Preserves negation words (not, never, cannot, no, etc.) and casing.
- Preserves meaningful punctuation, headings, and paragraph boundaries.
- Never applies stop-word removal, stemming, lemmatization, or LLM rewriting.
"""

import re
import time
from typing import List, Optional, Sequence, Tuple
import unicodedata

from ai.ingestion.models import (
    PreprocessingOperationRecord,
    PreprocessingResult,
)

PREPROCESSING_VERSION = "2.0.0"

# Control characters to strip safely while preserving \n (0x0A) and \t (0x09)
CONTROL_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]"
)
HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Join hyphenated line-wrap word breaks (letters only, avoids POL-HR-001 or bullet dashes)
HYPHEN_LINEBREAK_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
PAGE_NUM_NORMALIZE_RE = re.compile(r"\bpage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)


def _normalize_for_header_footer_match(line: str) -> str:
    """Normalize whitespace and page counters to spot repeated running headers/footers."""
    collapsed = HORIZONTAL_WS_RE.sub(" ", line.strip())
    return PAGE_NUM_NORMALIZE_RE.sub("PAGE_NUM_MARKER", collapsed).lower()


def _detect_repeated_headers_footers(
    unit_texts: Sequence[str],
) -> Tuple[set[str], set[str]]:
    """
    Conservatively identify exact running headers (first 1-2 lines) or
    running footers (last 1-2 lines) repeated across >= 2 pages.
    """
    if len(unit_texts) < 2:
        return set(), set()

    header_counts: dict[str, int] = {}
    footer_counts: dict[str, int] = {}

    for text in unit_texts:
        non_empty = [ln for ln in text.splitlines() if ln.strip()]
        if not non_empty:
            continue
        top_candidates = non_empty[:2]
        bottom_candidates = non_empty[-2:]
        seen_top = set()
        for ln in top_candidates:
            sig = _normalize_for_header_footer_match(ln)
            if sig and len(sig) >= 8 and sig not in seen_top:
                seen_top.add(sig)
                header_counts[sig] = header_counts.get(sig, 0) + 1
        seen_bot = set()
        for ln in bottom_candidates:
            sig = _normalize_for_header_footer_match(ln)
            if sig and len(sig) >= 8 and sig not in seen_bot:
                seen_bot.add(sig)
                footer_counts[sig] = footer_counts.get(sig, 0) + 1

    min_repeats = max(2, len(unit_texts) // 2)
    repeated_headers = {k for k, v in header_counts.items() if v >= min_repeats}
    repeated_footers = {k for k, v in footer_counts.items() if v >= min_repeats}
    return repeated_headers, repeated_footers


def _strip_page_headers_footers(
    text: str, repeated_headers: set[str], repeated_footers: set[str]
) -> Tuple[str, List[str]]:
    """Remove only lines at the top/bottom edge matching repeated page furniture."""
    lines = text.splitlines()
    removed_lines: List[str] = []

    # Trim up to 2 matching lines from top
    top_trimmed = 0
    while lines and top_trimmed < 2:
        if not lines[0].strip():
            lines.pop(0)
            continue
        sig = _normalize_for_header_footer_match(lines[0])
        if sig in repeated_headers:
            removed_lines.append(lines.pop(0))
            top_trimmed += 1
        else:
            break

    # Trim up to 2 matching lines from bottom
    bot_trimmed = 0
    while lines and bot_trimmed < 2:
        if not lines[-1].strip():
            lines.pop()
            continue
        sig = _normalize_for_header_footer_match(lines[-1])
        if sig in repeated_footers:
            removed_lines.append(lines.pop())
            bot_trimmed += 1
        else:
            break

    return "\n".join(lines), removed_lines


def _clean_single_block(text: str, is_pdf: bool) -> Tuple[str, dict[str, bool]]:
    """Apply deterministic text normalization steps to a single text block."""
    flags = {
        "unicode_nfc": False,
        "line_ending_norm": False,
        "control_chars": False,
        "pdf_hyphen_join": False,
        "whitespace_norm": False,
        "empty_line_norm": False,
    }

    nfc = unicodedata.normalize("NFC", text)
    flags["unicode_nfc"] = nfc != text

    le = nfc.replace("\r\n", "\n").replace("\r", "\n")
    flags["line_ending_norm"] = le != nfc

    ctrl = CONTROL_CHAR_RE.sub("", le)
    flags["control_chars"] = ctrl != le

    if is_pdf:
        hyphen_fixed = HYPHEN_LINEBREAK_RE.sub("", ctrl)
        flags["pdf_hyphen_join"] = hyphen_fixed != ctrl
    else:
        hyphen_fixed = ctrl

    # Normalize horizontal whitespace line-by-line while keeping indentation minimal and clean
    ws_lines: List[str] = []
    ws_changed = False
    for line in hyphen_fixed.split("\n"):
        cleaned_line = HORIZONTAL_WS_RE.sub(" ", line).strip()
        if cleaned_line != line:
            ws_changed = True
        ws_lines.append(cleaned_line)
    ws_text = "\n".join(ws_lines)
    flags["whitespace_norm"] = ws_changed

    empty_fixed = MULTI_NEWLINE_RE.sub("\n\n", ws_text).strip()
    flags["empty_line_norm"] = empty_fixed != ws_text

    return empty_fixed, flags


def preprocess_text(
    raw_text: str,
    unit_texts: Optional[Sequence[str]] = None,
    file_type: str = "txt",
) -> PreprocessingResult:
    """
    Run deterministic NLP preprocessing on raw text (and optional per-unit texts).

    Used identically by both document ingestion and the Educational NLP Playground.
    """
    started = time.perf_counter()
    is_pdf = file_type == "pdf"

    # Normalize raw line endings first for header/footer comparison
    units = list(unit_texts) if unit_texts is not None else [raw_text]
    normalized_units = [u.replace("\r\n", "\n").replace("\r", "\n") for u in units]

    repeated_headers: set[str] = set()
    repeated_footers: set[str] = set()
    removed_hf_lines: List[str] = []

    if is_pdf and len(normalized_units) >= 2:
        repeated_headers, repeated_footers = _detect_repeated_headers_footers(
            normalized_units
        )

    agg_flags = {
        "unicode_nfc": False,
        "line_ending_norm": False,
        "control_chars": False,
        "pdf_hyphen_join": False,
        "whitespace_norm": False,
        "empty_line_norm": False,
    }

    cleaned_units: List[str] = []
    for u_text in normalized_units:
        working = u_text
        if repeated_headers or repeated_footers:
            working, removed = _strip_page_headers_footers(
                working, repeated_headers, repeated_footers
            )
            removed_hf_lines.extend(removed)
        cleaned_u, u_flags = _clean_single_block(working, is_pdf=is_pdf)
        for k, v in u_flags.items():
            if v:
                agg_flags[k] = True
        cleaned_units.append(cleaned_u)

    if unit_texts is not None:
        cleaned_full = "\n\n".join(u for u in cleaned_units if u)
    else:
        cleaned_full = cleaned_units[0] if cleaned_units else ""

    operations = [
        PreprocessingOperationRecord(
            name="Unicode Normalization (NFC)",
            applied=agg_flags["unicode_nfc"],
            description="Canonicalizes composed Unicode characters (NFC) so accents and symbols match consistently.",
        ),
        PreprocessingOperationRecord(
            name="Line-Ending Normalization",
            applied=agg_flags["line_ending_norm"],
            description="Converts Windows (CRLF) and legacy (CR) line endings to standard Unix LF (\\n).",
        ),
        PreprocessingOperationRecord(
            name="Control Character Removal",
            applied=agg_flags["control_chars"],
            description="Safely strips invisible control characters and zero-width spaces while keeping tabs and newlines.",
        ),
        PreprocessingOperationRecord(
            name="Repeated Header/Footer Removal",
            applied=len(removed_hf_lines) > 0,
            description="Conservatively strips identical running headers and Page X of Y footers repeated across PDF pages.",
            details=f"Removed {len(removed_hf_lines)} repeated header/footer line(s)"
            if removed_hf_lines
            else "No multi-page repeated headers/footers removed",
        ),
        PreprocessingOperationRecord(
            name="PDF Line-Break Artifact Repair",
            applied=agg_flags["pdf_hyphen_join"],
            description="Joins broken hyphenated words across PDF line wraps without altering policy IDs like POL-HR-001.",
        ),
        PreprocessingOperationRecord(
            name="Whitespace Normalization",
            applied=agg_flags["whitespace_norm"],
            description="Collapses repeated spaces/tabs inside lines and trims trailing spaces.",
        ),
        PreprocessingOperationRecord(
            name="Empty-Line Normalization",
            applied=agg_flags["empty_line_norm"],
            description="Collapses 3+ blank lines to at most one empty line while preserving paragraph boundaries.",
        ),
    ]

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

    return PreprocessingResult(
        raw_text=raw_text,
        cleaned_text=cleaned_full,
        raw_char_count=len(raw_text),
        cleaned_char_count=len(cleaned_full),
        raw_word_count=len(raw_text.split()),
        cleaned_word_count=len(cleaned_full.split()),
        preprocessing_version=PREPROCESSING_VERSION,
        operations=operations,
        unit_cleaned_texts=cleaned_units,
        removed_header_footer_lines=removed_hf_lines,
        preprocessing_time_ms=elapsed_ms,
    )

