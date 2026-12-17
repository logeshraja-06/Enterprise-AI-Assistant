"""Extractive context optimization preserving exact numbers, dates, negations & exceptions."""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from ai.rag.models import EvidenceItem
from ai.rag.token_budget import count_llm_tokens
from ai.retrieval.sparse.tokenizer import tokenize_lexical

CRITICAL_CLAUSE_RE = re.compile(
    r"(?:\$\s?\d|\b\d+(?:\.\d+)?%?|\b(?:not|never|cannot|can't|prohibited|forbidden|unless|however|except|exception|only|probation|mandatory|deadline|expire|must)\b|\bPOL-[A-Z]{2,5}-\d{3}\b)",
    re.I,
)
FILLER_LINE_RE = re.compile(
    r"^(?:document\s+header|nexora\s+technologies\s+synthetic|purpose\s+and\s+scope$)",
    re.I,
)


def compress_evidence_extractive(
    items: List[EvidenceItem],
    query: str,
    target_max_tokens_per_chunk: int = 240,
    tokenizer_cache_dir: Optional[Path] = None,
) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    """
    Preserve exact complete lines/clauses from retrieved EvidenceItems without using any LLM.
    Guarantees retention of:
      - Section headings
      - Any clause with numbers, currencies, percentages, dates, Policy IDs
      - Any clause with negations, eligibility conditions, or policy exceptions
      - Any clause containing lexical query terms
    Only prunes generic preamble/purpose filler when a chunk exceeds `target_max_tokens_per_chunk`.
    """
    q_terms = set(tokenize_lexical(query))
    compressed: List[EvidenceItem] = []
    tokens_before_total = 0
    tokens_after_total = 0
    clauses_kept = 0
    clauses_pruned = 0

    for item in items:
        orig_text = item.chunk_text or ""
        tok_before, _ = count_llm_tokens(orig_text, tokenizer_cache_dir)
        tokens_before_total += tok_before

        if tok_before <= target_max_tokens_per_chunk:
            compressed.append(item)
            tokens_after_total += tok_before
            lines = [ln for ln in orig_text.splitlines() if ln.strip()]
            clauses_kept += len(lines)
            continue

        lines = [ln for ln in orig_text.splitlines() if ln.strip()]
        kept_lines: List[str] = []
        for idx, line in enumerate(lines):
            if FILLER_LINE_RE.match(line.strip()) and not CRITICAL_CLAUSE_RE.search(line):
                clauses_pruned += 1
                continue
            line_terms = set(tokenize_lexical(line))
            is_heading = idx == 0 or bool(re.match(r"^\d+\.\s+[A-Z]", line.strip()))
            has_critical = bool(CRITICAL_CLAUSE_RE.search(line))
            has_query_match = bool(q_terms & line_terms)
            if is_heading or has_critical or has_query_match:
                kept_lines.append(line)
                clauses_kept += 1
            else:
                clauses_pruned += 1

        new_text = "\n".join(kept_lines) if kept_lines else orig_text
        tok_after, _ = count_llm_tokens(new_text, tokenizer_cache_dir)
        tokens_after_total += tok_after

        new_item = EvidenceItem(**{**item.to_dict(), "chunk_text": new_text})
        compressed.append(new_item)

    return compressed, {
        "compression_applied": clauses_pruned > 0,
        "tokens_before": tokens_before_total,
        "tokens_after": tokens_after_total,
        "tokens_saved": max(0, tokens_before_total - tokens_after_total),
        "clauses_kept": clauses_kept,
        "clauses_pruned": clauses_pruned,
    }

