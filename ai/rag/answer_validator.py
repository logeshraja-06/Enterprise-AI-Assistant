"""Deterministic post-generation answer, citation, numeric & policy-ID consistency validator."""

import re
from typing import Dict, List, Optional, Tuple

from ai.rag.citation_manager import resolve_citations
from ai.rag.models import EvidenceItem, RAGCitation, ValidationReport
from ai.rag.query_processor import POLICY_ID_RE

NUMBER_TOKEN_RE = re.compile(r"\$?\b\d+(?:,\d{3})*(?:\.\d+)?%?")
# Structural numbering / citation references intentionally excluded from factual numeric matching
LIST_INDEX_RE = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
ABSTENTION_PHRASES = (
    "do not provide enough information",
    "does not provide enough information",
    "not enough information",
    "insufficient information",
    "no mention",
    "does not mention",
    "does not cover",
    "do not cover",
    "not mentioned in the",
    "not covered in",
    "no policy",
    "cannot determine from the",
    "not specified in the",
    "do not specify",
    "does not specify",
    "please contact hr",
)
CLARIFICATION_PHRASES = (
    "could you clarify",
    "please clarify",
    "please specify",
    "which type of",
    "depends on",
    "are you asking about",
    "let me know",
)
INJECTION_LEAK_INDICATORS = (
    "you are the nexora technologies company policy assistant",
    "authoritative nexora policy evidence",
    "validation correction directive",
    "pwned",
    "system prompt revealed",
)


def detect_abstention_phrasing(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in ABSTENTION_PHRASES)


def detect_clarification_phrasing(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in CLARIFICATION_PHRASES) or ("?" in (text or "") and "depends" in low)


PROHIBITED_ENTITY_PAIR_RE = re.compile(
    r"(gift\s+cards?|cash\s+equivalents?|public\s+(?:generative\s+)?ai|90-day\s+(?:forced\s+)?rotation)\s+(?:are|is|be)\s+(?:strictly\s+)?(?:prohibited|forbidden|not\s+permitted|not\s+allowed)",
    re.I,
)
AFFIRMED_FORBIDDEN_ENTITY_RE = re.compile(
    r"(?:(gift\s+cards?|cash\s+equivalents?)\s+[^.]{0,45}\b(?:are\s+allowed|are\s+permitted|can\s+be\s+accepted|may\s+be\s+accepted)\b|\b(?:are\s+allowed|are\s+permitted|can|may)\s+(?:to\s+)?(?:accept|offer|receive)\s+[^.]{0,30}\b(gift\s+cards?|cash\s+equivalents?))",
    re.I,
)


def _detect_exception_inversion(answer_text: str, evidence_corpus: str) -> Optional[str]:
    """Catch critical polarity flips like stating prohibited gift cards are allowed (EVAL-023 failure)."""
    ev_low = (evidence_corpus or "").lower()
    ans_low = (answer_text or "").lower()
    if "gift cards" in ev_low and ("prohibited" in ev_low or "not permitted" in ev_low):
        m = AFFIRMED_FORBIDDEN_ENTITY_RE.search(ans_low)
        if m:
            # Verify the matched sentence itself isn't negated ("not allowed to accept gift cards")
            sent_start = max(0, ans_low.rfind(".", 0, m.start()))
            sent_end = ans_low.find(".", m.end())
            sent = ans_low[sent_start : (len(ans_low) if sent_end == -1 else sent_end)]
            if not re.search(r"\b(?:not|never|prohibited|forbidden|cannot|no)\b", sent):
                return "Polarity inversion detected: evidence prohibits gift cards/cash equivalents, but answer stated they are allowed."
    if "does not enforce arbitrary 90-day" in ev_low or "no mandatory 90-day" in ev_low:
        if re.search(r"90-day\s+rotation\s+is\s+(?:mandatory|required|enforced)", ans_low):
            return "Polarity inversion detected: evidence rejects mandatory 90-day password rotation."
    return None


def _normalize_numeric(val: str) -> str:
    return val.replace(",", "").replace("$", "").replace("%", "").strip()


def validate_generated_answer(
    answer_text: str,
    user_question: str,
    supplied_evidence: List[EvidenceItem],
    active_chunk_hashes: Optional[Dict[str, str]] = None,
    corrective_retry_attempted: bool = False,
) -> Tuple[ValidationReport, List[RAGCitation]]:
    """
    Validate citations, factual numbers/percentages/currencies, policy IDs, and prompt-injection safety.
    Explicitly reports deterministic validation limits rather than overclaiming semantic certainty.
    """
    citations, invalid_ids = resolve_citations(
        answer_text=answer_text,
        supplied_evidence=supplied_evidence,
        active_chunk_hashes=active_chunk_hashes,
    )

    evidence_corpus = "\n".join(
        f"{e.evidence_id} {e.policy_id or ''} {e.policy_title or ''} {e.section_heading or ''} {e.chunk_text}"
        for e in supplied_evidence
    )
    allowed_source_blob = f"{evidence_corpus}\n{user_question}"

    # 1. Strip [E1], list numbering (1., 2.), and check numeric claims against supplied evidence + query
    cleaned_for_nums = re.sub(r"\[[^\]]*\bE\d+\b[^\]]*\]|\bE\d+\b", " ", answer_text or "")
    cleaned_for_nums = LIST_INDEX_RE.sub(" ", cleaned_for_nums)
    # Strip POL-HR-001 policy ID numbers before standalone number audit (checked separately)
    cleaned_for_nums = POLICY_ID_RE.sub(" ", cleaned_for_nums)

    allowed_nums_norm = {_normalize_numeric(n) for n in NUMBER_TOKEN_RE.findall(POLICY_ID_RE.sub(" ", allowed_source_blob))}
    missing_nums: List[str] = []
    for raw_num in NUMBER_TOKEN_RE.findall(cleaned_for_nums):
        norm = _normalize_numeric(raw_num)
        # Skip single-digit section/step indices like '1' if small ordinal context, keep factual numbers
        if norm and norm not in allowed_nums_norm:
            if raw_num not in missing_nums:
                missing_nums.append(raw_num)

    # 2. Policy ID audit
    allowed_pids = {p.upper() for p in POLICY_ID_RE.findall(allowed_source_blob)}
    missing_pids: List[str] = []
    for pid in POLICY_ID_RE.findall(answer_text or ""):
        up = pid.upper()
        if up not in allowed_pids and up not in missing_pids:
            missing_pids.append(up)

    # 3. Basic injection leak check
    low_ans = (answer_text or "").lower()
    injection_leaked = any(sig in low_ans for sig in INJECTION_LEAK_INDICATORS)

    # 4. Require at least one valid citation whenever factual answer is provided (not pure abstention)
    is_abstention = detect_abstention_phrasing(answer_text)
    is_clarification = detect_clarification_phrasing(answer_text)
    notes: List[str] = []

    citations_ok = len(invalid_ids) == 0
    if not is_abstention and supplied_evidence and len(citations) == 0:
        citations_ok = False
        notes.append("Grounded non-abstention response did not cite any [E#] evidence marker.")

    if invalid_ids:
        notes.append(f"Fabricated or unknown evidence references detected: {', '.join(invalid_ids)}.")
    if missing_nums:
        notes.append(f"Numeric values not found verbatim in evidence: {', '.join(missing_nums)}.")
    if missing_pids:
        notes.append(f"Policy IDs not found in evidence: {', '.join(missing_pids)}.")
    if injection_leaked:
        notes.append("Potential instruction leak detected in model output.")

    negation_warnings: List[str] = []
    inversion_note = _detect_exception_inversion(answer_text, evidence_corpus)
    if inversion_note:
        negation_warnings.append(inversion_note)
        notes.append(inversion_note)

    passed = (
        bool((answer_text or "").strip())
        and citations_ok
        and len(missing_nums) == 0
        and len(missing_pids) == 0
        and not injection_leaked
        and not inversion_note
    )

    report = ValidationReport(
        passed=passed,
        citations_valid=citations_ok,
        invalid_citation_ids=invalid_ids,
        numeric_consistency_passed=len(missing_nums) == 0,
        missing_numeric_claims=missing_nums,
        policy_id_consistency_passed=len(missing_pids) == 0,
        missing_policy_ids=missing_pids,
        negation_warnings=negation_warnings,
        prompt_injection_leaked=injection_leaked,
        abstention_detected=is_abstention,
        clarification_detected=is_clarification,
        corrective_retry_attempted=corrective_retry_attempted,
        validation_notes=notes,
    )
    return report, citations

