"""Transparent evidence filtering, deduplication, conflict & ambiguity inspection."""

import difflib
import re
from typing import Dict, List, Optional, Tuple

from ai.rag.config import HIGH_SIMILARITY_HINT, MIN_USABLE_SIMILARITY
from ai.rag.models import EvidenceItem, EvidenceSelectionReport, QueryAnalysis
from ai.rag.query_processor import CURRENCY_OR_NUMBER_RE, POLICY_ID_RE, extract_focus_keywords

# Common query words where absence in a single chunk doesn't indicate out-of-scope topic,
# whereas rare domain-nouns (pet, dog, cryptocurrency, esop, sabbatical, gym, byod) DO indicate gap.
BROAD_QUESTION_WORDS = frozenset(
    {
        "standard", "regular", "normal", "general", "current", "upcoming", "soon",
        "count", "counts", "mean", "means", "say", "says", "explain", "describe",
        "rules", "rule", "limits", "limit", "allowed", "permitted", "eligible",
        "eligibility", "applies", "apply", "applicable", "maximum", "minimum",
        "long", "amount", "advance", "need", "happen", "happens", "start", "starts",
        "join", "new", "hire", "work", "time", "hours", "hour", "year", "month", "week",
        "tools", "tool", "tiers", "tier", "attempt", "attempts", "deadline", "deadlines",
        "schedule", "frequency", "equipment", "early", "involving", "active", "leave",
        "sign", "complete", "disclose", "conflict", "interest", "report", "reported",
    }
)

# Ambiguous conditional policy indicators (when query lacks the disambiguating qualifier)
CONDITIONAL_PATTERNS: Tuple[Tuple[re.Pattern[str], Tuple[str, ...], str], ...] = (
    (
        re.compile(r"\bnotice\b.*\bleave\b|\bleave\b.*\bnotice\b", re.I),
        ("pto", "sick", "parental", "bereavement", "casual", "1-2", "3+"),
        "Which type of leave (e.g., 1-2 day PTO, 3+ day PTO, parental leave, or unplanned sick leave) are you asking about?",
    ),
    (
        re.compile(r"\bmeal\b.*\ballowance\b|\bper\s+diem\b|\bdaily\s+meal\b", re.I),
        ("domestic", "international"),
        "Are you traveling domestically or internationally, as Nexora sets different daily meal caps for each?",
    ),
    (
        re.compile(r"\bapprov(?:e|al)\b.*\bexpense\b|\bexpense\b.*\bapprov", re.I),
        ("500", "2,500", "2500", "cfo", "vp", "60"),
        "What is the approximate total amount (and is the claim older than 60 days), since approval tiers depend on amount?",
    ),
    (
        re.compile(r"^(?:can i|am i allowed to|may i)\s+work from home(?:\s+at\s+nexora)?\??$", re.I),
        ("probation", "90-day", "international", "out-of-state", "hybrid", "exception", "tue", "wed"),
        "Have you completed your 90-day probation period, and are you asking about weekly hybrid WFH or out-of-state/international remote work?",
    ),
    (
        re.compile(r"\bhealth insurance\b.*\b(?:active|start|begin|join)", re.I),
        ("1st", "first of the month", "following month"),
        "Does your hire date fall on the 1st day of the month or later in the month?",
    ),
    (
        re.compile(r"^(?:can i|may i)\s+book\s+premium economy|\bflight\b.*\bcan i\b", re.I),
        ("6 hours", "6-hour", "under 6", "longer", "international"),
        "Is the scheduled flight duration under 6 hours or 6 hours or longer, and do you have VP pre-approval?",
    ),
)

NEGATION_SPLIT_RE = re.compile(r"\b(?:prohibited|not\s+permitted|not\s+allowed|forbidden|never|no\s+longer)\b", re.I)
PERMITTED_SPLIT_RE = re.compile(r"\b(?:permitted|allowed|eligible|reimbursed|up\s+to)\b", re.I)


def _normalize_stem_hint(token: str) -> str:
    """Lightweight plural/suffix fold for lexical overlap checks only (never alters text)."""
    for suffix in ("ings", "ing", "ities", "ies", "ment", "tion", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _compute_lexical_overlap(query_keywords: List[str], chunk_text: str, heading: Optional[str]) -> Tuple[float, List[str]]:
    if not query_keywords:
        return 0.0, []
    haystack = f"{heading or ''} {chunk_text}".lower()
    hay_tokens = set(re.findall(r"[a-z0-9][a-z0-9_-]*", haystack))
    hay_stems = {_normalize_stem_hint(t) for t in hay_tokens}
    matched: List[str] = []
    for kw in query_keywords:
        kw_stem = _normalize_stem_hint(kw)
        if kw in haystack or kw in hay_tokens or kw_stem in hay_stems:
            matched.append(kw)
    score = len(matched) / max(1, len(query_keywords))
    return round(score, 4), matched


def _text_similarity_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a[:600].lower(), b[:600].lower()).ratio()


GENERIC_CONFLICT_NOISE = frozenset(
    {
        "usd", "business", "calendar", "nexora", "technologies", "policy",
        "policies", "section", "page", "written", "approval", "prior",
        "days", "day", "per", "up", "year", "annual", "75", "30", "90",
    }
)


def _detect_conflicts(selected: List[EvidenceItem]) -> Tuple[bool, List[str]]:
    """
    Detect explicit cross-document conflicting rules without falsely colliding unrelated sections
    on shared boilerplate words like 'usd', 'business', or 'calendar' (fixes Phase 7 EVAL-013 false positive).
    """
    if len(selected) < 2:
        return False, []
    details: List[str] = []
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            a, b = selected[i], selected[j]
            if a.document_id == b.document_id:
                continue
            a_topics = set(extract_focus_keywords(f"{a.section_heading or ''} {a.chunk_text[:180]}")) - GENERIC_CONFLICT_NOISE
            b_topics = set(extract_focus_keywords(f"{b.section_heading or ''} {b.chunk_text[:180]}")) - GENERIC_CONFLICT_NOISE
            shared = a_topics & b_topics
            if len(shared) >= 4:
                a_clean = NEGATION_SPLIT_RE.sub(" ", a.chunk_text)
                b_clean = NEGATION_SPLIT_RE.sub(" ", b.chunk_text)
                a_neg = bool(NEGATION_SPLIT_RE.search(a.chunk_text))
                b_neg = bool(NEGATION_SPLIT_RE.search(b.chunk_text))
                a_perm = bool(PERMITTED_SPLIT_RE.search(re.sub(r"\b(?:not|never|no)\s+\w+\b", " ", a_clean, flags=re.I)))
                b_perm = bool(PERMITTED_SPLIT_RE.search(re.sub(r"\b(?:not|never|no)\s+\w+\b", " ", b_clean, flags=re.I)))
                if (a_neg and b_perm and not b_neg) or (b_neg and a_perm and not a_neg):
                    details.append(
                        f"Cross-document policy divergence between {a.evidence_id} ({a.policy_id}) "
                        f"and {b.evidence_id} ({b.policy_id}) on shared topic: {', '.join(sorted(list(shared))[:4])}."
                    )
    return bool(details), details


def select_and_assess_evidence(
    query_analysis: QueryAnalysis,
    raw_items: List[EvidenceItem],
    min_usable_similarity: float = MIN_USABLE_SIMILARITY,
) -> EvidenceSelectionReport:
    """
    Validate, deduplicate, and score retrieved candidates for answerability, ambiguity, or gaps.
    Explicitly avoids relying purely on a single fixed cosine similarity threshold.
    """
    if not raw_items:
        return EvidenceSelectionReport(
            retrieved_count=0,
            selected_evidence=[],
            rejected_evidence=[],
            answerability_assessment="insufficient",
            decision_reason="Zero active chunks were returned from vector retrieval.",
            notes=["No active policy chunks matched the query or applied filters."],
        )

    selected: List[EvidenceItem] = []
    rejected: List[EvidenceItem] = []
    seen_hashes = set()

    # Combine normalized query keywords and any explicitly requested policy IDs
    keywords = list(query_analysis.focus_keywords)
    for pid in POLICY_ID_RE.findall(query_analysis.normalized_query):
        low = pid.lower()
        if low not in keywords:
            keywords.append(low)

    for item in raw_items:
        overlap_score, matched = _compute_lexical_overlap(
            keywords, item.chunk_text, f"{item.policy_id or ''} {item.section_heading or ''}"
        )
        item.lexical_overlap_score = overlap_score
        item.matched_keywords = matched

        if not item.validated_against_sqlite:
            item.selected = False
            item.rejection_reason = "stale_or_unverified_sqlite"
            rejected.append(item)
            continue

        if item.cosine_similarity < min_usable_similarity and overlap_score < 0.25:
            item.selected = False
            item.rejection_reason = f"weak_match_below_floor ({item.cosine_similarity:.3f} < {min_usable_similarity})"
            rejected.append(item)
            continue

        if item.chunk_content_hash in seen_hashes:
            item.selected = False
            item.rejection_reason = "exact_duplicate_content"
            rejected.append(item)
            continue

        # Check high textual overlap against already-selected chunks
        near_dup = False
        for existing in selected:
            if existing.document_id == item.document_id and _text_similarity_ratio(existing.chunk_text, item.chunk_text) > 0.88:
                near_dup = True
                break
        if near_dup:
            item.selected = False
            item.rejection_reason = "near_duplicate_chunk"
            rejected.append(item)
            continue

        seen_hashes.add(item.chunk_content_hash)
        item.selected = True
        selected.append(item)

    # Re-number selected evidence cleanly E1..En for prompt referencing
    for idx, item in enumerate(selected, start=1):
        item.evidence_id = f"E{idx}"

    max_sim = max((e.cosine_similarity for e in selected), default=0.0)
    max_lex = max((e.lexical_overlap_score for e in selected), default=0.0)

    if not selected:
        return EvidenceSelectionReport(
            retrieved_count=len(raw_items),
            selected_evidence=[],
            rejected_evidence=rejected,
            answerability_assessment="insufficient",
            decision_reason="All retrieved candidates were stale, duplicates, or weak semantic matches.",
            max_similarity=max_sim,
            max_lexical_overlap=max_lex,
            notes=["Cosine similarity did not meet even conservative minimum floor alongside lexical overlap."],
        )

    # Determine which salient focus terms are completely absent across ALL selected evidence
    combined_selected_text = " ".join(
        f"{e.policy_id or ''} {e.section_heading or ''} {e.chunk_text}".lower() for e in selected
    )
    missing_focus: List[str] = []
    for kw in keywords:
        if kw in BROAD_QUESTION_WORDS or len(kw) <= 2:
            continue
        stem = _normalize_stem_hint(kw)
        if kw not in combined_selected_text and stem not in combined_selected_text:
            missing_focus.append(kw)

    # If caller explicitly asked about a concrete domain concept missing everywhere (e.g., pet, esop, gym, crypto, sabbatical, byod)
    # mark candidate assessment carefully while still providing the retrieved evidence to Qwen for transparent explanation.
    conflict_detected, conflict_details = _detect_conflicts(selected)

    # Detect underspecified conditional queries when disambiguating qualifier is absent
    clarification_needed = query_analysis.is_ambiguous_reference
    clarification_question = query_analysis.clarification_prompt
    conditional_detected = False

    if not clarification_needed and not query_analysis.is_follow_up:
        q_low = query_analysis.normalized_query.lower()
        for pat, qualifiers, follow_q in CONDITIONAL_PATTERNS:
            if pat.search(q_low):
                if not any(q in q_low for q in qualifiers):
                    clarification_needed = True
                    conditional_detected = True
                    clarification_question = follow_q
                    break

    notes: List[str] = [
        "Cosine similarity is treated as one retrieval signal only, not factual confidence or truth probability.",
    ]
    if missing_focus:
        notes.append(
            f"Specific query terms missing verbatim across selected evidence: {', '.join(missing_focus)}."
        )

    # Conservative decision routing: only pre-flag insufficient when zero specific keywords match at all
    specific_keywords = [k for k in keywords if k not in BROAD_QUESTION_WORDS and len(k) > 2]
    all_specific_missing = bool(specific_keywords) and len(missing_focus) == len(specific_keywords)

    if clarification_needed:
        assessment = "ambiguous"
        reason = "Question is underspecified and maps to multiple conditional Nexora policy branches."
    elif all_specific_missing or (max_sim < HIGH_SIMILARITY_HINT and max_lex < 0.25):
        assessment = "insufficient"
        reason = (
            f"Key concepts requested ({', '.join(missing_focus or keywords)}) lack sufficient grounding "
            f"in retrieved Nexora evidence (max_similarity={max_sim:.3f}, max_lexical_overlap={max_lex:.2f})."
        )
    elif conflict_detected:
        assessment = "conflicting"
        reason = "; ".join(conflict_details)
    else:
        assessment = "answerable_candidates"
        reason = f"Selected {len(selected)} grounded evidence chunk(s) with lexical & semantic relevance."

    return EvidenceSelectionReport(
        retrieved_count=len(raw_items),
        selected_evidence=selected,
        rejected_evidence=rejected,
        answerability_assessment=assessment,
        decision_reason=reason,
        conflict_detected=conflict_detected,
        conflict_details=conflict_details,
        clarification_needed=clarification_needed,
        clarification_question=clarification_question,
        conditional_branches_detected=conditional_detected,
        missing_focus_terms=missing_focus,
        max_similarity=max_sim,
        max_lexical_overlap=max_lex,
        notes=notes,
    )

