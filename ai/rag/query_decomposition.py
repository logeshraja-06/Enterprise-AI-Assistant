"""Conservative query decomposition preserving numbers, dates, policy IDs & negation."""

import re
import time
from typing import Any, Dict, List, Optional

from ai.rag.query_processor import POLICY_ID_RE, analyze_standalone_query, extract_preserved_entities

MAX_SUBQUERIES = 3

# Structural connectors indicating genuinely compound multi-part / multi-policy employee questions
SPLIT_CONJUNCTION_RE = re.compile(
    r"(?:\s*;\s*|\s+versus\s+|\s+vs\.?\s+|,\s+and\s+(?:what|how|when|which|can|does)\s+|\s+and\s+(?:can\s+they|can\s+i|how\s+does|what\s+happens|work\s+from\s+home)\s+)",
    re.I,
)
SCENARIO_PREMISE_RE = re.compile(
    r"^(.{8,70}?)\s+and\s+(?:asks?|wants\s+to\s+know|is\s+asking)\s+(?:if|whether)\s+(.+)$",
    re.I,
)
BOTH_PATTERN_RE = re.compile(r"\bboth\s+(.+?)\s+and\s+(.+?)(?:\?|$)", re.I)

# Domain topic anchors cleanly paired when deterministic compound clauses split
TOPIC_HINTS = (
    ("pto", "Paid Time Off (PTO) probation and leave eligibility rules"),
    ("wfh", "Work From Home (WFH) eligibility and 90-day probation rules"),
    ("work from home", "Work From Home (WFH) eligibility and 90-day probation rules"),
    ("remote", "Work From Home and remote work eligibility rules"),
    ("probation", "90-day probation period milestones and unlocked benefits"),
    ("stipend", "Home office stipend eligibility and clawback policy"),
    ("carry", "Unused PTO carryover limit and expiration deadline"),
    ("merit", "Annual merit review and salary adjustment schedule"),
    ("health insurance", "Health insurance effective date and coverage terms"),
    ("retirement", "401k retirement match and vesting schedule"),
    ("401k", "401k retirement match and vesting schedule"),
    ("referral", "Employee referral bonus payout schedule"),
    ("lodging", "Hotel lodging reimbursement caps"),
    ("flight", "Business travel flight class approval rules"),
    ("meal", "Business travel daily meal per diem caps"),
    ("code of conduct", "New hire Code of Conduct signing deadline"),
    ("security awareness", "Information Security Awareness Training deadline"),
)


def _validate_subqueries_preserve_entities(original: str, subqueries: List[str]) -> bool:
    """Verify every important policy code/number/negation from original query survives across union of subqueries."""
    orig_entities = extract_preserved_entities(original)
    joined_sub = " ".join(subqueries).lower()
    for ent in orig_entities:
        if ent.lower() not in joined_sub:
            return False
    return True


def decompose_query(
    question: str,
    max_subqueries: int = MAX_SUBQUERIES,
    allow_decomposition: bool = True,
) -> Dict[str, Any]:
    """
    Analyze complexity and generate up to `max_subqueries` focused retrieval subqueries
    ONLY when a question clearly asks multiple independent policy clauses or topics.
    Simple, exact policy-ID, or clarification-prone questions stay intact cleanly.
    """
    t0 = time.perf_counter()
    analysis = analyze_standalone_query(question)
    norm_q = analysis.normalized_query

    if not allow_decomposition or analysis.is_ambiguous_reference or analysis.injection_risk_detected:
        return {
            "original_query": question,
            "normalized_query": norm_q,
            "was_decomposed": False,
            "reason": "skipped_simple_or_guarded",
            "subqueries": [norm_q],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Preserve scenario premise without turning the premise itself into a standalone subquery
    context_prefix = ""
    working_q = norm_q
    scen_m = SCENARIO_PREMISE_RE.match(norm_q)
    if scen_m:
        context_prefix = scen_m.group(1).strip() + " probation eligibility: "
        working_q = scen_m.group(2).strip()
    else:
        hire_ctx = re.match(r"^(A\s+new\s+hire\b[^,.?!]{0,50})", norm_q, re.I)
        if hire_ctx:
            context_prefix = hire_ctx.group(1).strip() + " probation: "

    candidates: List[str] = []

    # Pattern 1: "both X and Y"
    both_m = BOTH_PATTERN_RE.search(working_q)
    if both_m:
        candidates = [f"{context_prefix}{both_m.group(1).strip()}?", f"{context_prefix}{both_m.group(2).strip()}?"]

    # Pattern 2: Explicit compound clause conjunctions ("take 4 PTO days and work from home 2 days")
    if not candidates and (
        SPLIT_CONJUNCTION_RE.search(working_q)
        or re.search(r"\b(?:work\s+from\s+home|wfh)\b", working_q, re.I)
        and re.search(r"\bpto\b|\bpaid\s+time\s+off\b", working_q, re.I)
    ):
        if SPLIT_CONJUNCTION_RE.search(working_q):
            raw_parts = SPLIT_CONJUNCTION_RE.split(working_q)
            # Re-attach "work from home" phrase when consumed by delimiter
            parts = []
            for p in raw_parts:
                ps = p.strip(" ,?;.")
                if len(ps) >= 6:
                    if re.search(r"^\d+\s+days\s+a\s+week", ps, re.I):
                        ps = f"work from home WFH probation eligibility {ps}"
                    parts.append(ps)
        else:
            parts = [working_q]
        if len(parts) >= 2:
            for p in parts[:max_subqueries]:
                clean_p = re.sub(r"\.\s*What\s+do\s+Nexora\s+policies\s+say.*$", "", p, flags=re.I).strip()
                if context_prefix and not clean_p.lower().startswith(("a new hire", "new hire", "during")):
                    candidates.append(f"{context_prefix}{clean_p}?")
                else:
                    candidates.append(f"{clean_p}?")

    # Pattern 3: Multiple distinct domain anchors in one question without clean syntactic split
    if not candidates:
        q_low = norm_q.lower()
        matched_topics: List[str] = []
        for cue, desc in TOPIC_HINTS:
            if cue in q_low and desc not in matched_topics:
                matched_topics.append(desc)
        if len(matched_topics) >= 2:
            candidates = [f"{context_prefix}{desc}" for desc in matched_topics[:max_subqueries]]

    # Deduplicate and validate entity preservation strictly
    unique_subs: List[str] = []
    seen = set()
    for sub in candidates[:max_subqueries]:
        clean = " ".join(sub.split()).strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            unique_subs.append(clean)

    if len(unique_subs) < 2 or not _validate_subqueries_preserve_entities(norm_q, unique_subs):
        # Fallback cleanly if decomposition broke constraints or wasn't warranted
        return {
            "original_query": question,
            "normalized_query": norm_q,
            "was_decomposed": False,
            "reason": "single_focus_sufficient",
            "subqueries": [norm_q],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "original_query": question,
        "normalized_query": norm_q,
        "was_decomposed": True,
        "reason": f"decomposed_into_{len(unique_subs)}_focused_clauses",
        "subqueries": unique_subs,
        "preserved_entities": analysis.preserved_entities,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

