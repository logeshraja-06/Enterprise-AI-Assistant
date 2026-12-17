"""Conversation-aware query reformulation (strictly non-authoritative assistant memory)."""

import re
from typing import Dict, List, Optional

from ai.rag.models import QueryAnalysis
from ai.rag.query_processor import (
    ANALYSIS_STOPWORDS,
    POLICY_ID_RE,
    analyze_standalone_query,
    extract_focus_keywords,
    extract_preserved_entities,
)

CONVERSATIONAL_FOLLOW_UP_CUES = (
    re.compile(r"\b(?:it|its|they|them|their|those|these|that|this|such|the\s+same)\b", re.I),
    re.compile(r"\b(?:carry\s+forward|roll\s*over|unused|instead|what\s+about|how\s+about|and\s+for|else)\b", re.I),
    re.compile(r"^(?:and|or|also|what\s+if|how\s+many|how\s+much|who|when|which)\b", re.I),
)


def _extract_prior_topic_anchor(history_messages: List[Dict[str, str]]) -> Optional[str]:
    """
    Build a concise topic anchor ONLY from prior user questions and cited policy IDs,
    never treating prior assistant wording as authoritative company rules.
    """
    prior_users = [
        m.get("content", "").strip()
        for m in history_messages
        if m.get("role") == "user" and m.get("content", "").strip()
    ]
    if not prior_users:
        return None
    latest_prior_user = prior_users[-1]

    # Collect explicit policy IDs from recent user or assistant messages (IDs only, never prose claims)
    policy_ids: List[str] = []
    for msg in reversed(history_messages[-4:]):
        for pid in POLICY_ID_RE.findall(msg.get("content", "")):
            up = pid.upper()
            if up not in policy_ids:
                policy_ids.append(up)

    anchor_terms = extract_focus_keywords(latest_prior_user)[:6]
    if not anchor_terms and not policy_ids:
        return None

    parts: List[str] = []
    if policy_ids:
        parts.extend(policy_ids[:2])
    if anchor_terms:
        parts.extend(anchor_terms)
    return " ".join(parts)


def process_conversational_query(
    raw_query: str,
    history_messages: Optional[List[Dict[str, str]]] = None,
    max_chars: int = 1500,
    allow_rewrite: bool = True,
) -> QueryAnalysis:
    """
    Conservatively expand follow-up queries with prior conversation topic keywords
    while leaving standalone questions completely untouched and preserving all entities.
    """
    analysis = analyze_standalone_query(raw_query, max_chars=max_chars)
    history = history_messages or []
    prior_user_msgs = [m for m in history if m.get("role") == "user" and m.get("content", "").strip()]

    if not prior_user_msgs:
        return analysis

    # Check if the question explicitly references a concrete policy or appears standalone
    has_explicit_policy = bool(POLICY_ID_RE.search(analysis.normalized_query))
    looks_like_followup = any(p.search(analysis.normalized_query) for p in CONVERSATIONAL_FOLLOW_UP_CUES)
    is_short_question = len(analysis.normalized_query.split()) <= 18

    if not allow_rewrite or has_explicit_policy or not (looks_like_followup and (is_short_question or analysis.is_ambiguous_reference)):
        return analysis

    anchor = _extract_prior_topic_anchor(history)
    if not anchor:
        return analysis

    # Avoid adding anchor tokens already present in the current question
    existing_lower = set(analysis.normalized_query.lower().split())
    added_terms = [t for t in anchor.split() if t.lower() not in existing_lower and t.lower() not in ANALYSIS_STOPWORDS]
    if not added_terms:
        return analysis

    candidate_rewrite = f"{analysis.normalized_query} (context: {' '.join(added_terms[:6])})"
    if len(candidate_rewrite) > max_chars:
        candidate_rewrite = candidate_rewrite[:max_chars].rsplit(" ", 1)[0]

    # Verify all original entities survived rewrite unchanged
    rewritten_entities = extract_preserved_entities(candidate_rewrite)
    missing_orig = [e for e in analysis.preserved_entities if e.lower() not in {x.lower() for x in rewritten_entities}]
    if missing_orig:
        return analysis

    analysis.retrieval_query = candidate_rewrite
    analysis.was_rewritten = True
    analysis.is_follow_up = True
    analysis.is_ambiguous_reference = False
    analysis.clarification_prompt = None
    analysis.rewrite_reason = "Expanded follow-up question with non-redundant prior user topic keywords."
    analysis.focus_keywords = extract_focus_keywords(candidate_rewrite)
    return analysis

