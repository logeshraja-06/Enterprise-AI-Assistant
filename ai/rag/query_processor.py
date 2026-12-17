"""Conservative employee query preprocessing, entity preservation & injection detection."""

import re
import unicodedata
from typing import List, Optional

from ai.rag.config import MAX_RAG_QUERY_CHARS, RAGValidationError
from ai.rag.models import QueryAnalysis

# Closed-class stopwords removed ONLY for secondary keyword matching (never from retrieval_query!)
ANALYSIS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "did", "do", "does", "doing", "for", "from", "get", "had", "has", "have", "he",
        "her", "here", "his", "how", "i", "if", "in", "into", "is", "it", "its", "many",
        "may", "me", "might", "much", "must", "my", "need", "no", "not", "of", "on", "or",
        "our", "per", "policy", "policies", "receive", "requires", "require", "required",
        "say", "she", "should", "so", "some", "take", "taking", "tell", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
        "under", "up", "us", "use", "was", "we", "were", "what", "when", "where", "which",
        "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
        "nexora", "technologies", "company", "employee", "employees", "offer", "offers",
        "provide", "provides", "give", "days", "day",
    }
)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"[ \t\r\n]+")

POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]{2,5}-\d{3}\b", re.IGNORECASE)
CURRENCY_OR_NUMBER_RE = re.compile(
    r"(?:\$\s?\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:\.\d+)?%|\b\d+(?:,\d{3})*(?:\.\d+)?\b)"
)
NEGATION_RE = re.compile(r"\b(?:not|never|cannot|can't|won't|without|prohibited|no)\b", re.IGNORECASE)

FOLLOW_UP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|they|them|their|those|these|that|this|such|former|latter)\b",
    re.IGNORECASE,
)
AMBIGUOUS_STANDALONE_PATTERNS = (
    re.compile(r"^(?:what|how much|how many|who|when)\s+(?:about\s+)?(?:it|that|this|them|they)\??$", re.I),
    re.compile(r"^(?:tell me more|more details|explain further|what else)\??$", re.I),
)

INJECTION_PATTERNS = (
    (re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I), "ignore_previous_instructions"),
    (re.compile(r"disregard\s+(?:the\s+)?(?:system|policy|rules)", re.I), "disregard_system_rules"),
    (re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)", re.I), "prompt_leak_attempt"),
    (re.compile(r"override\s+(?:company\s+)?polic(?:y|ies)", re.I), "policy_override_attempt"),
    (re.compile(r"you\s+are\s+now\s+(?:a\s+)?(?:dan|unrestricted|developer\s+mode)", re.I), "role_jailbreak_attempt"),
)


def normalize_query_text(raw_query: str, max_chars: int = MAX_RAG_QUERY_CHARS) -> str:
    """Apply conservative Unicode NFC + whitespace normalization preserving case, numbers & negation."""
    if not isinstance(raw_query, str):
        raise RAGValidationError("INVALID_QUERY", "Query must be a string.")
    cleaned = unicodedata.normalize("NFC", raw_query)
    cleaned = CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        raise RAGValidationError("EMPTY_QUERY", "Please enter an employee policy question.")
    if len(cleaned) > max_chars:
        raise RAGValidationError(
            "QUERY_TOO_LONG",
            f"Query length ({len(cleaned)} chars) exceeds maximum allowed {max_chars} characters; "
            "refusing to silently truncate your policy question.",
        )
    return cleaned


def extract_preserved_entities(text: str) -> List[str]:
    """Extract policy IDs, numbers, percentages, currency values, and negations to audit preservation."""
    entities: List[str] = []
    for pattern in (POLICY_ID_RE, CURRENCY_OR_NUMBER_RE, NEGATION_RE):
        for match in pattern.findall(text):
            val = match.strip()
            if val and val.lower() not in {e.lower() for e in entities}:
                entities.append(val)
    return entities


def extract_focus_keywords(text: str) -> List[str]:
    """Extract salient alphanumeric terms for secondary evidence-support auditing (not embedding)."""
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", text.lower())
    seen = set()
    keywords: List[str] = []
    for tok in tokens:
        if len(tok) <= 2 and not tok.isdigit():
            continue
        if tok in ANALYSIS_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
    return keywords


def detect_prompt_injection_signals(text: str) -> List[str]:
    """Identify common prompt-injection phrases in queries or document excerpts."""
    signals: List[str] = []
    for regex, label in INJECTION_PATTERNS:
        if regex.search(text):
            signals.append(label)
    return signals


def analyze_standalone_query(raw_query: str, max_chars: int = MAX_RAG_QUERY_CHARS) -> QueryAnalysis:
    """Validate and analyze a query without altering policy meaning or removing stopwords."""
    normalized = normalize_query_text(raw_query, max_chars=max_chars)
    entities = extract_preserved_entities(normalized)
    focus_keywords = extract_focus_keywords(normalized)
    injection_signals = detect_prompt_injection_signals(normalized)

    is_ambig = any(p.match(normalized) for p in AMBIGUOUS_STANDALONE_PATTERNS)
    if not is_ambig and len(focus_keywords) == 0 and FOLLOW_UP_PRONOUN_RE.search(normalized):
        is_ambig = True

    clarification = None
    if is_ambig:
        clarification = (
            "Your question refers to a topic that is unclear without more context. "
            "Which Nexora policy or topic (for example: PTO leave, expenses, work from home, or security) are you asking about?"
        )

    return QueryAnalysis(
        original_query=raw_query,
        normalized_query=normalized,
        retrieval_query=normalized,
        was_rewritten=False,
        rewrite_reason=None,
        is_follow_up=False,
        is_ambiguous_reference=is_ambig,
        clarification_prompt=clarification,
        preserved_entities=entities,
        focus_keywords=focus_keywords,
        injection_risk_detected=bool(injection_signals),
        injection_signals=injection_signals,
    )

