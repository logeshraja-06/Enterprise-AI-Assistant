"""Strongly typed dataclasses for Phase 7 RAG pipeline stages, traces & outputs."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RAGResponseStatus(str, Enum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CLARIFICATION_REQUIRED = "clarification_required"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    VALIDATION_FAILED = "validation_failed"
    RUNTIME_UNAVAILABLE = "runtime_unavailable"
    CANCELLED = "cancelled"


@dataclass
class QueryAnalysis:
    original_query: str
    normalized_query: str
    retrieval_query: str
    was_rewritten: bool = False
    rewrite_reason: Optional[str] = None
    is_follow_up: bool = False
    is_ambiguous_reference: bool = False
    clarification_prompt: Optional[str] = None
    preserved_entities: List[str] = field(default_factory=list)
    focus_keywords: List[str] = field(default_factory=list)
    injection_risk_detected: bool = False
    injection_signals: List[str] = field(default_factory=list)
    query_token_count_minilm: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceItem:
    evidence_id: str  # Temporary prompt marker e.g. "E1"
    chunk_id: str
    document_id: str
    policy_id: Optional[str]
    policy_title: Optional[str]
    policy_version: Optional[str]
    category: Optional[str]
    section_heading: Optional[str]
    source_page_numbers: List[int]
    chunk_index: int
    chunk_text: str
    cosine_similarity: float
    retrieval_rank: int
    chunk_content_hash: str
    embedding_input_hash: Optional[str]
    model_revision: str
    input_format_version: str
    validated_against_sqlite: bool = True
    selected: bool = True
    rejection_reason: Optional[str] = None
    lexical_overlap_score: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    token_count_llm: int = 0
    token_count_mode: str = "estimated_bpe"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceSelectionReport:
    retrieved_count: int
    selected_evidence: List[EvidenceItem]
    rejected_evidence: List[EvidenceItem]
    answerability_assessment: str  # "answerable_candidates", "insufficient", "ambiguous", "conflicting"
    decision_reason: str
    conflict_detected: bool = False
    conflict_details: List[str] = field(default_factory=list)
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    conditional_branches_detected: bool = False
    missing_focus_terms: List[str] = field(default_factory=list)
    max_similarity: float = 0.0
    max_lexical_overlap: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieved_count": self.retrieved_count,
            "selected_count": len(self.selected_evidence),
            "rejected_count": len(self.rejected_evidence),
            "selected_evidence": [e.to_dict() for e in self.selected_evidence],
            "rejected_evidence": [e.to_dict() for e in self.rejected_evidence],
            "answerability_assessment": self.answerability_assessment,
            "decision_reason": self.decision_reason,
            "conflict_detected": self.conflict_detected,
            "conflict_details": list(self.conflict_details),
            "clarification_needed": self.clarification_needed,
            "clarification_question": self.clarification_question,
            "conditional_branches_detected": self.conditional_branches_detected,
            "missing_focus_terms": list(self.missing_focus_terms),
            "max_similarity": round(self.max_similarity, 4),
            "max_lexical_overlap": round(self.max_lexical_overlap, 4),
            "notes": list(self.notes),
        }


@dataclass
class ContextBudgetReport:
    context_length: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    system_prompt_tokens: int
    history_tokens: int
    user_question_tokens: int
    evidence_tokens: int
    total_prompt_tokens: int
    token_count_mode: str  # "exact_qwen_tokenizer" | "estimated_bpe"
    tokenizer_name: str
    selected_evidence_count: int
    dropped_evidence_count: int
    dropped_reasons: List[Dict[str, str]] = field(default_factory=list)
    history_turns_included: int = 0
    history_turns_dropped: int = 0
    runtime_prompt_eval_count: Optional[int] = None
    runtime_eval_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGCitation:
    evidence_id: str
    document_id: str
    policy_id: Optional[str]
    policy_title: Optional[str]
    policy_version: Optional[str]
    chunk_id: str
    source_page_numbers: List[int]
    section_heading: Optional[str]
    excerpt: str
    cosine_similarity: float
    chunk_content_hash: str
    source_status: str = "verified_active"  # "verified_active" | "source_modified" | "source_deleted"
    valid_reference: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    passed: bool
    citations_valid: bool
    invalid_citation_ids: List[str] = field(default_factory=list)
    numeric_consistency_passed: bool = True
    missing_numeric_claims: List[str] = field(default_factory=list)
    policy_id_consistency_passed: bool = True
    missing_policy_ids: List[str] = field(default_factory=list)
    negation_warnings: List[str] = field(default_factory=list)
    prompt_injection_leaked: bool = False
    abstention_detected: bool = False
    clarification_detected: bool = False
    corrective_retry_attempted: bool = False
    validation_notes: List[str] = field(default_factory=list)
    automated_check_limitation: str = (
        "Deterministic checks verify cited IDs, numbers, dates, and policy IDs present in evidence, "
        "which does not guarantee complete semantic entailment."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResult:
    run_id: str
    status: RAGResponseStatus
    answer: str
    verified: bool
    query_analysis: QueryAnalysis
    selection_report: EvidenceSelectionReport
    context_budget: Optional[ContextBudgetReport]
    citations: List[RAGCitation]
    validation: Optional[ValidationReport]
    model_id: str
    prompt_version: str
    retrieval_config_snapshot: Dict[str, Any]
    generation_params_snapshot: Dict[str, Any]
    prompt_messages_preview: List[Dict[str, str]]
    latency_breakdown_ms: Dict[str, float]
    conversation_id: Optional[str] = None
    user_message_id: Optional[str] = None
    assistant_message_id: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "answer": self.answer,
            "verified": self.verified,
            "query_analysis": self.query_analysis.to_dict(),
            "selection_report": self.selection_report.to_dict(),
            "context_budget": self.context_budget.to_dict() if self.context_budget else None,
            "citations": [c.to_dict() for c in self.citations],
            "validation": self.validation.to_dict() if self.validation else None,
            "model_id": self.model_id,
            "prompt_version": self.prompt_version,
            "retrieval_config_snapshot": self.retrieval_config_snapshot,
            "generation_params_snapshot": self.generation_params_snapshot,
            "prompt_messages_preview": self.prompt_messages_preview,
            "latency_breakdown_ms": {k: round(float(v), 2) for k, v in self.latency_breakdown_ms.items()},
            "conversation_id": self.conversation_id,
            "user_message_id": self.user_message_id,
            "assistant_message_id": self.assistant_message_id,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }

