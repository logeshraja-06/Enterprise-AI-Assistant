"""Schemas for Nexora Technologies synthetic policy & evaluation datasets."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PolicyDocumentSummary(BaseModel):
    """Metadata summary for one synthetic company policy document."""

    policy_id: str
    title: str
    category: str
    version: str
    effective_date: str
    owner: str
    summary: str
    markdown_file: str
    pdf_file: str
    pdf_exists: bool
    pdf_size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    sections: List[str]
    synthetic_data: bool = True


class PolicyDocumentDetail(PolicyDocumentSummary):
    """Full policy document including raw Markdown source content."""

    content_markdown: str


class PolicyListResponse(BaseModel):
    """Response model for GET /api/policies."""

    company_name: str
    synthetic_data_notice: str
    total_policies: int
    policies: List[PolicyDocumentSummary]


class EvaluationQuestionItem(BaseModel):
    """Single evaluation benchmark question for future RAG phases."""

    id: str
    question: str
    category: str = Field(..., description="answerable, unanswerable, or ambiguous")
    expected_answer: str
    source_policy_id: Optional[str] = None
    source_document: Optional[str] = None
    source_section: Optional[str] = None
    source_page: Optional[int] = None
    difficulty: str
    notes: str


class EvaluationDatasetResponse(BaseModel):
    """Response model for GET /api/evaluation/questions."""

    synthetic_data_notice: str
    total_questions: int
    category_counts: Dict[str, int]
    evaluation_executed: bool = False
    evaluation_status: str = "upcoming_phase_5"
    questions: List[EvaluationQuestionItem]

