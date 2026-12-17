"""Pydantic response and request schemas for Phase 2 document ingestion & NLP preprocessing."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class QualityCheckSchema(BaseModel):
    name: str
    passed: bool
    severity: str
    message: str


class PreprocessingOperationSchema(BaseModel):
    name: str
    applied: bool
    description: str
    details: Optional[str] = None


class DocumentRecordSchema(BaseModel):
    document_id: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    sha256: str
    policy_id: Optional[str] = None
    policy_title: Optional[str] = None
    policy_version: Optional[str] = None
    effective_date: Optional[str] = None
    owner: Optional[str] = None
    category: Optional[str] = None
    upload_timestamp: str
    processing_timestamp: str
    page_count: Optional[int] = None
    character_count: int
    cleaned_character_count: int
    word_count: int
    cleaned_word_count: int
    processing_status: str
    extraction_warnings: List[str]
    quality_checks: List[QualityCheckSchema]
    preprocessing_operations: List[PreprocessingOperationSchema]
    preprocessing_version: str
    source_type: str
    extraction_time_ms: float
    preprocessing_time_ms: float
    total_time_ms: float


class DocumentUploadItemSchema(BaseModel):
    filename: str
    status: str  # "processed" | "ocr_required" | "duplicate" | "failed"
    duplicate: bool = False
    message: str
    error_code: Optional[str] = None
    document: Optional[DocumentRecordSchema] = None


class DocumentUploadResponse(BaseModel):
    total_submitted: int
    processed_count: int
    duplicate_count: int
    failed_count: int
    results: List[DocumentUploadItemSchema]


class DocumentListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[DocumentRecordSchema]


class DocumentUnitSchema(BaseModel):
    unit_index: int
    unit_type: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    raw_text: Optional[str] = None
    cleaned_text: Optional[str] = None
    char_count: int
    cleaned_char_count: int
    word_count: int
    warnings: List[str] = Field(default_factory=list)


class DocumentContentResponse(BaseModel):
    document_id: str
    original_filename: str
    file_type: str
    processing_status: str
    preprocessing_version: str
    view: str
    page_count: Optional[int] = None
    raw_text: Optional[str] = None
    cleaned_text: Optional[str] = None
    units: List[DocumentUnitSchema]


class DocumentPreviewUnitSchema(BaseModel):
    unit_index: int
    unit_type: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    raw_text: str
    cleaned_text: str
    raw_char_count: int
    cleaned_char_count: int
    warnings: List[str] = Field(default_factory=list)


class DocumentPreviewResponse(BaseModel):
    document_id: str
    original_filename: str
    file_type: str
    processing_status: str
    page_count: Optional[int] = None
    raw_character_count: int
    cleaned_character_count: int
    raw_word_count: int
    cleaned_word_count: int
    units: List[DocumentPreviewUnitSchema]


class DocumentStatsResponse(BaseModel):
    total_documents: int
    processed_count: int
    ocr_required_count: int
    failed_count: int
    sample_policy_count: int
    uploaded_count: int
    total_pages: int
    total_raw_characters: int
    total_cleaned_characters: int
    total_words: int
    by_file_type: Dict[str, int]


class SampleDocIngestionSummary(BaseModel):
    policy_id: Optional[str] = None
    document_id: str
    filename: str
    duplicate_skipped: bool
    processing_status: str
    page_count: Optional[int] = None
    character_count: int
    cleaned_character_count: int
    word_count: int
    total_time_ms: float


class MarkdownComparisonItem(BaseModel):
    policy_id: str
    markdown_chars: int
    pdf_cleaned_chars: int
    policy_id_preserved: bool
    version_preserved: bool
    missing_numeric_tokens: List[str]
    status: str
    notes: List[str]


class SampleIngestionResponse(BaseModel):
    total_sample_policies: int
    newly_ingested: int
    already_present_skipped: int
    failed: int
    documents: List[SampleDocIngestionSummary]
    markdown_comparison: List[MarkdownComparisonItem]


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
    original_filename: str
    message: str


class NLPPreprocessRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    simulate_pdf_mode: bool = Field(
        default=False,
        description="Enable PDF-specific line-break hyphen repair for testing PDF snippets.",
    )


class NLPPreprocessResponse(BaseModel):
    raw_text: str
    cleaned_text: str
    raw_char_count: int
    cleaned_char_count: int
    raw_word_count: int
    cleaned_word_count: int
    preprocessing_version: str
    preprocessing_time_ms: float
    operations: List[PreprocessingOperationSchema]

