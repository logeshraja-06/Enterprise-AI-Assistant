"""Shared typed data models for the Phase 2 document ingestion pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ValidationResult:
    """Result of validating an uploaded or local document file."""

    is_valid: bool
    sanitized_filename: str
    file_type: str
    file_size_bytes: int
    sha256: str
    error_code: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class ContentUnit:
    """Single page (PDF) or section/paragraph/table unit (DOCX, TXT, MD)."""

    unit_index: int
    unit_type: str  # "page" | "section" | "paragraph" | "table"
    raw_text: str
    cleaned_text: str = ""
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """Output returned by format-specific parsers (PDF, DOCX, TXT, Markdown)."""

    file_type: str
    raw_text: str
    units: List[ContentUnit] = field(default_factory=list)
    page_count: Optional[int] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    ocr_required: bool = False
    extraction_time_ms: float = 0.0


@dataclass
class PreprocessingOperationRecord:
    """Audit record for a single deterministic preprocessing step."""

    name: str
    applied: bool
    description: str
    details: Optional[str] = None


@dataclass
class PreprocessingResult:
    """Deterministic NLP preprocessing output preserving raw & cleaned text."""

    raw_text: str
    cleaned_text: str
    raw_char_count: int
    cleaned_char_count: int
    raw_word_count: int
    cleaned_word_count: int
    preprocessing_version: str
    operations: List[PreprocessingOperationRecord] = field(default_factory=list)
    unit_cleaned_texts: List[str] = field(default_factory=list)
    removed_header_footer_lines: List[str] = field(default_factory=list)
    preprocessing_time_ms: float = 0.0


@dataclass
class ExtractedMetadata:
    """Structured metadata extracted from document content and/or manifest."""

    policy_id: Optional[str] = None
    policy_title: Optional[str] = None
    policy_version: Optional[str] = None
    effective_date: Optional[str] = None
    owner: Optional[str] = None
    category: Optional[str] = None
    metadata_source: str = "extracted"  # "manifest" | "extracted" | "none"


@dataclass
class QualityCheckResult:
    """Individual quality validation check outcome."""

    name: str
    passed: bool
    severity: str  # "info" | "warning" | "error"
    message: str


@dataclass
class QualityReport:
    """Aggregated data quality validation report."""

    passed: bool
    warnings: List[str] = field(default_factory=list)
    checks: List[QualityCheckResult] = field(default_factory=list)

