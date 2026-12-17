"""Typed data models and configuration validation for Phase 3 tokenization & chunking."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

CHUNKING_VERSION = "3.0.0"
DEFAULT_TOKENIZER_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE_TOKENS = 200
DEFAULT_CHUNK_OVERLAP_TOKENS = 30
DEFAULT_MIN_CHUNK_TOKENS = 40
# Effective max_seq_length for all-MiniLM-L6-v2 (from sentence_bert_config.json)
DEFAULT_EFFECTIVE_MAX_SEQ_LENGTH = 256
VALID_STRATEGIES = ("structure_aware", "recursive", "fixed_size")


@dataclass
class ChunkConfig:
    """Validated configuration controlling chunk generation."""

    strategy: str = "structure_aware"
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    min_chunk_tokens: int = DEFAULT_MIN_CHUNK_TOKENS
    max_encoded_sequence_length: int = DEFAULT_EFFECTIVE_MAX_SEQ_LENGTH

    def validate(self) -> None:
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unsupported chunking strategy '{self.strategy}'. "
                f"Choose from: {', '.join(VALID_STRATEGIES)}."
            )
        if self.chunk_size_tokens < 10:
            raise ValueError("chunk_size_tokens must be at least 10 tokens.")
        if self.chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens cannot be negative.")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({self.chunk_overlap_tokens}) must be strictly smaller "
                f"than chunk_size_tokens ({self.chunk_size_tokens}) to prevent infinite loops."
            )
        if self.min_chunk_tokens < 1 or self.min_chunk_tokens > self.chunk_size_tokens:
            raise ValueError(
                f"min_chunk_tokens ({self.min_chunk_tokens}) must be between 1 and chunk_size_tokens ({self.chunk_size_tokens})."
            )
        if self.max_encoded_sequence_length < 16:
            raise ValueError("max_encoded_sequence_length must be at least 16.")
        # Reserve room for [CLS] and [SEP] special tokens (2 tokens)
        if self.chunk_size_tokens > (self.max_encoded_sequence_length - 2):
            raise ValueError(
                f"chunk_size_tokens ({self.chunk_size_tokens}) exceeds maximum content budget "
                f"({self.max_encoded_sequence_length - 2}) for sequence limit {self.max_encoded_sequence_length}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "min_chunk_tokens": self.min_chunk_tokens,
            "max_encoded_sequence_length": self.max_encoded_sequence_length,
            "chunking_version": CHUNKING_VERSION,
        }


@dataclass
class TokenInfo:
    """Single token with ID, text slice, and character offset mapping."""

    index: int
    token: str
    token_id: int
    char_start: int
    char_end: int
    is_special: bool = False


@dataclass
class TokenizationResult:
    """Detailed output from the MiniLM WordPiece tokenizer."""

    text: str
    char_count: int
    word_count: int
    token_count: int
    tokens: List[str]
    token_ids: List[int]
    offsets: List[Tuple[int, int]]
    special_tokens: Dict[str, Any]
    vocab_size: int
    model_identifier: str
    tokenizer_revision: str
    tokenizer_algorithm: str
    model_advertised_max_length: int
    embedding_effective_max_length: int
    is_fast: bool
    decoded_text: str
    latency_ms: float
    token_items: List[TokenInfo] = field(default_factory=list)


@dataclass
class TextSegment:
    """Atomic source-tracked text span from a cleaned document unit."""

    text: str
    unit_index: int
    unit_type: str
    page_number: Optional[int]
    section_title: Optional[str]
    char_start: int  # Global offset inside document cleaned_text
    char_end: int
    line_start: Optional[int] = None
    line_end: Optional[int] = None


@dataclass
class DraftChunk:
    """Intermediate chunk produced by a chunking strategy before traceability enrichment."""

    chunk_index: int
    chunk_text: str
    section_heading: Optional[str]
    contextual_heading: Optional[str]
    source_unit_ids: List[int]
    source_page_numbers: List[int]
    source_character_offsets: List[Dict[str, Any]]
    overlap_token_count: int = 0
    strategy_notes: List[str] = field(default_factory=list)


@dataclass
class ChunkRecord:
    """Persisted Phase 3 chunk record with complete provenance and token metrics."""

    chunk_id: str
    document_id: str
    policy_id: Optional[str]
    policy_title: Optional[str]
    policy_version: Optional[str]
    chunk_index: int
    chunking_strategy: str
    chunking_version: str
    tokenizer_identifier: str
    tokenizer_revision: str
    preprocessing_version: str
    document_content_hash: str
    chunk_content_hash: str
    chunk_text: str
    contextual_heading: Optional[str]
    section_heading: Optional[str]
    source_unit_ids: List[int]
    source_page_numbers: List[int]
    source_character_offsets: List[Dict[str, Any]]
    character_count: int
    word_count: int
    token_count: int
    encoded_token_count: int
    overlap_token_count: int
    previous_chunk_id: Optional[str]
    next_chunk_id: Optional[str]
    quality_warnings: List[str]
    is_active: bool
    created_at: str


@dataclass
class ChunkQualityReport:
    """Validation metrics for chunks generated from a single document."""

    document_id: str
    strategy: str
    passed: bool
    total_chunks: int
    min_tokens: int
    max_tokens: int
    avg_tokens: float
    median_tokens: float
    total_chunk_tokens: int
    overlap_duplicated_tokens: int
    source_coverage_ratio: float
    missing_source_spans: List[Dict[str, int]]
    token_limit_violations: int
    duplicate_chunk_count: int
    preserved_policy_ids: bool
    preserved_numbers_count: Tuple[int, int]
    preserved_negations_count: Tuple[int, int]
    warnings: List[str] = field(default_factory=list)

