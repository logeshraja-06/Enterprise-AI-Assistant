"""Pydantic request and response schemas for Phase 3 tokenization & chunking APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TokenizeRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=50000)
    include_special_tokens: bool = Field(default=False)
    include_padding_truncation_demo: bool = Field(default=True)
    demo_max_length: int = Field(default=12, ge=4, le=64)


class TokenItemSchema(BaseModel):
    index: int
    token: str
    token_id: int
    char_start: int
    char_end: int
    is_special: bool


class TokenizeResponse(BaseModel):
    text: str
    char_count: int
    word_count: int
    token_count: int
    tokens: List[str]
    token_ids: List[int]
    offsets: List[List[int]]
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
    token_items: List[TokenItemSchema]
    padding_truncation_demo: Optional[Dict[str, Any]] = None


class TokenizerInfoResponse(BaseModel):
    model_identifier: str
    tokenizer_revision: str
    tokenizer_class: str
    tokenizer_algorithm: str
    is_fast: bool
    vocab_size: int
    special_tokens: Dict[str, Any]
    all_special_tokens: List[str]
    all_special_ids: List[int]
    tokenizer_advertised_max_length: int
    embedding_effective_max_length: int
    max_content_tokens_without_special: int
    cold_load_time_ms: Optional[float] = None
    cache_size_bytes: int
    offline_cached: bool
    language_suitability_note: str


class ChunkConfigInput(BaseModel):
    strategy: str = Field(default="structure_aware")
    chunk_size_tokens: int = Field(default=200, ge=10, le=254)
    chunk_overlap_tokens: int = Field(default=30, ge=0, le=253)
    min_chunk_tokens: int = Field(default=40, ge=1, le=254)


class ChunkPreviewRequest(ChunkConfigInput):
    text: str = Field(..., min_length=1, max_length=50000)
    title: Optional[str] = Field(default=None, max_length=150)


class ChunkGenerateRequest(ChunkConfigInput):
    document_ids: Optional[List[str]] = Field(default=None, max_length=50)
    force_regenerate: bool = Field(default=False)


class ChunkCompareRequest(BaseModel):
    chunk_size_tokens: int = Field(default=200, ge=10, le=254)
    chunk_overlap_tokens: int = Field(default=30, ge=0, le=253)
    min_chunk_tokens: int = Field(default=40, ge=1, le=254)
    document_id: Optional[str] = Field(default=None)


class ChunkRecordSchema(BaseModel):
    chunk_id: str
    run_id: Optional[str] = None
    document_id: str
    policy_id: Optional[str] = None
    policy_title: Optional[str] = None
    policy_version: Optional[str] = None
    chunk_index: int
    chunking_strategy: str
    chunking_version: str
    tokenizer_identifier: str
    tokenizer_revision: str
    preprocessing_version: str
    document_content_hash: str
    chunk_content_hash: str
    chunk_text: str
    contextual_heading: Optional[str] = None
    section_heading: Optional[str] = None
    source_unit_ids: List[int]
    source_page_numbers: List[int]
    source_character_offsets: List[Dict[str, Any]]
    character_count: int
    word_count: int
    token_count: int
    encoded_token_count: int
    overlap_token_count: int
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    quality_warnings: List[str]
    is_active: bool
    is_stale: bool = False
    created_at: str


class ChunkListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[ChunkRecordSchema]


class DocumentChunksResponse(BaseModel):
    document_id: str
    policy_id: Optional[str] = None
    original_filename: str
    chunk_status: str
    stale_chunk_count: int
    active_run: Optional[Dict[str, Any]] = None
    total_chunks: int
    chunks: List[ChunkRecordSchema]


class ChunkPreviewResponse(BaseModel):
    preview_only: bool
    persisted: bool
    strategy: str
    config: Dict[str, Any]
    source_text: str
    source_char_count: int
    source_word_count: int
    source_token_count: int
    latency_ms: float
    quality: Dict[str, Any]
    chunks: List[ChunkRecordSchema]


class ChunkGenerateResponse(BaseModel):
    strategy: str
    config: Dict[str, Any]
    processed_documents: int
    newly_chunked_documents: int
    skipped_idempotent_documents: int
    total_chunks: int
    total_time_ms: float
    documents: List[Dict[str, Any]]


class ChunkStatsResponse(BaseModel):
    total_processed_documents: int
    chunked_documents: int
    active_chunks: int
    stale_chunks: int
    min_tokens: int
    max_tokens: int
    avg_tokens: float
    total_tokens: int
    overlap_duplicated_tokens: int
    total_characters: int
    average_source_coverage_ratio: float
    chunks_by_strategy: Dict[str, int]
    active_configuration: Optional[Dict[str, Any]] = None


class ChunkComparisonResponse(BaseModel):
    compared_documents: int
    config: Dict[str, Any]
    total_comparison_time_ms: float
    strategies: List[Dict[str, Any]]

