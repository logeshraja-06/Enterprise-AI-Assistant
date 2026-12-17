"""Pydantic request and response schemas for Phase 4 embeddings & transformer APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelLoadRequest(BaseModel):
    device_preference: str = Field(default="auto", description="auto, cpu, or cuda")


class EmbeddingModelStatusResponse(BaseModel):
    model_identifier: str
    pinned_revision: str
    resolved_revision: Optional[str] = None
    loaded: bool
    active_device: Optional[str] = None
    device_preference: str
    cuda_available: bool
    torch_version: Optional[str] = None
    cuda_runtime_version: Optional[str] = None
    gpu_name: Optional[str] = None
    vram_total_mib: Optional[int] = None
    fallback_reason: Optional[str] = None
    cold_load_time_ms: Optional[float] = None
    loaded_from_offline_cache: bool
    load_error: Optional[str] = None


class EmbeddingModelInfoResponse(EmbeddingModelStatusResponse):
    embedding_dimension: Optional[int] = None
    effective_max_seq_length: Optional[int] = None
    total_parameters: Optional[int] = None
    trainable_parameters: Optional[int] = None
    architecture_details: Optional[Dict[str, Any]] = None
    cache_size_bytes: int
    weights_size_bytes: int
    offline_ready: bool = False
    license: str
    limitations: List[str] = Field(default_factory=list)


class EncodeTextRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=64)
    device_preference: str = Field(default="auto")
    batch_size: int = Field(default=16, ge=1, le=64)
    normalize_embeddings: bool = Field(default=True)
    include_full_vectors: bool = Field(default=True)


class EncodedVectorItem(BaseModel):
    index: int
    text_preview: str
    tokens: List[str]
    token_ids: List[int]
    token_count: int
    dimension: int
    vector_norm: float
    vector_preview: List[float]
    vector_values: Optional[List[float]] = None


class EncodeTextResponse(BaseModel):
    model_identifier: str
    model_revision: str
    device_used: str
    dtype: str
    normalized: bool
    latency_ms: float
    embeddings_per_second: float
    items: List[EncodedVectorItem]


class TransformerInspectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    device_preference: str = Field(default="auto")


class TransformerInspectResponse(BaseModel):
    input_text: str
    tokens: List[str]
    token_count: int
    token_ids: List[int]
    attention_mask: List[int]
    input_tensor_shape: List[int]
    initial_token_embedding_shape: List[int]
    transformer_layer_count: int
    attention_head_count: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    total_parameters: int
    hidden_state_shapes: List[List[int]]
    last_hidden_state_shape: List[int]
    pooled_embedding_shape: List[int]
    final_embedding_dimension: int
    vector_norm: float
    final_embedding_preview: List[float]
    attention_inspection: Dict[str, Any]
    device_used: str
    dtype: str
    latency_ms: float


class PairwiseCompareRequest(BaseModel):
    text_a: str = Field(..., min_length=1, max_length=4000)
    text_b: str = Field(..., min_length=1, max_length=4000)
    device_preference: str = Field(default="auto")


class PairwiseCompareResponse(BaseModel):
    text_a: str
    text_b: str
    dimension: int
    device_used: str
    norm_a: float
    norm_b: float
    cosine_similarity: float
    dot_product: float
    euclidean_distance: float
    unnormalized_norm_a: Optional[float] = None
    unnormalized_norm_b: Optional[float] = None
    unnormalized_dot_product: Optional[float] = None
    unnormalized_euclidean_distance: Optional[float] = None
    preview_a: List[float]
    preview_b: List[float]
    latency_ms: float
    safety_note: str


class GenerateEmbeddingsRequest(BaseModel):
    device_preference: str = Field(default="auto")
    batch_size: int = Field(default=16, ge=1, le=128)
    input_mode: str = Field(default="heading_plus_text")
    normalize_embeddings: bool = Field(default=True)
    force_regenerate: bool = Field(default=False)


class GenerateEmbeddingsResponse(BaseModel):
    skipped_idempotent: bool
    run_id: Optional[str] = None
    document_id: Optional[str] = None
    model_identifier: str
    model_revision: str
    input_mode: str
    total_eligible_chunks: int
    newly_encoded_chunks: int
    reused_chunks: int
    skipped_ineligible_chunks: int
    embedding_dimension: int
    matrix_shape: List[int]
    inference_device: str
    quality_report: Optional[Dict[str, Any]] = None
    generation_latency_ms: float
    storage_latency_ms: float


class ChunkEmbeddingSchema(BaseModel):
    embedding_id: str
    run_id: str
    chunk_id: str
    document_id: str
    policy_id: Optional[str] = None
    model_identifier: str
    model_revision: str
    tokenizer_revision: str
    embedding_dimension: int
    embedding_dtype: str
    embedding_input_hash: str
    chunk_content_hash: str
    input_format_version: str
    input_mode: str
    normalization_method: str
    vector_norm: float
    encoded_token_count: int
    inference_device: str
    inference_latency: float
    embedding_version: str
    artifact_rel_path: str
    row_index: int
    vector_byte_size: int
    is_active: bool
    is_stale: bool
    created_at: str
    vector_preview: Optional[List[float]] = None
    vector_values: Optional[List[float]] = None
    chunk_index: Optional[int] = None
    section_heading: Optional[str] = None
    chunk_text_preview: Optional[str] = None


class EmbeddingListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[ChunkEmbeddingSchema]


class EmbeddingStatsResponse(BaseModel):
    active_chunks_total: int
    active_embeddings: int
    stale_embeddings: int
    embedded_documents: int
    min_norm: float
    max_norm: float
    avg_norm: float
    min_encoded_tokens: int
    max_encoded_tokens: int
    avg_encoded_tokens: float
    raw_vector_bytes: int
    npy_artifacts_bytes: int
    sqlite_file_bytes: int
    per_document_counts: List[Dict[str, Any]]
    active_run: Optional[Dict[str, Any]] = None


class PCAVisualizationResponse(BaseModel):
    available: bool
    reason: Optional[str] = None
    total_points: int
    explained_variance_ratio: List[float]
    cumulative_explained_variance: float
    note: Optional[str] = None
    points: List[Dict[str, Any]]


class BenchmarkRequest(BaseModel):
    repetitions: int = Field(default=5, ge=1, le=20)
    include_fp16_cuda: bool = Field(default=True)

