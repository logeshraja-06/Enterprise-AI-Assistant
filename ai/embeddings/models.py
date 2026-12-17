"""Typed data models for Phase 4 embedding generation and inspection."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EmbeddingQualityReport:
    """Numerical & lifecycle validation report for generated embeddings."""

    passed: bool
    total_vectors: int
    expected_dimension: int
    actual_dimension: int
    dtype: str
    nan_count: int
    inf_count: int
    zero_vector_count: int
    min_norm: float
    max_norm: float
    mean_norm: float
    norm_tolerance_violations: int
    oversized_input_count: int
    checks: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ChunkEmbeddingRecord:
    """Persistent embedding record for one active chunk."""

    embedding_id: str
    run_id: str
    chunk_id: str
    document_id: str
    policy_id: Optional[str]
    model_identifier: str
    model_revision: str
    tokenizer_revision: str
    embedding_dimension: int
    embedding_dtype: str
    embedding_vector_bytes: bytes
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
    is_active: bool
    is_stale: bool
    created_at: str


@dataclass
class PairwiseSimilarityResult:
    """Educational pairwise vector similarity breakdown."""

    text_a: str
    text_b: str
    dimension: int
    device_used: str
    norm_a: float
    norm_b: float
    cosine_similarity: float
    dot_product: float
    euclidean_distance: float
    unnormalized_dot_product: Optional[float] = None
    unnormalized_euclidean_distance: Optional[float] = None
    unnormalized_norm_a: Optional[float] = None
    unnormalized_norm_b: Optional[float] = None
    preview_a: List[float] = field(default_factory=list)
    preview_b: List[float] = field(default_factory=list)
    latency_ms: float = 0.0

