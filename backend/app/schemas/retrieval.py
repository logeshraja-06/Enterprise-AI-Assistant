"""Pydantic request and response schemas for Phase 5 Vector Database & Semantic Retrieval APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RetrievalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Optional[Dict[str, Optional[str]]] = None
    similarity_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    device_preference: str = Field(default="auto")


class SyncIndexRequest(BaseModel):
    document_id: Optional[str] = None
    job_type: str = Field(default="manual_sync", max_length=64)


class RetrievalCandidateSchema(BaseModel):
    rank: int
    embedding_id: str
    chunk_id: str
    document_id: str
    policy_id: Optional[str] = None
    policy_title: Optional[str] = None
    policy_version: Optional[str] = None
    category: Optional[str] = None
    section_heading: Optional[str] = None
    source_page_numbers: List[int]
    chunk_index: int
    chunk_text: str
    cosine_similarity: float
    cosine_distance: float
    dot_product: float
    euclidean_distance: float
    chunk_content_hash: str
    embedding_input_hash: str
    model_revision: str
    input_format_version: str
    vector_norm: float
    validated_against_sqlite: bool = True


class RetrievalSearchResponse(BaseModel):
    search_mode: str
    collection_name: Optional[str] = None
    query: str
    query_token_count: int
    device_used: str
    top_k_requested: int
    result_count: int
    collection_vector_count: Optional[int] = None
    eligible_corpus_count: Optional[int] = None
    unvalidated_stale_filtered: Optional[int] = 0
    filters_applied: Dict[str, str]
    similarity_threshold: Optional[float] = None
    query_embedding_latency_ms: float
    vector_search_latency_ms: float
    sqlite_resolution_latency_ms: Optional[float] = 0.0
    end_to_end_latency_ms: float
    max_chroma_vs_numpy_score_diff: Optional[float] = None
    evidence_only_notice: str = (
        "Retrieved source passages only — cosine similarity does not verify factual truth or negation. No LLM answer generated."
    )
    results: List[RetrievalCandidateSchema]


class RetrievalCompareResponse(BaseModel):
    query: str
    query_embedding_latency_ms: float
    device_used: str
    top_k: int
    filters_applied: Dict[str, str]
    chroma: RetrievalSearchResponse
    exact_numpy: RetrievalSearchResponse
    agreement: Dict[str, Any]


class RetrievalStatusResponse(BaseModel):
    chromadb_version: str
    telemetry_disabled: bool
    collection_name: str
    collection_exists: bool
    index_ready: bool
    in_sync: bool
    sqlite_active_embeddings: int
    chroma_indexed_vectors: int
    distance_space: str
    hnsw_configuration: Dict[str, Any]
    index_storage_bytes: int
    job_counts: Dict[str, int]


class RetrievalCollectionItem(BaseModel):
    name: str
    vector_count: int
    metadata: Dict[str, Any]
    hnsw_configuration: Dict[str, Any]
    is_active_default: bool


class RetrievalCollectionsResponse(BaseModel):
    total_collections: int
    collections: List[RetrievalCollectionItem]


class SyncResultResponse(BaseModel):
    job_id: str
    status: str
    collection_name: str
    sqlite_eligible_count: int
    chroma_vector_count: int
    upserted_count: int
    deleted_count: int
    skipped_count: int
    in_sync: bool
    sync_latency_ms: float
    rebuild_total_latency_ms: Optional[float] = None


class RetrievalEvaluationRequest(BaseModel):
    ks: List[int] = Field(default=[1, 3, 5, 10])
    include_chunking_ablation: bool = Field(default=False)


class RetrievalBenchmarkRequest(BaseModel):
    repetitions: int = Field(default=5, ge=1, le=20)
    include_synthetic_scaling: bool = Field(default=True)
    synthetic_sizes: List[int] = Field(default=[1000, 10000])

