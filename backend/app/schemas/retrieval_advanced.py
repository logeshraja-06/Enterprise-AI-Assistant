"""Pydantic schemas for Phase 8 Sparse BM25, Hybrid RRF, Cross-Encoder Reranking, HNSW & Cache APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SparseSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    top_k: int = Field(default=10, ge=1, le=30)
    k1: float = Field(default=1.5, ge=0.1, le=4.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    filters: Optional[Dict[str, Optional[str]]] = None
    use_cache: bool = Field(default=True)


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    mode: str = Field(default="hybrid_reranked", pattern="^(dense_only|sparse_only|hybrid_rrf|dense_reranked|hybrid_reranked)$")
    top_k: int = Field(default=5, ge=1, le=20)
    dense_top_k: int = Field(default=10, ge=1, le=30)
    sparse_top_k: int = Field(default=10, ge=1, le=30)
    fused_limit: int = Field(default=15, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1, le=200)
    dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    sparse_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    filters: Optional[Dict[str, Optional[str]]] = None
    enable_mmr: bool = Field(default=False)
    mmr_lambda: float = Field(default=0.70, ge=0.1, le=1.0)
    rerank_device: Optional[str] = Field(default=None, pattern="^(auto|cpu|cuda)$")
    use_cache: bool = Field(default=True)


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=20)
    source_mode: str = Field(default="hybrid_rrf", pattern="^(dense_only|sparse_only|hybrid_rrf)$")
    candidate_limit: int = Field(default=15, ge=1, le=30)
    filters: Optional[Dict[str, Optional[str]]] = None
    device: Optional[str] = Field(default="auto", pattern="^(auto|cpu|cuda)$")


class AdvancedCompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    filters: Optional[Dict[str, Optional[str]]] = None
    enable_mmr: bool = Field(default=False)
    rerank_device: Optional[str] = Field(default="auto", pattern="^(auto|cpu|cuda)$")


class HNSWBenchmarkRequest(BaseModel):
    vector_count: int = Field(default=1000, ge=200, le=10000)
    distribution: str = Field(default="clustered", pattern="^(isotropic|clustered)$")
    query_sample_count: int = Field(default=12, ge=3, le=25)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryDecomposeRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    max_subqueries: int = Field(default=3, ge=1, le=3)


class AdvancedRAGPreviewRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    retrieval_mode: str = Field(default="hybrid_reranked", pattern="^(dense_only|sparse_only|hybrid_rrf|dense_reranked|hybrid_reranked)$")
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    enable_mmr: bool = Field(default=False)
    mmr_lambda: float = Field(default=0.70, ge=0.1, le=1.0)
    enable_decomposition: bool = Field(default=True)
    enable_multi_hop: bool = Field(default=True)
    enable_compression: bool = Field(default=True)
    rerank_device: Optional[str] = Field(default="auto", pattern="^(auto|cpu|cuda)$")
    filters: Optional[Dict[str, Optional[str]]] = None
    use_cache: bool = Field(default=True)


class AdvancedRAGEvaluationRunRequest(BaseModel):
    split: str = Field(default="development", pattern="^(development|primary|holdout)$")
    retrieval_only: bool = Field(default=True)
    config_ids: Optional[List[str]] = None
    rerank_device: str = Field(default="auto", pattern="^(auto|cpu|cuda)$")

