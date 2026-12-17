"""Pydantic request schemas for Phase 7 RAG APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from ai.rag.config import (
    DEFAULT_RAG_CONTEXT_LENGTH,
    DEFAULT_RAG_MAX_OUTPUT_TOKENS,
    DEFAULT_RAG_MODEL,
    DEFAULT_RAG_TEMPERATURE,
    DEFAULT_RAG_TOP_K,
    DEFAULT_RAG_TOP_K_SAMPLING,
    DEFAULT_RAG_TOP_P,
    MAX_RAG_QUERY_CHARS,
)
from app.schemas.llm import ChatTurnMessageInput


class RAGAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_RAG_QUERY_CHARS)
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    history: List[ChatTurnMessageInput] = Field(default_factory=list, max_length=20)
    regenerate_message_id: Optional[str] = Field(default=None, max_length=64)
    model_id: str = Field(default=DEFAULT_RAG_MODEL, max_length=120)
    top_k: int = Field(default=DEFAULT_RAG_TOP_K, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    filters: Optional[Dict[str, Any]] = None
    temperature: float = Field(default=DEFAULT_RAG_TEMPERATURE, ge=0.0, le=1.0)
    top_p: float = Field(default=DEFAULT_RAG_TOP_P, ge=0.05, le=1.0)
    top_k_sampling: int = Field(default=DEFAULT_RAG_TOP_K_SAMPLING, ge=1, le=100)
    max_output_tokens: int = Field(default=DEFAULT_RAG_MAX_OUTPUT_TOKENS, ge=64, le=1024)
    context_length: int = Field(default=DEFAULT_RAG_CONTEXT_LENGTH, ge=1024, le=8192)
    allow_conversational_rewrite: bool = Field(default=True)
    enable_corrective_retry: bool = Field(default=True)
    # Phase 8 optional advanced RAG controls (default preserves frozen optimal config on live calls)
    retrieval_mode: Optional[str] = Field(default=None, pattern="^(dense_only|sparse_only|hybrid_rrf|dense_reranked|hybrid_reranked)$")
    enable_mmr: bool = Field(default=False)
    mmr_lambda: float = Field(default=0.70, ge=0.1, le=1.0)
    enable_decomposition: bool = Field(default=True)
    enable_multi_hop: bool = Field(default=True)
    enable_compression: bool = Field(default=True)
    rerank_device: Optional[str] = Field(default="auto", pattern="^(auto|cpu|cuda)$")
    rrf_k: int = Field(default=60, ge=1, le=200)
    use_cache: bool = Field(default=True)


class RAGPreviewRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_RAG_QUERY_CHARS)
    history: List[ChatTurnMessageInput] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=DEFAULT_RAG_TOP_K, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    filters: Optional[Dict[str, Any]] = None
    max_output_tokens: int = Field(default=DEFAULT_RAG_MAX_OUTPUT_TOKENS, ge=64, le=1024)
    context_length: int = Field(default=DEFAULT_RAG_CONTEXT_LENGTH, ge=1024, le=8192)
    allow_conversational_rewrite: bool = Field(default=True)


class RAGEvaluationRunRequest(BaseModel):
    model_id: str = Field(default=DEFAULT_RAG_MODEL, max_length=120)
    top_k: int = Field(default=DEFAULT_RAG_TOP_K, ge=1, le=20)
    include_challenge: bool = Field(default=True)
    include_three_way_comparison: bool = Field(default=True)
    comparison_sample_ids: Optional[List[str]] = None


class RAGBenchmarkRequest(BaseModel):
    model_id: str = Field(default=DEFAULT_RAG_MODEL, max_length=120)
    top_k: int = Field(default=DEFAULT_RAG_TOP_K, ge=1, le=20)
    warm_iterations: int = Field(default=5, ge=1, le=10)
    test_context_2048: bool = Field(default=True)

