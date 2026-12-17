"""Configuration and parameter validation for the Phase 7 RAG pipeline."""

from dataclasses import dataclass
from typing import Optional

from ai.llm.config import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    MAX_USER_MESSAGE_CHARS,
    validate_localhost_url,
)
from ai.retrieval.config import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K

RAG_PIPELINE_VERSION = "7.0.0"
RAG_PROMPT_VERSION = "nexora-rag-v1.0.0"

DEFAULT_RAG_MODEL = DEFAULT_LLM_MODEL
DEFAULT_RAG_TOP_K = DEFAULT_TOP_K  # 5
DEFAULT_RAG_TEMPERATURE = 0.1
DEFAULT_RAG_TOP_P = 0.9
DEFAULT_RAG_TOP_K_SAMPLING = 20
DEFAULT_RAG_MAX_OUTPUT_TOKENS = 512
DEFAULT_RAG_CONTEXT_LENGTH = DEFAULT_CONTEXT_LENGTH  # 4096
DEFAULT_RAG_REPEAT_PENALTY = 1.1

MAX_RAG_QUERY_CHARS = 1500  # Matches Phase 5 MiniLM query safety bound
RAG_TOKEN_SAFETY_MARGIN = 96
MAX_CONVERSATION_HISTORY_TURNS = 4  # Latest 2 user-assistant pairs max
MAX_CORRECTIVE_RETRIES = 1
HIGH_SIMILARITY_HINT = 0.28
MIN_USABLE_SIMILARITY = 0.20


class RAGValidationError(Exception):
    """Typed domain validation error raised across the RAG pipeline."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RAGConfig:
    """Validated Phase 7 configuration combining retrieval + local LLM defaults."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    model_id: str = DEFAULT_RAG_MODEL
    top_k: int = DEFAULT_RAG_TOP_K
    similarity_threshold: Optional[float] = None
    temperature: float = DEFAULT_RAG_TEMPERATURE
    top_p: float = DEFAULT_RAG_TOP_P
    top_k_sampling: int = DEFAULT_RAG_TOP_K_SAMPLING
    max_output_tokens: int = DEFAULT_RAG_MAX_OUTPUT_TOKENS
    context_length: int = DEFAULT_RAG_CONTEXT_LENGTH
    repeat_penalty: float = DEFAULT_RAG_REPEAT_PENALTY
    max_query_chars: int = MAX_RAG_QUERY_CHARS
    max_history_turns: int = MAX_CONVERSATION_HISTORY_TURNS
    safety_margin_tokens: int = RAG_TOKEN_SAFETY_MARGIN
    enable_corrective_retry: bool = True
    allow_conversational_rewrite: bool = True
    prompt_version: str = RAG_PROMPT_VERSION
    request_timeout_seconds: float = 120.0

    def validate(self) -> "RAGConfig":
        validate_localhost_url(self.ollama_base_url)
        if not (MIN_TOP_K <= self.top_k <= MAX_TOP_K):
            raise RAGValidationError(
                "INVALID_TOP_K",
                f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}; got {self.top_k}.",
            )
        if self.similarity_threshold is not None and not (-1.0 <= self.similarity_threshold <= 1.0):
            raise RAGValidationError(
                "INVALID_THRESHOLD",
                "similarity_threshold must be between -1.0 and 1.0.",
            )
        if not (0.0 <= self.temperature <= 1.0):
            raise RAGValidationError("INVALID_TEMPERATURE", "RAG temperature must be between 0.0 and 1.0.")
        if not (0.05 <= self.top_p <= 1.0):
            raise RAGValidationError("INVALID_TOP_P", "top_p must be between 0.05 and 1.0.")
        if not (1 <= self.top_k_sampling <= 100):
            raise RAGValidationError("INVALID_TOP_K_SAMPLING", "top_k_sampling must be between 1 and 100.")
        if not (64 <= self.max_output_tokens <= 1024):
            raise RAGValidationError("INVALID_MAX_TOKENS", "max_output_tokens must be between 64 and 1024.")
        if not (1024 <= self.context_length <= 8192):
            raise RAGValidationError(
                "INVALID_CONTEXT_LENGTH",
                "context_length on RTX 4050 6GB must be between 1024 and 8192.",
            )
        if self.max_output_tokens + self.safety_margin_tokens >= self.context_length:
            raise RAGValidationError(
                "CONTEXT_BUDGET_CONFLICT",
                "max_output_tokens plus safety margin cannot exceed context_length.",
            )
        if not (50 <= self.max_query_chars <= MAX_USER_MESSAGE_CHARS):
            raise RAGValidationError("INVALID_QUERY_LIMIT", "max_query_chars out of bounds.")
        return self

