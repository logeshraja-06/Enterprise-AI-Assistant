"""Configuration, defaults, and parameter validation for Phase 6 Local LLM Inference."""

from dataclasses import dataclass, field
from typing import List, Optional
from urllib.parse import urlparse

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_MODEL = "qwen2.5:3b"
DEFAULT_KEEP_ALIVE = "5m"
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K_SAMPLING = 40
DEFAULT_REPEAT_PENALTY = 1.1

MAX_USER_MESSAGE_CHARS = 12000
MAX_SYSTEM_PROMPT_CHARS = 4000
MAX_CONVERSATION_TITLE_CHARS = 140
MAX_CONCURRENT_GENERATIONS = 1  # Protects 6GB RTX 4050 VRAM from concurrent OOM


class LLMValidationError(Exception):
    """Structured error raised on invalid LLM parameters, URLs, or context budgets."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_localhost_url(url: str) -> str:
    """Enforce strictly local loopback binding for Phase 6 zero-cost private LLM inference."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise LLMValidationError(
            "INVALID_PROVIDER_URL",
            "Ollama URL must use http:// or https:// on localhost.",
            400,
        )
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise LLMValidationError(
            "EXTERNAL_PROVIDER_BLOCKED",
            f"Host '{parsed.hostname}' is blocked in Phase 6; only localhost/127.0.0.1 Ollama is permitted.",
            400,
        )
    return cleaned


@dataclass(frozen=True)
class GenerationParameters:
    """Validated LLM sampling and decoding controls."""

    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K_SAMPLING
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    context_length: int = DEFAULT_CONTEXT_LENGTH
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY
    seed: Optional[int] = None
    stop_sequences: List[str] = field(default_factory=list)
    keep_alive: str = DEFAULT_KEEP_ALIVE

    def validate(self) -> "GenerationParameters":
        if not (0.0 <= self.temperature <= 2.0):
            raise LLMValidationError("INVALID_TEMPERATURE", "temperature must be between 0.0 and 2.0.")
        if not (0.0 < self.top_p <= 1.0):
            raise LLMValidationError("INVALID_TOP_P", "top_p must be in (0.0, 1.0].")
        if not (1 <= self.top_k <= 200):
            raise LLMValidationError("INVALID_TOP_K", "top_k sampling must be between 1 and 200.")
        if not (16 <= self.max_tokens <= 4096):
            raise LLMValidationError("INVALID_MAX_TOKENS", "max_tokens must be between 16 and 4096.")
        if not (512 <= self.context_length <= 32768):
            raise LLMValidationError("INVALID_CONTEXT_LENGTH", "context_length must be between 512 and 32768.")
        if self.max_tokens >= self.context_length:
            raise LLMValidationError(
                "MAX_TOKENS_EXCEEDS_CONTEXT",
                f"max_tokens ({self.max_tokens}) must be smaller than context_length ({self.context_length}).",
            )
        if not (0.5 <= self.repeat_penalty <= 2.0):
            raise LLMValidationError("INVALID_REPEAT_PENALTY", "repeat_penalty must be between 0.5 and 2.0.")
        if len(self.stop_sequences) > 8:
            raise LLMValidationError("TOO_MANY_STOP_SEQUENCES", "At most 8 stop sequences are allowed.")
        return self

    def to_ollama_options(self) -> dict:
        opts = {
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "num_predict": int(self.max_tokens),
            "num_ctx": int(self.context_length),
            "repeat_penalty": float(self.repeat_penalty),
        }
        if self.seed is not None:
            opts["seed"] = int(self.seed)
        if self.stop_sequences:
            opts["stop"] = [s for s in self.stop_sequences if s]
        return opts


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for local Ollama LLM orchestration."""

    provider_name: str = "ollama"
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    default_model: str = DEFAULT_LLM_MODEL
    request_timeout_seconds: float = 120.0
    max_concurrent_generations: int = MAX_CONCURRENT_GENERATIONS
    default_keep_alive: str = DEFAULT_KEEP_ALIVE

    def validate(self) -> "LLMConfig":
        validate_localhost_url(self.base_url)
        return self

