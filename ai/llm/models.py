"""Structured domain dataclasses for Phase 6 LLM metadata, context, streaming & storage."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str
    message_id: Optional[str] = None
    created_at: Optional[str] = None


@dataclass
class LLMModelMetadata:
    model_id: str
    name: str
    tag: str
    digest: Optional[str] = None
    size_bytes: Optional[int] = None
    size_gb: Optional[float] = None
    family: Optional[str] = None
    architecture: Optional[str] = None
    parameter_count: Optional[str] = None
    parameter_count_billions: Optional[float] = None
    quantization_format: Optional[str] = None
    model_context_length: Optional[int] = None
    effective_runtime_context: int = 4096
    capabilities: List[str] = field(default_factory=list)
    license_name: Optional[str] = None
    template_preview: Optional[str] = None
    loaded: bool = False
    placement: str = "unloaded"  # "gpu" | "cpu" | "hybrid" | "unloaded"
    vram_bytes: Optional[int] = None
    ram_bytes: Optional[int] = None
    expires_at: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextBudgetReport:
    context_limit_tokens: int
    reserved_output_tokens: int
    available_prompt_budget_tokens: int
    estimated_prompt_tokens: int
    system_prompt_tokens: int
    latest_user_tokens: int
    kept_message_count: int
    dropped_message_count: int
    dropped_estimated_tokens: int
    truncated: bool
    utilization_ratio: float
    accounting_method: str


@dataclass
class GenerationMetrics:
    model_id: str
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    estimated_prompt_tokens: Optional[int] = None
    estimated_completion_tokens: Optional[int] = None
    token_accounting_source: str = "ollama_runtime_exact"
    total_duration_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    prompt_eval_duration_ms: Optional[float] = None
    eval_duration_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    prompt_tokens_per_sec: Optional[float] = None
    generation_tokens_per_sec: Optional[float] = None
    done_reason: Optional[str] = None
    loaded_on: Optional[str] = None


@dataclass
class GenerationResult:
    run_id: str
    model_id: str
    content: str
    finish_status: str  # "completed" | "cancelled" | "error" | "timeout"
    metrics: GenerationMetrics
    context_report: ContextBudgetReport
    prompt_snapshot: List[Dict[str, str]]
    error_message: Optional[str] = None

