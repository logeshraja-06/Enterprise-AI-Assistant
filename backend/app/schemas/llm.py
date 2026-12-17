"""Pydantic request and response schemas for Phase 6 Local LLM & Conversation APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class GenerationParamsInput(BaseModel):
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1, le=200)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    context_length: int = Field(default=4096, ge=512, le=32768)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    seed: Optional[int] = None
    stop_sequences: List[str] = Field(default_factory=list, max_length=8)
    keep_alive: str = Field(default="5m", max_length=24)


class LLMModelActionRequest(BaseModel):
    model_id: str = Field(default="qwen2.5:3b", min_length=1, max_length=120)
    keep_alive: str = Field(default="5m", max_length=24)
    context_length: int = Field(default=4096, ge=512, le=32768)


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=12000)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    template_id: Optional[str] = Field(default=None, max_length=64)
    manual_context: Optional[str] = Field(default=None, max_length=12000)
    model_id: Optional[str] = Field(default=None, max_length=120)
    params: GenerationParamsInput = Field(default_factory=GenerationParamsInput)


class ChatTurnMessageInput(BaseModel):
    role: str
    content: str = Field(..., min_length=1, max_length=12000)


class LLMChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=12000)
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    history: Optional[List[ChatTurnMessageInput]] = None
    regenerate_message_id: Optional[str] = Field(default=None, max_length=64)
    model_id: Optional[str] = Field(default=None, max_length=120)
    template_id: Optional[str] = Field(default=None, max_length=64)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    manual_context: Optional[str] = Field(default=None, max_length=12000)
    params: GenerationParamsInput = Field(default_factory=GenerationParamsInput)


class ConversationCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=140)
    model_id: str = Field(default="qwen2.5:3b", min_length=1, max_length=120)
    template_id: Optional[str] = Field(default="general_assistant", max_length=64)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    settings: Dict[str, Any] = Field(default_factory=dict)


class ConversationUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=140)
    model_id: Optional[str] = Field(default=None, max_length=120)
    template_id: Optional[str] = Field(default=None, max_length=64)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    settings: Optional[Dict[str, Any]] = None


class LLMBenchmarkRequest(BaseModel):
    model_id: Optional[str] = Field(default=None, max_length=120)
    test_minilm_coexistence: bool = True


class LLMEvaluationRequest(BaseModel):
    model_id: Optional[str] = Field(default=None, max_length=120)
    max_prompts: Optional[int] = Field(default=None, ge=1, le=50)


class QuantizationCalculatorRequest(BaseModel):
    parameters_billions: float = Field(default=3.09, ge=0.1, le=100.0)
    context_length: int = Field(default=4096, ge=512, le=32768)
    num_layers: int = Field(default=36, ge=1, le=128)
    num_kv_heads: int = Field(default=2, ge=1, le=64)
    head_dim: int = Field(default=128, ge=16, le=512)

