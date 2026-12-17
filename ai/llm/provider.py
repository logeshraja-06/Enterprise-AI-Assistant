"""Provider-agnostic LLM interface enabling future pluggable runtimes while implementing Ollama in Phase 6."""

from abc import ABC, abstractmethod
import threading
from typing import Any, Dict, Iterator, List, Optional

from ai.llm.config import GenerationParameters
from ai.llm.models import LLMModelMetadata


class LLMProviderError(Exception):
    """Structured runtime/connectivity error raised by LLM providers."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 503,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class BaseLLMProvider(ABC):
    """Abstract interface for generative LLM backends."""

    provider_name: str = "base"

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Verify runtime connectivity, version, and local binding."""

    @abstractmethod
    def list_models(self) -> List[LLMModelMetadata]:
        """List locally installed models."""

    @abstractmethod
    def show_model(self, model_id: str) -> LLMModelMetadata:
        """Inspect architecture, parameters, quantization, and license of an installed model."""

    @abstractmethod
    def list_running_models(self) -> List[Dict[str, Any]]:
        """Inspect currently resident models, VRAM/RAM usage, and CPU/GPU placement."""

    @abstractmethod
    def load_model(
        self,
        model_id: str,
        keep_alive: str = "5m",
        num_ctx: int = 4096,
    ) -> Dict[str, Any]:
        """Warm/load model weights into runtime memory cleanly."""

    @abstractmethod
    def unload_model(self, model_id: str) -> Dict[str, Any]:
        """Explicitly unload model weights (`keep_alive=0`) to release VRAM/RAM."""

    @abstractmethod
    def chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Execute non-streaming structured chat completion."""

    @abstractmethod
    def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield parsed NDJSON delta and final metrics chunks from streaming chat API."""

    @abstractmethod
    def generate(
        self,
        model_id: str,
        prompt: str,
        system: Optional[str],
        params: GenerationParameters,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Execute raw single-prompt completion."""

