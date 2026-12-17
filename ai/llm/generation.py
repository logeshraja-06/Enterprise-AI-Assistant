"""Bounded-concurrency LLM generation coordinator, active-run registry & non-streaming service."""

from dataclasses import asdict
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from ai.llm.config import GenerationParameters, LLMConfig
from ai.llm.conversation import ConversationRepository
from ai.llm.models import GenerationMetrics, GenerationResult
from ai.llm.prompt_builder import build_chat_prompt_payload
from ai.llm.provider import BaseLLMProvider, LLMProviderError


class ActiveGenerationRegistry:
    """
    Protects 6GB RTX 4050 VRAM with a concurrency semaphore and tracks active run_id
    cancellation events cleanly across both blocking and streaming endpoints.
    """

    def __init__(self, max_concurrent: int = 1) -> None:
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent))
        self._lock = threading.Lock()
        self._active_runs: Dict[str, threading.Event] = {}

    def acquire_run(self, run_id: str) -> threading.Event:
        acquired = self._semaphore.acquire(blocking=False)
        if not acquired:
            raise LLMProviderError(
                "LLM_BUSY",
                "Local LLM runtime is currently busy serving another generation request (concurrency limit=1 to protect 6GB VRAM).",
                status_code=429,
            )
        cancel_ev = threading.Event()
        with self._lock:
            self._active_runs[run_id] = cancel_ev
        return cancel_ev

    def release_run(self, run_id: str) -> None:
        with self._lock:
            self._active_runs.pop(run_id, None)
        try:
            self._semaphore.release()
        except ValueError:
            pass

    def cancel_run(self, run_id: str) -> bool:
        with self._lock:
            ev = self._active_runs.get(run_id)
            if ev is None:
                return False
            ev.set()
            return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "busy": len(self._active_runs) > 0,
                "active_run_ids": list(self._active_runs.keys()),
            }


def execute_non_streaming_chat(
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    config: LLMConfig,
    user_message: str,
    model_id: Optional[str] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    template_id: Optional[str] = None,
    system_prompt: Optional[str] = None,
    manual_context: Optional[str] = None,
    params: Optional[GenerationParameters] = None,
    conversation_repo: Optional[ConversationRepository] = None,
    conversation_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
    regenerated_from_message_id: Optional[str] = None,
) -> GenerationResult:
    cfg = config.validate()
    target_model = (model_id or cfg.default_model).strip()
    validated_params = (params or GenerationParameters()).validate()

    messages, ctx_report = build_chat_prompt_payload(
        user_message=user_message,
        history_messages=history_messages,
        template_id=template_id,
        system_prompt=system_prompt,
        manual_context=manual_context,
        params=validated_params,
    )

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    cancel_ev = registry.acquire_run(run_id)
    started = time.perf_counter()

    try:
        raw = provider.chat(
            model_id=target_model,
            messages=messages,
            params=validated_params,
            cancel_event=cancel_ev,
        )
        total_wall_ms = round((time.perf_counter() - started) * 1000, 3)

        metrics = GenerationMetrics(
            model_id=target_model,
            prompt_eval_count=raw.get("prompt_eval_count"),
            eval_count=raw.get("eval_count"),
            estimated_prompt_tokens=ctx_report.estimated_prompt_tokens,
            token_accounting_source=(
                "ollama_runtime_exact"
                if raw.get("prompt_eval_count") is not None
                else ctx_report.accounting_method
            ),
            total_duration_ms=raw.get("total_duration_ms") or total_wall_ms,
            load_duration_ms=raw.get("load_duration_ms"),
            prompt_eval_duration_ms=raw.get("prompt_eval_duration_ms"),
            eval_duration_ms=raw.get("eval_duration_ms"),
            time_to_first_token_ms=None,
            prompt_tokens_per_sec=raw.get("prompt_tokens_per_sec"),
            generation_tokens_per_sec=raw.get("generation_tokens_per_sec"),
            done_reason=raw.get("done_reason"),
        )
        result = GenerationResult(
            run_id=run_id,
            model_id=target_model,
            content=raw["content"],
            finish_status="completed",
            metrics=metrics,
            context_report=ctx_report,
            prompt_snapshot=messages,
        )
        if conversation_repo is not None:
            msg_id = None
            if conversation_id:
                saved = conversation_repo.append_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=result.content,
                    model_id=target_model,
                    parent_message_id=parent_message_id,
                    regenerated_from_message_id=regenerated_from_message_id,
                    run_id=run_id,
                    completion_status="completed",
                )
                msg_id = saved["message_id"]
            conversation_repo.record_generation_run(
                {
                    "run_id": run_id,
                    "conversation_id": conversation_id,
                    "message_id": msg_id,
                    "model_id": target_model,
                    "provider": provider.provider_name,
                    "stream_mode": False,
                    "settings_snapshot": validated_params.to_ollama_options(),
                    "context_report": asdict(ctx_report),
                    "prompt_eval_count": metrics.prompt_eval_count,
                    "eval_count": metrics.eval_count,
                    "estimated_prompt_tokens": ctx_report.estimated_prompt_tokens,
                    "total_duration_ms": metrics.total_duration_ms,
                    "load_duration_ms": metrics.load_duration_ms,
                    "prompt_eval_duration_ms": metrics.prompt_eval_duration_ms,
                    "eval_duration_ms": metrics.eval_duration_ms,
                    "prompt_tokens_per_sec": metrics.prompt_tokens_per_sec,
                    "generation_tokens_per_sec": metrics.generation_tokens_per_sec,
                    "finish_status": "completed",
                }
            )
        return result
    except Exception as exc:
        if conversation_repo is not None:
            conversation_repo.record_generation_run(
                {
                    "run_id": run_id,
                    "conversation_id": conversation_id,
                    "model_id": target_model,
                    "provider": provider.provider_name,
                    "stream_mode": False,
                    "settings_snapshot": validated_params.to_ollama_options(),
                    "context_report": asdict(ctx_report),
                    "finish_status": "cancelled" if cancel_ev.is_set() else "error",
                    "error_message": str(exc)[:400],
                }
            )
        raise
    finally:
        registry.release_run(run_id)

