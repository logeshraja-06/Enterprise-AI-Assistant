"""SSE-compatible NDJSON/event-stream LLM streaming coordinator with cancellation & TTFT."""

from dataclasses import asdict
import json
import time
from typing import Any, Dict, Iterator, List, Optional
import uuid

from ai.llm.config import GenerationParameters, LLMConfig
from ai.llm.conversation import ConversationRepository
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import compute_tok_per_sec, ns_to_ms
from ai.llm.prompt_builder import build_chat_prompt_payload
from ai.llm.provider import BaseLLMProvider, LLMProviderError


def format_sse_event(event_type: str, data: Dict[str, Any]) -> str:
    """Format a documented Server-Sent Event frame with JSON payload."""
    payload = {"event": event_type, **data}
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def stream_chat_events(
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
) -> Iterator[str]:
    """
    Yield Server-Sent Events (`started`, `delta`, `metrics`, `done`, `cancelled`, `error`)
    measuring real Time to First Token (TTFT), persisting interrupted text cleanly on cancel,
    and guaranteeing lock release on error or client disconnect.
    """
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
    started_perf = time.perf_counter()
    first_token_ms: Optional[float] = None
    accumulated_chunks: List[str] = []
    final_metrics: Dict[str, Any] = {}
    persisted = False

    def _persist(finish_status: str, error_msg: Optional[str] = None) -> Optional[str]:
        nonlocal persisted
        if persisted or conversation_repo is None:
            return None
        persisted = True
        full_text = "".join(accumulated_chunks)
        saved_msg_id = None
        if conversation_id and (full_text or finish_status != "error"):
            saved = conversation_repo.append_message(
                conversation_id=conversation_id,
                role="assistant",
                content=full_text if full_text else f"[{finish_status}: {error_msg or 'No output generated'}]",
                model_id=target_model,
                parent_message_id=parent_message_id,
                regenerated_from_message_id=regenerated_from_message_id,
                run_id=run_id,
                completion_status=finish_status,
                error_message=error_msg,
            )
            saved_msg_id = saved["message_id"]

        conversation_repo.record_generation_run(
            {
                "run_id": run_id,
                "conversation_id": conversation_id,
                "message_id": saved_msg_id,
                "model_id": target_model,
                "provider": provider.provider_name,
                "stream_mode": True,
                "settings_snapshot": validated_params.to_ollama_options(),
                "context_report": asdict(ctx_report),
                "prompt_eval_count": final_metrics.get("prompt_eval_count"),
                "eval_count": final_metrics.get("eval_count"),
                "estimated_prompt_tokens": ctx_report.estimated_prompt_tokens,
                "time_to_first_token_ms": first_token_ms,
                "total_duration_ms": final_metrics.get("total_duration_ms")
                or round((time.perf_counter() - started_perf) * 1000, 3),
                "load_duration_ms": final_metrics.get("load_duration_ms"),
                "prompt_eval_duration_ms": final_metrics.get("prompt_eval_duration_ms"),
                "eval_duration_ms": final_metrics.get("eval_duration_ms"),
                "prompt_tokens_per_sec": final_metrics.get("prompt_tokens_per_sec"),
                "generation_tokens_per_sec": final_metrics.get("generation_tokens_per_sec"),
                "finish_status": finish_status,
                "error_message": error_msg,
            }
        )
        return saved_msg_id

    try:
        yield format_sse_event(
            "started",
            {
                "run_id": run_id,
                "model_id": target_model,
                "conversation_id": conversation_id,
                "context_report": asdict(ctx_report),
            },
        )

        for chunk in provider.stream_chat(
            model_id=target_model,
            messages=messages,
            params=validated_params,
            cancel_event=cancel_ev,
        ):
            if cancel_ev.is_set():
                msg_id = _persist("cancelled", "Generation stopped by user.")
                yield format_sse_event(
                    "cancelled",
                    {
                        "run_id": run_id,
                        "message_id": msg_id,
                        "partial_length": len("".join(accumulated_chunks)),
                        "time_to_first_token_ms": first_token_ms,
                    },
                )
                return

            delta_text = (chunk.get("message") or {}).get("content", "")
            if delta_text:
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - started_perf) * 1000, 3)
                accumulated_chunks.append(delta_text)
                yield format_sse_event("delta", {"run_id": run_id, "text": delta_text})

            if chunk.get("done"):
                final_metrics = {
                    "prompt_eval_count": chunk.get("prompt_eval_count"),
                    "eval_count": chunk.get("eval_count"),
                    "total_duration_ms": ns_to_ms(chunk.get("total_duration")),
                    "load_duration_ms": ns_to_ms(chunk.get("load_duration")),
                    "prompt_eval_duration_ms": ns_to_ms(chunk.get("prompt_eval_duration")),
                    "eval_duration_ms": ns_to_ms(chunk.get("eval_duration")),
                    "time_to_first_token_ms": first_token_ms,
                    "prompt_tokens_per_sec": compute_tok_per_sec(
                        chunk.get("prompt_eval_count"), chunk.get("prompt_eval_duration")
                    ),
                    "generation_tokens_per_sec": compute_tok_per_sec(
                        chunk.get("eval_count"), chunk.get("eval_duration")
                    ),
                    "done_reason": chunk.get("done_reason"),
                }

        if cancel_ev.is_set():
            msg_id = _persist("cancelled", "Generation stopped by user.")
            yield format_sse_event("cancelled", {"run_id": run_id, "message_id": msg_id})
            return

        msg_id = _persist("completed")
        yield format_sse_event(
            "metrics",
            {
                "run_id": run_id,
                "model_id": target_model,
                "metrics": final_metrics,
                "context_report": asdict(ctx_report),
            },
        )
        yield format_sse_event(
            "done",
            {
                "run_id": run_id,
                "conversation_id": conversation_id,
                "message_id": msg_id,
                "finish_status": "completed",
            },
        )
    except GeneratorExit:
        # Triggered if HTTP client closed connection (AbortController / tab closed)
        cancel_ev.set()
        _persist("cancelled", "Client disconnected mid-stream.")
        raise
    except LLMProviderError as exc:
        _persist("error", exc.message)
        yield format_sse_event(
            "error",
            {"run_id": run_id, "code": exc.code, "message": exc.message},
        )
    except Exception as exc:
        _persist("error", str(exc))
        yield format_sse_event(
            "error",
            {"run_id": run_id, "code": "STREAM_INTERNAL_ERROR", "message": str(exc)},
        )
    finally:
        registry.release_run(run_id)

