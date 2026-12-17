"""SSE streaming orchestration for RAG with provisional streaming & post-generation verification."""

from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional
import uuid

from ai.llm.conversation import ConversationRepository
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import ns_to_ms
from ai.llm.provider import BaseLLMProvider, LLMProviderError
from ai.llm.streaming import format_sse_event
from ai.rag.abstention import STANDARD_INSUFFICIENT_MESSAGE, resolve_final_status_and_message
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.config import RAGConfig
from ai.rag.models import RAGResponseStatus, RAGResult
from ai.rag.pipeline import (
    _load_active_chunk_hash_map,
    _persist_rag_conversation_and_trace,
    _to_rag_generation_params,
    prepare_rag_pipeline_inputs,
)
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.semantic_search import IndexNotReadyError, SemanticSearchPipeline


def stream_rag_events(
    question: str,
    config: RAGConfig,
    semantic_pipeline: SemanticSearchPipeline,
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    sqlite_store: Optional[AuthoritativeSQLiteStore] = None,
    conversation_repo: Optional[ConversationRepository] = None,
    rag_repo: Optional[RAGStorageRepository] = None,
    filters: Optional[Dict[str, Any]] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    conversation_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
    regenerated_from_message_id: Optional[str] = None,
    existing_user_message_id: Optional[str] = None,
    tokenizer_cache_dir: Optional[Path] = None,
    run_id_override: Optional[str] = None,
) -> Iterator[str]:
    """
    Yield Server-Sent Events across full RAG execution:
      stage -> evidence -> delta (provisional) -> stage(validating) -> completed / cancelled / error.
    """
    config.validate()
    run_id = run_id_override or f"rag_{uuid.uuid4().hex[:12]}"
    gen_params = _to_rag_generation_params(config)

    try:
        yield format_sse_event("stage", {"run_id": run_id, "stage": "query_processing", "label": "Validating & analyzing question"})
        yield format_sse_event("stage", {"run_id": run_id, "stage": "retrieving", "label": "Searching Nexora ChromaDB & SQLite"})

        prepared = prepare_rag_pipeline_inputs(
            question=question,
            config=config,
            semantic_pipeline=semantic_pipeline,
            sqlite_store=sqlite_store,
            filters=filters,
            history_messages=history_messages,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
    except IndexNotReadyError as exc:
        yield format_sse_event("error", {"run_id": run_id, "code": exc.code, "message": exc.message, "stage": "retrieving"})
        return
    except Exception as exc:
        yield format_sse_event("error", {"run_id": run_id, "code": "RAG_PREPARATION_ERROR", "message": str(exc)})
        return

    latencies = prepared["latencies"]
    t_start = prepared["t_start"]
    query_analysis = prepared["query_analysis"]
    selection_report = prepared["selection_report"]
    packed_evidence = prepared["packed_evidence"]
    messages = prepared["messages"]
    budget = prepared["context_budget"]
    retrieval_snapshot = prepared["retrieval_raw"].get("retrieval_config", {"top_k": config.top_k, "filters": filters or {}})

    yield format_sse_event("stage", {"run_id": run_id, "stage": "selecting_evidence", "label": "Assessing evidence support & answerability"})
    yield format_sse_event("stage", {"run_id": run_id, "stage": "building_context", "label": "Packing bounded prompt context"})
    yield format_sse_event(
        "evidence",
        {
            "run_id": run_id,
            "query_analysis": query_analysis.to_dict(),
            "selection_report": selection_report.to_dict(),
            "context_budget": budget.to_dict() if budget else None,
        },
    )

    # Short-circuit clarification / empty evidence cleanly
    if prepared["short_circuit_status"] is not None or not packed_evidence:
        status_val = prepared["short_circuit_status"] or RAGResponseStatus.INSUFFICIENT_EVIDENCE
        answer_val = prepared["short_circuit_answer"] or STANDARD_INSUFFICIENT_MESSAGE
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0
        res = RAGResult(
            run_id=run_id,
            status=status_val,
            answer=answer_val,
            verified=True,
            query_analysis=query_analysis,
            selection_report=selection_report,
            context_budget=budget,
            citations=[],
            validation=None,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=retrieval_snapshot,
            generation_params_snapshot=gen_params.to_ollama_options(),
            prompt_messages_preview=messages,
            latency_breakdown_ms=latencies,
        )
        _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed"
        )
        yield format_sse_event("delta", {"run_id": run_id, "text": answer_val, "provisional": False})
        yield format_sse_event("completed", res.to_dict())
        return

    try:
        cancel_event = registry.acquire_run(run_id)
    except LLMProviderError as exc:
        yield format_sse_event("error", {"run_id": run_id, "code": exc.code, "message": exc.message})
        return

    chunks_accum: List[str] = []
    final_done_obj: Optional[Dict[str, Any]] = None
    first_token_captured = False
    t_gen_start = time.perf_counter()

    try:
        yield format_sse_event("stage", {"run_id": run_id, "stage": "generating", "label": "Generating provisional answer via Qwen2.5"})

        for chunk in provider.stream_chat(
            model_id=config.model_id,
            messages=messages,
            params=gen_params,
            cancel_event=cancel_event,
        ):
            if cancel_event.is_set():
                raise LLMProviderError("GENERATION_CANCELLED", "Cancelled by user.", status_code=499)
            delta_txt = (chunk.get("message") or {}).get("content", "")
            if delta_txt:
                if not first_token_captured:
                    first_token_captured = True
                    latencies["ttft_ms"] = (time.perf_counter() - t_gen_start) * 1000.0
                chunks_accum.append(delta_txt)
                yield format_sse_event(
                    "delta",
                    {"run_id": run_id, "text": delta_txt, "provisional": True},
                )
            if chunk.get("done"):
                final_done_obj = chunk

        latencies["generation_ms"] = (time.perf_counter() - t_gen_start) * 1000.0
        if final_done_obj is not None and budget is not None:
            budget.runtime_prompt_eval_count = final_done_obj.get("prompt_eval_count")
            budget.runtime_eval_count = final_done_obj.get("eval_count")
            prefill_ms = ns_to_ms(final_done_obj.get("prompt_eval_duration"))
            if prefill_ms is not None:
                latencies["prompt_prefill_ms"] = float(prefill_ms)

        raw_answer = "".join(chunks_accum)
        yield format_sse_event("stage", {"run_id": run_id, "stage": "validating", "label": "Verifying citations & numeric claims"})

        t_val = time.perf_counter()
        active_hashes = _load_active_chunk_hash_map(sqlite_store, packed_evidence)
        validation, citations = validate_generated_answer(
            answer_text=raw_answer,
            user_question=query_analysis.normalized_query,
            supplied_evidence=packed_evidence,
            active_chunk_hashes=active_hashes,
        )
        latencies["validation_ms"] = (time.perf_counter() - t_val) * 1000.0

        final_status, final_answer, verified = resolve_final_status_and_message(
            raw_answer=raw_answer,
            selection_report=selection_report,
            validation=validation,
        )
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0

        res = RAGResult(
            run_id=run_id,
            status=final_status,
            answer=final_answer,
            verified=verified,
            query_analysis=query_analysis,
            selection_report=selection_report,
            context_budget=budget,
            citations=citations,
            validation=validation,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=retrieval_snapshot,
            generation_params_snapshot=gen_params.to_ollama_options(),
            prompt_messages_preview=messages,
            latency_breakdown_ms=latencies,
        )
        _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed"
        )
        yield format_sse_event("completed", res.to_dict())

    except LLMProviderError as exc:
        partial_text = "".join(chunks_accum)
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0
        is_cancel = exc.code == "GENERATION_CANCELLED" or cancel_event.is_set()
        status_enum = RAGResponseStatus.CANCELLED if is_cancel else RAGResponseStatus.RUNTIME_UNAVAILABLE
        final_text = partial_text if (is_cancel and partial_text) else (
            "Response stopped cleanly." if is_cancel else f"Runtime unavailable: {exc.message}"
        )
        res = RAGResult(
            run_id=run_id,
            status=status_enum,
            answer=final_text,
            verified=False,
            query_analysis=query_analysis,
            selection_report=selection_report,
            context_budget=budget,
            citations=[],
            validation=None,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=retrieval_snapshot,
            generation_params_snapshot=gen_params.to_ollama_options(),
            prompt_messages_preview=messages,
            latency_breakdown_ms=latencies,
            error_code=exc.code,
            error_message=exc.message,
        )
        _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id,
            "cancelled" if is_cancel else "error",
        )
        if is_cancel:
            yield format_sse_event("cancelled", res.to_dict())
        else:
            yield format_sse_event("error", {"run_id": run_id, "code": exc.code, "message": exc.message, "stage": "generating"})
    finally:
        registry.release_run(run_id)

