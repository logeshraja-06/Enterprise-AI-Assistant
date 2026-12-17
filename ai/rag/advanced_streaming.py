"""Phase 8 SSE streaming orchestration supporting Hybrid RRF, Cross-Encoder, Decomposition, Multi-Hop & Compression."""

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
from ai.rag.advanced_pipeline import prepare_advanced_rag_inputs
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.config import RAGConfig
from ai.rag.models import RAGResponseStatus, RAGResult
from ai.rag.pipeline import _load_active_chunk_hash_map, _persist_rag_conversation_and_trace, _to_rag_generation_params
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline
from ai.retrieval.semantic_search import IndexNotReadyError


def stream_advanced_rag_events(
    question: str,
    config: RAGConfig,
    advanced_retrieval: AdvancedRetrievalPipeline,
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    sqlite_store: Optional[AuthoritativeSQLiteStore] = None,
    conversation_repo: Optional[ConversationRepository] = None,
    rag_repo: Optional[RAGStorageRepository] = None,
    retrieval_mode: str = "hybrid_reranked",
    enable_mmr: bool = False,
    mmr_lambda: float = 0.70,
    enable_decomposition: bool = True,
    enable_multi_hop: bool = True,
    enable_compression: bool = True,
    rerank_device: Optional[str] = None,
    rrf_k: int = 60,
    use_cache: bool = True,
    filters: Optional[Dict[str, Any]] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    conversation_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
    regenerated_from_message_id: Optional[str] = None,
    existing_user_message_id: Optional[str] = None,
    tokenizer_cache_dir: Optional[Path] = None,
    run_id_override: Optional[str] = None,
) -> Iterator[str]:
    """Stream Phase 8 RAG stages, retrieval/reranking trace, provisional deltas & validated result via SSE."""
    config.validate()
    run_id = run_id_override or f"rag8_{uuid.uuid4().hex[:12]}"
    gen_params = _to_rag_generation_params(config)

    try:
        yield format_sse_event("stage", {"run_id": run_id, "stage": "query_processing", "label": "Analyzing & decomposing question"})
        yield format_sse_event("stage", {"run_id": run_id, "stage": "retrieving", "label": f"Executing {retrieval_mode} retrieval"})

        prepared = prepare_advanced_rag_inputs(
            question=question,
            config=config,
            advanced_retrieval=advanced_retrieval,
            retrieval_mode=retrieval_mode,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            enable_decomposition=enable_decomposition,
            enable_multi_hop=enable_multi_hop,
            enable_compression=enable_compression,
            rerank_device=rerank_device,
            filters=filters,
            history_messages=history_messages,
            tokenizer_cache_dir=tokenizer_cache_dir,
            rrf_k=rrf_k,
            use_cache=use_cache,
        )
    except IndexNotReadyError as exc:
        yield format_sse_event("error", {"run_id": run_id, "code": exc.code, "message": exc.message, "stage": "retrieving"})
        return
    except Exception as exc:
        yield format_sse_event("error", {"run_id": run_id, "code": "RAG8_PREPARATION_ERROR", "message": str(exc)})
        return

    latencies = prepared["latencies"]
    t_start = prepared["t_start"]
    qa = prepared["query_analysis"]
    sel = prepared["selection_report"]
    packed = prepared["packed_evidence"]
    messages = prepared["messages"]
    budget = prepared["context_budget"]
    phase8_trace = {
        "mode": retrieval_mode,
        "decomposition": prepared["decomposition"],
        "compression": prepared["compression"],
        "multi_hop_rounds": prepared.get("retrieval_diagnostics", {}).get("hop_rounds", []),
        "subquery_coverage": prepared.get("retrieval_diagnostics", {}).get("subquery_coverage", {}),
        "cache_hit": prepared.get("retrieval_diagnostics", {}).get("cache_hit", False),
    }
    ret_snap = {
        "mode": retrieval_mode,
        "top_k": config.top_k,
        "enable_mmr": enable_mmr,
        "enable_decomposition": enable_decomposition,
        "enable_multi_hop": enable_multi_hop,
        "enable_compression": enable_compression,
        "filters": filters or {},
    }

    yield format_sse_event("stage", {"run_id": run_id, "stage": "selecting_evidence", "label": "Selecting & compressing policy evidence"})
    yield format_sse_event(
        "evidence",
        {
            "run_id": run_id,
            "query_analysis": qa.to_dict(),
            "selection_report": sel.to_dict(),
            "context_budget": budget.to_dict() if budget else None,
            "phase8_trace": phase8_trace,
        },
    )

    if prepared["short_circuit_status"] is not None or not packed:
        st_val = prepared["short_circuit_status"] or RAGResponseStatus.INSUFFICIENT_EVIDENCE
        ans_val = prepared["short_circuit_answer"] or STANDARD_INSUFFICIENT_MESSAGE
        latencies["end_to_end_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        res = RAGResult(
            run_id=run_id,
            status=st_val,
            answer=ans_val,
            verified=True,
            query_analysis=qa,
            selection_report=sel,
            context_budget=budget,
            citations=[],
            validation=None,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=ret_snap,
            generation_params_snapshot=gen_params.to_ollama_options(),
            prompt_messages_preview=messages,
            latency_breakdown_ms=latencies,
        )
        _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed",
        )
        payload = res.to_dict()
        payload["phase8_trace"] = phase8_trace
        yield format_sse_event("delta", {"run_id": run_id, "text": ans_val, "provisional": False})
        yield format_sse_event("completed", payload)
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
        yield format_sse_event("stage", {"run_id": run_id, "stage": "generating", "label": "Generating grounded response via Qwen2.5"})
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
                    latencies["ttft_ms"] = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
                chunks_accum.append(delta_txt)
                yield format_sse_event("delta", {"run_id": run_id, "text": delta_txt, "provisional": True})
            if chunk.get("done"):
                final_done_obj = chunk

        latencies["generation_ms"] = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
        if final_done_obj is not None and budget is not None:
            budget.runtime_prompt_eval_count = final_done_obj.get("prompt_eval_count")
            budget.runtime_eval_count = final_done_obj.get("eval_count")
            prefill_ms = ns_to_ms(final_done_obj.get("prompt_eval_duration"))
            if prefill_ms is not None:
                latencies["prompt_prefill_ms"] = round(float(prefill_ms), 2)

        raw_answer = "".join(chunks_accum)
        yield format_sse_event("stage", {"run_id": run_id, "stage": "validating", "label": "Verifying citations, polarity & numbers"})

        t_val = time.perf_counter()
        active_hashes = _load_active_chunk_hash_map(sqlite_store, packed)
        validation, citations = validate_generated_answer(
            answer_text=raw_answer,
            user_question=qa.normalized_query,
            supplied_evidence=packed,
            active_chunk_hashes=active_hashes,
        )
        latencies["validation_ms"] = round((time.perf_counter() - t_val) * 1000.0, 2)

        final_status, final_answer, verified = resolve_final_status_and_message(raw_answer, sel, validation)
        latencies["end_to_end_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        res = RAGResult(
            run_id=run_id,
            status=final_status,
            answer=final_answer,
            verified=verified,
            query_analysis=qa,
            selection_report=sel,
            context_budget=budget,
            citations=citations,
            validation=validation,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=ret_snap,
            generation_params_snapshot=gen_params.to_ollama_options(),
            prompt_messages_preview=messages,
            latency_breakdown_ms=latencies,
        )
        _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed",
        )
        payload = res.to_dict()
        payload["phase8_trace"] = phase8_trace
        yield format_sse_event("completed", payload)

    except LLMProviderError as exc:
        partial_text = "".join(chunks_accum)
        latencies["end_to_end_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        is_cancel = exc.code == "GENERATION_CANCELLED" or cancel_event.is_set()
        st_enum = RAGResponseStatus.CANCELLED if is_cancel else RAGResponseStatus.RUNTIME_UNAVAILABLE
        final_txt = partial_text if (is_cancel and partial_text) else (
            "Response stopped cleanly." if is_cancel else f"Runtime unavailable: {exc.message}"
        )
        res = RAGResult(
            run_id=run_id,
            status=st_enum,
            answer=final_txt,
            verified=False,
            query_analysis=qa,
            selection_report=sel,
            context_budget=budget,
            citations=[],
            validation=None,
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            retrieval_config_snapshot=ret_snap,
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

