"""End-to-end synchronous Nexora RAG orchestration connecting Phases 2-6."""

from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from ai.llm.config import GenerationParameters
from ai.llm.conversation import ConversationRepository
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider, LLMProviderError
from ai.rag.abstention import STANDARD_INSUFFICIENT_MESSAGE, resolve_final_status_and_message
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.config import RAGConfig
from ai.rag.context_builder import assemble_evidence_context
from ai.rag.conversation_context import process_conversational_query
from ai.rag.evidence_selector import select_and_assess_evidence
from ai.rag.models import (
    EvidenceSelectionReport,
    RAGResponseStatus,
    RAGResult,
)
from ai.rag.prompt_builder import build_rag_system_prompt
from ai.rag.retriever import IndexNotReadyError, retrieve_policy_evidence
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.semantic_search import SemanticSearchPipeline


def _to_rag_generation_params(config: RAGConfig) -> GenerationParameters:
    return GenerationParameters(
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k_sampling,
        max_tokens=config.max_output_tokens,
        context_length=config.context_length,
        repeat_penalty=config.repeat_penalty,
    ).validate()


def _load_active_chunk_hash_map(sqlite_store: Optional[AuthoritativeSQLiteStore], evidence_items) -> Optional[Dict[str, str]]:
    if sqlite_store is None or not evidence_items:
        return None
    try:
        with sqlite_store._connect() as conn:
            cids = [e.chunk_id for e in evidence_items]
            placeholders = ",".join("?" for _ in cids)
            rows = conn.execute(
                f"SELECT chunk_id, chunk_content_hash FROM document_chunks "
                f"WHERE is_active = 1 AND is_stale = 0 AND chunk_id IN ({placeholders})",
                cids,
            ).fetchall()
            return {r["chunk_id"]: r["chunk_content_hash"] for r in rows}
    except Exception:
        return None


def _persist_rag_conversation_and_trace(
    result: RAGResult,
    conversation_repo: Optional[ConversationRepository],
    rag_repo: Optional[RAGStorageRepository],
    conversation_id: Optional[str],
    parent_message_id: Optional[str],
    regenerated_from_message_id: Optional[str],
    existing_user_message_id: Optional[str],
    completion_status: str,
) -> RAGResult:
    if conversation_repo is not None and conversation_id:
        user_msg_id = existing_user_message_id
        if not user_msg_id:
            u_msg = conversation_repo.append_message(
                conversation_id=conversation_id,
                role="user",
                content=result.query_analysis.original_query,
                model_id=result.model_id,
                completion_status="completed",
            )
            user_msg_id = u_msg["message_id"]
        a_msg = conversation_repo.append_message(
            conversation_id=conversation_id,
            role="assistant",
            content=result.answer,
            model_id=result.model_id,
            parent_message_id=parent_message_id or user_msg_id,
            regenerated_from_message_id=regenerated_from_message_id,
            run_id=result.run_id,
            completion_status=completion_status,
            error_message=result.error_message,
        )
        result.conversation_id = conversation_id
        result.user_message_id = user_msg_id
        result.assistant_message_id = a_msg["message_id"]

    if rag_repo is not None:
        rag_repo.save_run(result)
    return result


def prepare_rag_pipeline_inputs(
    question: str,
    config: RAGConfig,
    semantic_pipeline: SemanticSearchPipeline,
    sqlite_store: Optional[AuthoritativeSQLiteStore] = None,
    filters: Optional[Dict[str, Any]] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    tokenizer_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 1–4 of the RAG pipeline (Query Processing -> Semantic Retrieval ->
    Evidence Selection -> Context & Grounded Prompt Assembly) shared by both sync, preview, and SSE paths.
    """
    latencies: Dict[str, float] = {}
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    query_analysis = process_conversational_query(
        raw_query=question,
        history_messages=history_messages,
        max_chars=config.max_query_chars,
        allow_rewrite=config.allow_conversational_rewrite,
    )
    latencies["query_processing_ms"] = (time.perf_counter() - t0) * 1000.0

    # Immediate standalone pronoun clarification without cluttering vector search
    if query_analysis.is_ambiguous_reference and query_analysis.clarification_prompt:
        empty_sel = EvidenceSelectionReport(
            retrieved_count=0,
            selected_evidence=[],
            rejected_evidence=[],
            answerability_assessment="ambiguous",
            decision_reason="Underspecified standalone query with missing policy reference.",
            clarification_needed=True,
            clarification_question=query_analysis.clarification_prompt,
        )
        return {
            "short_circuit_status": RAGResponseStatus.CLARIFICATION_REQUIRED,
            "short_circuit_answer": query_analysis.clarification_prompt,
            "query_analysis": query_analysis,
            "selection_report": empty_sel,
            "packed_evidence": [],
            "messages": [],
            "evidence_context_text": "",
            "context_budget": None,
            "latencies": latencies,
            "t_start": t_start,
            "retrieval_raw": {},
        }

    # Stage 2: Phase 5 MiniLM + ChromaDB Retrieval
    t_ret = time.perf_counter()
    retrieval_raw = retrieve_policy_evidence(
        retrieval_query=query_analysis.retrieval_query,
        semantic_pipeline=semantic_pipeline,
        top_k=config.top_k,
        filters=filters,
        similarity_threshold=config.similarity_threshold,
    )
    latencies["retrieval_end_to_end_ms"] = (time.perf_counter() - t_ret) * 1000.0
    for k, v in retrieval_raw.get("latency_ms", {}).items():
        latencies[f"retrieval_{k}"] = float(v)
    query_analysis.query_token_count_minilm = int(retrieval_raw.get("query_meta", {}).get("token_count", 0))

    # Stage 3: Transparent Evidence Selection
    t_sel = time.perf_counter()
    selection_report = select_and_assess_evidence(
        query_analysis=query_analysis,
        raw_items=retrieval_raw["evidence_items"],
    )
    latencies["evidence_selection_ms"] = (time.perf_counter() - t_sel) * 1000.0

    # Stage 4: Context Assembly & Prompt Building
    t_ctx = time.perf_counter()
    system_prompt = build_rag_system_prompt(selection_report, query_analysis)
    packed_evidence, messages, evidence_text, budget = assemble_evidence_context(
        system_prompt=system_prompt,
        user_question=query_analysis.normalized_query,
        selected_evidence=selection_report.selected_evidence,
        history_messages=history_messages,
        context_length=config.context_length,
        reserved_output_tokens=config.max_output_tokens,
        safety_margin_tokens=config.safety_margin_tokens,
        max_history_turns=config.max_history_turns,
        tokenizer_cache_dir=tokenizer_cache_dir,
    )
    selection_report.selected_evidence = packed_evidence
    latencies["context_assembly_ms"] = (time.perf_counter() - t_ctx) * 1000.0

    return {
        "short_circuit_status": None,
        "short_circuit_answer": None,
        "query_analysis": query_analysis,
        "selection_report": selection_report,
        "packed_evidence": packed_evidence,
        "messages": messages,
        "evidence_context_text": evidence_text,
        "context_budget": budget,
        "latencies": latencies,
        "t_start": t_start,
        "retrieval_raw": retrieval_raw,
    }


def execute_rag_query(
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
) -> RAGResult:
    """Execute complete synchronous Phase 7 RAG pipeline."""
    config.validate()
    run_id = run_id_override or f"rag_{uuid.uuid4().hex[:12]}"
    gen_params = _to_rag_generation_params(config)

    prepared = prepare_rag_pipeline_inputs(
        question=question,
        config=config,
        semantic_pipeline=semantic_pipeline,
        sqlite_store=sqlite_store,
        filters=filters,
        history_messages=history_messages,
        tokenizer_cache_dir=tokenizer_cache_dir,
    )
    latencies = prepared["latencies"]
    t_start = prepared["t_start"]
    query_analysis = prepared["query_analysis"]
    selection_report = prepared["selection_report"]
    packed_evidence = prepared["packed_evidence"]
    messages = prepared["messages"]
    budget = prepared["context_budget"]
    retrieval_snapshot = prepared["retrieval_raw"].get("retrieval_config", {"top_k": config.top_k, "filters": filters or {}})

    # Short-circuit clarification or zero usable evidence (avoids empty LLM guessing)
    if prepared["short_circuit_status"] is not None:
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0
        res = RAGResult(
            run_id=run_id,
            status=prepared["short_circuit_status"],
            answer=prepared["short_circuit_answer"],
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
            prompt_messages_preview=[],
            latency_breakdown_ms=latencies,
        )
        return _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed"
        )

    if not packed_evidence:
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0
        res = RAGResult(
            run_id=run_id,
            status=RAGResponseStatus.INSUFFICIENT_EVIDENCE,
            answer=STANDARD_INSUFFICIENT_MESSAGE,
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
        return _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed"
        )

    # Stage 5: Guarded Local LLM Generation
    cancel_event = registry.acquire_run(run_id)
    try:
        t_gen = time.perf_counter()
        chat_res = provider.chat(
            model_id=config.model_id,
            messages=messages,
            params=gen_params,
            cancel_event=cancel_event,
        )
        raw_content = chat_res.get("content", "")
        latencies["generation_ms"] = (time.perf_counter() - t_gen) * 1000.0
        if chat_res.get("total_duration_ms") is not None:
            latencies["ollama_total_ms"] = float(chat_res["total_duration_ms"])
        if chat_res.get("prompt_eval_duration_ms") is not None:
            latencies["prompt_prefill_ms"] = float(chat_res["prompt_eval_duration_ms"])
        if budget is not None:
            budget.runtime_prompt_eval_count = chat_res.get("prompt_eval_count")
            budget.runtime_eval_count = chat_res.get("eval_count")

        # Stage 6: Answer & Citation Validation
        t_val = time.perf_counter()
        active_hashes = _load_active_chunk_hash_map(sqlite_store, packed_evidence)
        validation, citations = validate_generated_answer(
            answer_text=raw_content,
            user_question=query_analysis.normalized_query,
            supplied_evidence=packed_evidence,
            active_chunk_hashes=active_hashes,
            corrective_retry_attempted=False,
        )

        # Bounded single corrective retry if citations/numbers failed
        if not validation.passed and config.enable_corrective_retry:
            correction_note = (
                "Previous draft failed strict validation: "
                + "; ".join(validation.validation_notes)
                + f" You MUST include explicit bracketed citation markers ([E1]..[E{len(packed_evidence)}]) in your response (e.g., '... [E1].') and only quote numbers present in those excerpts."
            )
            corrected_sys = build_rag_system_prompt(selection_report, query_analysis, extra_corrective_instruction=correction_note)
            retry_messages = [{"role": "system", "content": corrected_sys}] + messages[1:]
            chat_res_2 = provider.chat(
                model_id=config.model_id,
                messages=retry_messages,
                params=gen_params,
                cancel_event=cancel_event,
            )
            raw_content_2 = chat_res_2.get("content", "")
            latencies["corrective_retry_ms"] = float(chat_res_2.get("total_duration_ms") or 0.0)
            validation, citations = validate_generated_answer(
                answer_text=raw_content_2,
                user_question=query_analysis.normalized_query,
                supplied_evidence=packed_evidence,
                active_chunk_hashes=active_hashes,
                corrective_retry_attempted=True,
            )
            raw_content = raw_content_2
            if budget is not None and chat_res_2.get("prompt_eval_count") is not None:
                budget.runtime_prompt_eval_count = chat_res_2.get("prompt_eval_count")
                budget.runtime_eval_count = chat_res_2.get("eval_count")

        latencies["validation_ms"] = (time.perf_counter() - t_val) * 1000.0
        final_status, final_answer, verified = resolve_final_status_and_message(
            raw_answer=raw_content,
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
        return _persist_rag_conversation_and_trace(
            res, conversation_repo, rag_repo, conversation_id, parent_message_id,
            regenerated_from_message_id, existing_user_message_id, "completed"
        )
    except LLMProviderError as exc:
        latencies["end_to_end_ms"] = (time.perf_counter() - t_start) * 1000.0
        is_cancel = exc.code == "GENERATION_CANCELLED"
        status_enum = RAGResponseStatus.CANCELLED if is_cancel else RAGResponseStatus.RUNTIME_UNAVAILABLE
        res = RAGResult(
            run_id=run_id,
            status=status_enum,
            answer=(
                "Generation stopped cleanly before completion."
                if is_cancel
                else f"Local Qwen runtime is currently unavailable ({exc.message})."
            ),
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
        if not is_cancel:
            raise
        return res
    finally:
        registry.release_run(run_id)

