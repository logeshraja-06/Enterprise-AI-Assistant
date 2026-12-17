"""Phase 8 Advanced RAG orchestration integrating Hybrid Retrieval, Cross-Encoder, MMR, Decomposition & Extractive Compression."""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

from ai.llm.conversation import ConversationRepository
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider, LLMProviderError
from ai.rag.abstention import STANDARD_INSUFFICIENT_MESSAGE, resolve_final_status_and_message
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.config import RAGConfig
from ai.rag.context_builder import assemble_evidence_context
from ai.rag.context_compression import compress_evidence_extractive
from ai.rag.conversation_context import process_conversational_query
from ai.rag.evidence_selector import select_and_assess_evidence
from ai.rag.models import EvidenceItem, EvidenceSelectionReport, RAGResponseStatus, RAGResult
from ai.rag.multi_hop import execute_bounded_multi_hop
from ai.rag.pipeline import (
    _load_active_chunk_hash_map,
    _persist_rag_conversation_and_trace,
    _to_rag_generation_params,
)
from ai.rag.prompt_builder import build_rag_system_prompt
from ai.rag.query_decomposition import decompose_query
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline


def _to_evidence_item(cand: Dict[str, Any], idx: int) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"E{idx}",
        chunk_id=cand["chunk_id"],
        document_id=cand["document_id"],
        policy_id=cand.get("policy_id"),
        policy_title=cand.get("policy_title"),
        policy_version=cand.get("policy_version"),
        category=cand.get("category"),
        section_heading=cand.get("section_heading"),
        source_page_numbers=list(cand.get("source_page_numbers") or []),
        chunk_index=int(cand.get("chunk_index", 0)),
        chunk_text=cand.get("chunk_text", ""),
        cosine_similarity=float(cand.get("cosine_similarity") or 0.0),
        retrieval_rank=int(cand.get("rank") or idx),
        chunk_content_hash=cand.get("chunk_content_hash", ""),
        embedding_input_hash=cand.get("embedding_input_hash"),
        model_revision=cand.get("model_revision", ""),
        input_format_version=cand.get("input_format_version", ""),
        validated_against_sqlite=bool(cand.get("validated_against_sqlite", True)),
    )


def prepare_advanced_rag_inputs(
    question: str,
    config: RAGConfig,
    advanced_retrieval: AdvancedRetrievalPipeline,
    retrieval_mode: str = "hybrid_reranked",
    enable_mmr: bool = False,
    mmr_lambda: float = 0.70,
    enable_decomposition: bool = True,
    enable_multi_hop: bool = True,
    enable_compression: bool = False,
    rerank_device: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    tokenizer_cache_dir: Optional[Path] = None,
    rrf_k: int = 60,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run Phase 8 Query Processing -> Decomposition/Multi-Hop -> Selection -> Optional Compression -> Budget."""
    latencies: Dict[str, float] = {}
    t_start = time.perf_counter()

    t_q0 = time.perf_counter()
    query_analysis = process_conversational_query(
        raw_query=question,
        history_messages=history_messages,
        max_chars=config.max_query_chars,
        allow_rewrite=config.allow_conversational_rewrite,
    )
    latencies["query_processing_ms"] = round((time.perf_counter() - t_q0) * 1000.0, 2)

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
            "decomposition": {"was_decomposed": False, "subqueries": [query_analysis.retrieval_query]},
            "multi_hop": {"hop_rounds": [], "subquery_coverage": {}},
            "compression": {"compression_applied": False},
            "retrieval_raw": {},
            "selection_report": empty_sel,
            "packed_evidence": [],
            "messages": [],
            "context_budget": None,
            "latencies": latencies,
            "t_start": t_start,
        }

    # Optional conservative decomposition (never splits simple queries unnecessarily)
    decomp = (
        decompose_query(query_analysis.retrieval_query, max_subqueries=3, allow_decomposition=True)
        if enable_decomposition
        else {"was_decomposed": False, "subqueries": [query_analysis.retrieval_query], "latency_ms": 0.0}
    )
    latencies["query_decomposition_ms"] = float(decomp.get("latency_ms", 0.0))
    subqueries = decomp["subqueries"]

    t_ret0 = time.perf_counter()
    if enable_multi_hop and len(subqueries) > 1:
        mh = execute_bounded_multi_hop(
            subqueries=subqueries,
            retrieval_pipeline=advanced_retrieval,
            mode=retrieval_mode,
            top_k_per_hop=max(3, config.top_k - 1),
            final_top_k=config.top_k,
            max_subqueries=3,
            max_rounds=2 if len(subqueries) > 1 else 1,
            filters=filters,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            rerank_device=rerank_device,
        )
        raw_cands = mh["candidates"]
        retrieval_diag = mh
    else:
        single = advanced_retrieval.search(
            query=query_analysis.retrieval_query,
            mode=retrieval_mode,
            top_k=config.top_k,
            rrf_k=rrf_k,
            filters=filters,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            rerank_device=rerank_device,
            use_cache=use_cache,
        )
        raw_cands = single["results"]
        retrieval_diag = single

    latencies["retrieval_end_to_end_ms"] = round((time.perf_counter() - t_ret0) * 1000.0, 2)
    evidence_items = [_to_evidence_item(c, idx) for idx, c in enumerate(raw_cands, start=1)]

    t_sel0 = time.perf_counter()
    # Sparse BM25 & Cross-Encoder candidates may have cosine_similarity=0.0 if only sparse hit -> lower floor safely when non-dense hit
    has_non_dense_signal = retrieval_mode != "dense_only"
    selection_report = select_and_assess_evidence(
        query_analysis=query_analysis,
        raw_items=evidence_items,
        min_usable_similarity=-1.0 if has_non_dense_signal else 0.20,
    )
    latencies["evidence_selection_ms"] = round((time.perf_counter() - t_sel0) * 1000.0, 2)

    comp_diag: Dict[str, Any] = {"compression_applied": False}
    selected_for_ctx = selection_report.selected_evidence
    if enable_compression and selected_for_ctx:
        selected_for_ctx, comp_diag = compress_evidence_extractive(
            items=selected_for_ctx,
            query=query_analysis.normalized_query,
            target_max_tokens_per_chunk=220,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
        selection_report.selected_evidence = selected_for_ctx

    t_ctx0 = time.perf_counter()
    system_prompt = build_rag_system_prompt(selection_report, query_analysis)
    packed_evidence, messages, _, budget = assemble_evidence_context(
        system_prompt=system_prompt,
        user_question=query_analysis.normalized_query,
        selected_evidence=selected_for_ctx,
        history_messages=history_messages,
        context_length=config.context_length,
        reserved_output_tokens=config.max_output_tokens,
        safety_margin_tokens=config.safety_margin_tokens,
        max_history_turns=config.max_history_turns,
        tokenizer_cache_dir=tokenizer_cache_dir,
    )
    selection_report.selected_evidence = packed_evidence
    latencies["context_assembly_ms"] = round((time.perf_counter() - t_ctx0) * 1000.0, 2)

    return {
        "short_circuit_status": None,
        "short_circuit_answer": None,
        "query_analysis": query_analysis,
        "decomposition": decomp,
        "retrieval_diagnostics": retrieval_diag,
        "raw_candidates": raw_cands,
        "compression": comp_diag,
        "selection_report": selection_report,
        "packed_evidence": packed_evidence,
        "messages": messages,
        "context_budget": budget,
        "latencies": latencies,
        "t_start": t_start,
    }


def execute_advanced_rag_query(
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
    enable_compression: bool = False,
    rerank_device: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    conversation_id: Optional[str] = None,
    parent_message_id: Optional[str] = None,
    regenerated_from_message_id: Optional[str] = None,
    existing_user_message_id: Optional[str] = None,
    tokenizer_cache_dir: Optional[Path] = None,
    rrf_k: int = 60,
    use_cache: bool = True,
    run_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute complete Phase 8 RAG and return standard RAGResult fields + Phase 8 trace details."""
    config.validate()
    run_id = run_id_override or f"rag8_{uuid.uuid4().hex[:12]}"
    gen_params = _to_rag_generation_params(config)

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
    latencies = prepared["latencies"]
    t_start = prepared["t_start"]
    qa = prepared["query_analysis"]
    sel = prepared["selection_report"]
    packed = prepared["packed_evidence"]
    messages = prepared["messages"]
    budget = prepared["context_budget"]
    ret_snap = {
        "mode": retrieval_mode,
        "top_k": config.top_k,
        "enable_mmr": enable_mmr,
        "enable_decomposition": enable_decomposition,
        "enable_multi_hop": enable_multi_hop,
        "enable_compression": enable_compression,
        "filters": filters or {},
    }

    def _wrap_return(rag_res: RAGResult) -> Dict[str, Any]:
        d = rag_res.to_dict()
        d["phase8_trace"] = {
            "mode": retrieval_mode,
            "decomposition": prepared["decomposition"],
            "raw_candidates": prepared.get("raw_candidates", []),
            "compression": prepared["compression"],
            "multi_hop_rounds": prepared.get("retrieval_diagnostics", {}).get("hop_rounds", []),
            "subquery_coverage": prepared.get("retrieval_diagnostics", {}).get("subquery_coverage", {}),
            "cache_hit": prepared.get("retrieval_diagnostics", {}).get("cache_hit", False),
        }
        return d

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
        return _wrap_return(res)

    cancel_event = registry.acquire_run(run_id)
    try:
        t_gen = time.perf_counter()
        chat_res = provider.chat(config.model_id, messages, gen_params, cancel_event=cancel_event)
        raw_content = chat_res.get("content", "")
        latencies["generation_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
        if budget is not None:
            budget.runtime_prompt_eval_count = chat_res.get("prompt_eval_count")
            budget.runtime_eval_count = chat_res.get("eval_count")
        if chat_res.get("prompt_eval_duration_ms") is not None:
            latencies["prompt_prefill_ms"] = round(float(chat_res["prompt_eval_duration_ms"]), 2)

        t_val = time.perf_counter()
        active_hashes = _load_active_chunk_hash_map(sqlite_store, packed)
        validation, citations = validate_generated_answer(
            answer_text=raw_content,
            user_question=qa.normalized_query,
            supplied_evidence=packed,
            active_chunk_hashes=active_hashes,
            corrective_retry_attempted=False,
        )

        if not validation.passed and config.enable_corrective_retry:
            note = (
                "Previous draft failed strict validation: "
                + "; ".join(validation.validation_notes)
                + f" Cite ONLY [E1]..[E{len(packed)}], preserve all prohibitions/exceptions accurately, and quote numbers verbatim."
            )
            corrected_sys = build_rag_system_prompt(sel, qa, extra_corrective_instruction=note)
            retry_msgs = [{"role": "system", "content": corrected_sys}] + messages[1:]
            chat_res2 = provider.chat(config.model_id, retry_msgs, gen_params, cancel_event=cancel_event)
            raw_content = chat_res2.get("content", "")
            validation, citations = validate_generated_answer(
                answer_text=raw_content,
                user_question=qa.normalized_query,
                supplied_evidence=packed,
                active_chunk_hashes=active_hashes,
                corrective_retry_attempted=True,
            )

        latencies["validation_ms"] = round((time.perf_counter() - t_val) * 1000.0, 2)
        final_status, final_answer, verified = resolve_final_status_and_message(raw_content, sel, validation)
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
        return _wrap_return(res)
    finally:
        registry.release_run(run_id)

