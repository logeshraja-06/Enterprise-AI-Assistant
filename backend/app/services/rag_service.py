"""Backend service layer orchestrating Phase 7 RAG pipelines, streaming, evaluation & traces."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from ai.embeddings.model_loader import EmbeddingModelError
from ai.llm.provider import LLMProviderError
from ai.llm.streaming import format_sse_event
from ai.rag.ablation import (
    ABLATION_CONFIGS,
    evaluate_end_to_end_rag_config,
    evaluate_retrieval_only_ablation,
)
from ai.rag.advanced_pipeline import execute_advanced_rag_query, prepare_advanced_rag_inputs
from ai.rag.advanced_streaming import stream_advanced_rag_events
from ai.rag.config import (
    DEFAULT_RAG_CONTEXT_LENGTH,
    DEFAULT_RAG_MAX_OUTPUT_TOKENS,
    DEFAULT_RAG_MODEL,
    DEFAULT_RAG_REPEAT_PENALTY,
    DEFAULT_RAG_TEMPERATURE,
    DEFAULT_RAG_TOP_K,
    DEFAULT_RAG_TOP_K_SAMPLING,
    DEFAULT_RAG_TOP_P,
    RAG_PIPELINE_VERSION,
    RAG_PROMPT_VERSION,
    RAGConfig,
    RAGValidationError,
)
from ai.rag.diagnostics import run_rag_latency_benchmark
from ai.rag.evaluation import run_rag_evaluation_suite
from ai.rag.pipeline import execute_rag_query, prepare_rag_pipeline_inputs
from ai.rag.prompt_builder import get_prompt_template_metadata
from ai.rag.query_decomposition import decompose_query
from ai.rag.retriever import IndexNotReadyError, build_rag_retrieval_dependencies
from ai.rag.storage import RAGStorageRepository
from ai.rag.streaming import stream_rag_events
from ai.retrieval.collection_manager import EmbeddingSpaceMismatchError
from ai.retrieval.filters import MetadataFilterError
from ai.retrieval.query_encoder import QueryValidationError
from app.core.config import Settings
from app.core.exceptions import AppException, ResourceNotFoundError
from app.schemas.llm import GenerationParamsInput, LLMChatRequest
from app.schemas.rag import (
    RAGAskRequest,
    RAGBenchmarkRequest,
    RAGEvaluationRunRequest,
    RAGPreviewRequest,
)
from app.schemas.retrieval_advanced import (
    AdvancedRAGPreviewRequest,
    AdvancedRAGEvaluationRunRequest,
    QueryDecomposeRequest,
)
from app.services import advanced_retrieval_service, llm_service, retrieval_service

logger = logging.getLogger(__name__)


def get_rag_repo(settings: Settings) -> RAGStorageRepository:
    return RAGStorageRepository(db_path=settings.storage_database_path)


def _eval_dataset_path(settings: Settings) -> Path:
    return settings.evaluation_dir / "rag_eval_dataset.json"


def _labels_path(settings: Settings) -> Path:
    return settings.evaluation_dir / "retrieval_relevance_labels.json"


def _eval_cache_path(settings: Settings) -> Path:
    return settings.storage_llm_eval_dir / "latest_rag_evaluation.json"


def _build_rag_config(
    settings: Settings,
    model_id: str = DEFAULT_RAG_MODEL,
    top_k: int = DEFAULT_RAG_TOP_K,
    similarity_threshold: Optional[float] = None,
    temperature: float = DEFAULT_RAG_TEMPERATURE,
    top_p: float = DEFAULT_RAG_TOP_P,
    top_k_sampling: int = DEFAULT_RAG_TOP_K_SAMPLING,
    max_output_tokens: int = DEFAULT_RAG_MAX_OUTPUT_TOKENS,
    context_length: int = DEFAULT_RAG_CONTEXT_LENGTH,
    allow_conversational_rewrite: bool = True,
    enable_corrective_retry: bool = True,
) -> RAGConfig:
    return RAGConfig(
        ollama_base_url=settings.ollama_base_url,
        model_id=model_id or settings.llm_default_model,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        temperature=temperature,
        top_p=top_p,
        top_k_sampling=top_k_sampling,
        max_output_tokens=max_output_tokens,
        context_length=context_length,
        repeat_penalty=DEFAULT_RAG_REPEAT_PENALTY,
        allow_conversational_rewrite=allow_conversational_rewrite,
        enable_corrective_retry=enable_corrective_retry,
        request_timeout_seconds=settings.llm_request_timeout_seconds,
    ).validate()


def _raise_mapped_rag_error(exc: Exception) -> None:
    if isinstance(exc, (RAGValidationError, QueryValidationError, MetadataFilterError)):
        raise AppException(exc.message, code=exc.code, status_code=400) from exc
    if isinstance(exc, (IndexNotReadyError, EmbeddingSpaceMismatchError, EmbeddingModelError)):
        raise AppException(exc.message, code=exc.code, status_code=503) from exc
    if isinstance(exc, LLMProviderError):
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code, details=exc.details) from exc
    if isinstance(exc, ResourceNotFoundError):
        raise exc
    raise exc


def get_rag_status(settings: Settings) -> Dict[str, Any]:
    retrieval_status = retrieval_service.get_status(settings)
    llm_status = llm_service.get_llm_status(settings)
    repo = get_rag_repo(settings)
    latest_runs = repo.list_runs(page=1, page_size=1)

    ready = bool(
        retrieval_status.index_ready
        and retrieval_status.in_sync
        and llm_status.get("available")
        and llm_status.get("default_model_installed")
    )
    return {
        "pipeline_version": RAG_PIPELINE_VERSION,
        "prompt_version": RAG_PROMPT_VERSION,
        "rag_ready": ready,
        "index_ready": retrieval_status.index_ready,
        "index_in_sync": retrieval_status.in_sync,
        "indexed_vectors": retrieval_status.chroma_indexed_vectors,
        "llm_runtime_available": llm_status.get("available", False),
        "default_model": llm_status.get("default_model"),
        "default_model_installed": llm_status.get("default_model_installed", False),
        "running_models": llm_status.get("running_models", []),
        "concurrency": llm_status.get("concurrency"),
        "total_persisted_rag_runs": latest_runs["total"],
        "local_only_notice": "100% local Phase 7 RAG (MiniLM + ChromaDB + SQLite + Ollama Qwen2.5).",
    }


def get_rag_config_summary(settings: Settings) -> Dict[str, Any]:
    return {
        "pipeline_version": RAG_PIPELINE_VERSION,
        "prompt_metadata": get_prompt_template_metadata(),
        "defaults": {
            "model_id": settings.llm_default_model,
            "top_k": DEFAULT_RAG_TOP_K,
            "temperature": DEFAULT_RAG_TEMPERATURE,
            "top_p": DEFAULT_RAG_TOP_P,
            "top_k_sampling": DEFAULT_RAG_TOP_K_SAMPLING,
            "max_output_tokens": DEFAULT_RAG_MAX_OUTPUT_TOKENS,
            "context_length": DEFAULT_RAG_CONTEXT_LENGTH,
            "embedding_model_id": settings.embedding_model_id,
            "input_mode": settings.embedding_input_mode,
            "chunking_strategy": settings.default_chunk_strategy,
        },
        "bounds": {
            "top_k": [1, 20],
            "temperature": [0.0, 1.0],
            "max_output_tokens": [64, 1024],
            "context_length": [1024, 8192],
        },
    }


def _build_deps(settings: Settings):
    return build_rag_retrieval_dependencies(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        model_cache_dir=settings.storage_model_cache_dir,
        device_preference=settings.embedding_device_preference,
        embedding_model_id=settings.embedding_model_id,
        input_mode=settings.embedding_input_mode,
        chunking_strategy=settings.default_chunk_strategy,
    )


def preview_rag_pipeline(settings: Settings, payload: RAGPreviewRequest) -> Dict[str, Any]:
    try:
        cfg = _build_rag_config(
            settings,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            max_output_tokens=payload.max_output_tokens,
            context_length=payload.context_length,
            allow_conversational_rewrite=payload.allow_conversational_rewrite,
        )
        semantic_pipeline, sqlite_store = _build_deps(settings)
        history = [{"role": m.role, "content": m.content} for m in payload.history]
        prepared = prepare_rag_pipeline_inputs(
            question=payload.question,
            config=cfg,
            semantic_pipeline=semantic_pipeline,
            sqlite_store=sqlite_store,
            filters=payload.filters,
            history_messages=history,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
        )
        return {
            "query_analysis": prepared["query_analysis"].to_dict(),
            "selection_report": prepared["selection_report"].to_dict(),
            "context_budget": prepared["context_budget"].to_dict() if prepared["context_budget"] else None,
            "prompt_messages_preview": prepared["messages"],
            "short_circuit_status": prepared["short_circuit_status"].value if prepared["short_circuit_status"] else None,
            "short_circuit_answer": prepared["short_circuit_answer"],
            "latency_breakdown_ms": {k: round(float(v), 2) for k, v in prepared["latencies"].items()},
        }
    except Exception as exc:
        _raise_mapped_rag_error(exc)





def _prepare_rag_conv_context(settings: Settings, payload: RAGAskRequest):
    if not payload.conversation_id:
        hist = [{"role": m.role, "content": m.content} for m in payload.history]
        return None, hist, payload.question, None, None, None

    conv_repo = llm_service.get_conversation_repo(settings)
    llm_shim = LLMChatRequest(
        message=payload.question,
        conversation_id=payload.conversation_id,
        history=payload.history,
        regenerate_message_id=payload.regenerate_message_id,
        model_id=payload.model_id,
        template_id="rag_policy_assistant",
        params=GenerationParamsInput(
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k=payload.top_k_sampling,
            max_tokens=payload.max_output_tokens,
            context_length=payload.context_length,
        ),
    )
    conv_id, hist, effective_q, parent_uid, regen_id, _, _ = llm_service._prepare_conversation_context(conv_repo, llm_shim)
    return conv_id, hist, effective_q, parent_uid, regen_id, parent_uid


def ask_rag(settings: Settings, payload: RAGAskRequest) -> Dict[str, Any]:
    try:
        cfg = _build_rag_config(
            settings,
            model_id=payload.model_id,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k_sampling=payload.top_k_sampling,
            max_output_tokens=payload.max_output_tokens,
            context_length=payload.context_length,
            allow_conversational_rewrite=payload.allow_conversational_rewrite,
            enable_corrective_retry=payload.enable_corrective_retry,
        )
        semantic_pipeline, sqlite_store = _build_deps(settings)
        prov = llm_service.get_llm_provider(settings)
        conv_repo = llm_service.get_conversation_repo(settings)
        rag_repo = get_rag_repo(settings)

        conv_id, hist, effective_q, parent_uid, regen_id, existing_uid = _prepare_rag_conv_context(settings, payload)
        if hasattr(semantic_pipeline, "index_manager") and sqlite_store is not None:
            adv_pipe = advanced_retrieval_service.wrap_dense_pipeline(settings, semantic_pipeline)
            return execute_advanced_rag_query(
                question=effective_q,
                config=cfg,
                advanced_retrieval=adv_pipe,
                provider=prov,
                registry=llm_service._GENERATION_REGISTRY,
                sqlite_store=sqlite_store,
                conversation_repo=conv_repo if conv_id else None,
                rag_repo=rag_repo,
                retrieval_mode=payload.retrieval_mode or advanced_retrieval_service.PHASE8_FROZEN_DEFAULT_CONFIG["retrieval_mode"],
                enable_mmr=payload.enable_mmr,
                mmr_lambda=payload.mmr_lambda,
                enable_decomposition=payload.enable_decomposition,
                enable_multi_hop=payload.enable_multi_hop,
                enable_compression=payload.enable_compression,
                rerank_device=payload.rerank_device,
                filters=payload.filters,
                history_messages=hist,
                conversation_id=conv_id,
                parent_message_id=parent_uid,
                regenerated_from_message_id=regen_id,
                existing_user_message_id=existing_uid,
                tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
                rrf_k=payload.rrf_k,
                use_cache=payload.use_cache,
            )

        res = execute_rag_query(
            question=effective_q,
            config=cfg,
            semantic_pipeline=semantic_pipeline,
            provider=prov,
            registry=llm_service._GENERATION_REGISTRY,
            sqlite_store=sqlite_store,
            conversation_repo=conv_repo if conv_id else None,
            rag_repo=rag_repo,
            filters=payload.filters,
            history_messages=hist,
            conversation_id=conv_id,
            parent_message_id=parent_uid,
            regenerated_from_message_id=regen_id,
            existing_user_message_id=existing_uid,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
        )
        return res.to_dict()
    except Exception as exc:
        _raise_mapped_rag_error(exc)





def ask_rag_stream(settings: Settings, payload: RAGAskRequest) -> Iterator[str]:
    try:
        cfg = _build_rag_config(
            settings,
            model_id=payload.model_id,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k_sampling=payload.top_k_sampling,
            max_output_tokens=payload.max_output_tokens,
            context_length=payload.context_length,
            allow_conversational_rewrite=payload.allow_conversational_rewrite,
            enable_corrective_retry=payload.enable_corrective_retry,
        )
        semantic_pipeline, sqlite_store = _build_deps(settings)
        prov = llm_service.get_llm_provider(settings)
        conv_repo = llm_service.get_conversation_repo(settings)
        rag_repo = get_rag_repo(settings)
        conv_id, hist, effective_q, parent_uid, regen_id, existing_uid = _prepare_rag_conv_context(settings, payload)
    except Exception as exc:
        _raise_mapped_rag_error(exc)




    def _safe_sse() -> Iterator[str]:
        try:
            if hasattr(semantic_pipeline, "index_manager") and sqlite_store is not None:
                adv_pipe = advanced_retrieval_service.wrap_dense_pipeline(settings, semantic_pipeline)
                yield from stream_advanced_rag_events(
                    question=effective_q,
                    config=cfg,
                    advanced_retrieval=adv_pipe,
                    provider=prov,
                    registry=llm_service._GENERATION_REGISTRY,
                    sqlite_store=sqlite_store,
                    conversation_repo=conv_repo if conv_id else None,
                    rag_repo=rag_repo,
                    retrieval_mode=payload.retrieval_mode or advanced_retrieval_service.PHASE8_FROZEN_DEFAULT_CONFIG["retrieval_mode"],
                    enable_mmr=payload.enable_mmr,
                    mmr_lambda=payload.mmr_lambda,
                    enable_decomposition=payload.enable_decomposition,
                    enable_multi_hop=payload.enable_multi_hop,
                    enable_compression=payload.enable_compression,
                    rerank_device=payload.rerank_device,
                    rrf_k=payload.rrf_k,
                    use_cache=payload.use_cache,
                    filters=payload.filters,
                    history_messages=hist,
                    conversation_id=conv_id,
                    parent_message_id=parent_uid,
                    regenerated_from_message_id=regen_id,
                    existing_user_message_id=existing_uid,
                    tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
                )
                return

            yield from stream_rag_events(
                question=effective_q,
                config=cfg,
                semantic_pipeline=semantic_pipeline,
                provider=prov,
                registry=llm_service._GENERATION_REGISTRY,
                sqlite_store=sqlite_store,
                conversation_repo=conv_repo if conv_id else None,
                rag_repo=rag_repo,
                filters=payload.filters,
                history_messages=hist,
                conversation_id=conv_id,
                parent_message_id=parent_uid,
                regenerated_from_message_id=regen_id,
                existing_user_message_id=existing_uid,
                tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
            )
        except Exception as exc:
            yield format_sse_event("error", {"code": "RAG_STREAM_ERROR", "message": str(exc)})

    return _safe_sse()


def cancel_rag_run(run_id: str) -> Dict[str, Any]:
    return llm_service.cancel_generation_run(run_id)


def list_rag_runs(settings: Settings, page: int = 1, page_size: int = 20) -> Dict[str, Any]:
    return get_rag_repo(settings).list_runs(page=page, page_size=page_size)


def get_rag_run_detail(settings: Settings, run_id: str) -> Dict[str, Any]:
    run = get_rag_repo(settings).get_run(run_id)
    if not run:
        raise ResourceNotFoundError(f"RAG run '{run_id}' not found.")
    return run


def get_rag_evaluation_questions(settings: Settings) -> Dict[str, Any]:
    path = _eval_dataset_path(settings)
    if not path.exists():
        raise ResourceNotFoundError("Phase 7 RAG evaluation dataset not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def run_rag_evaluation(settings: Settings, payload: RAGEvaluationRunRequest) -> Dict[str, Any]:
    try:
        cfg = _build_rag_config(settings, model_id=payload.model_id, top_k=payload.top_k)
        semantic_pipeline, sqlite_store = _build_deps(settings)
        prov = llm_service.get_llm_provider(settings)
        rag_repo = get_rag_repo(settings)
        result = run_rag_evaluation_suite(
            dataset_path=_eval_dataset_path(settings),
            labels_path=_labels_path(settings),
            config=cfg,
            semantic_pipeline=semantic_pipeline,
            provider=prov,
            registry=llm_service._GENERATION_REGISTRY,
            sqlite_store=sqlite_store,
            rag_repo=rag_repo,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
            include_challenge=payload.include_challenge,
            include_three_way_comparison=payload.include_three_way_comparison,
            comparison_sample_ids=payload.comparison_sample_ids,
        )
        cache_file = _eval_cache_path(settings)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    except Exception as exc:
        _raise_mapped_rag_error(exc)





def get_latest_rag_evaluation(settings: Settings) -> Dict[str, Any]:
    cache_file = _eval_cache_path(settings)
    if cache_file.exists():
        return {"has_results": True, **json.loads(cache_file.read_text(encoding="utf-8"))}
    latest = get_rag_repo(settings).get_latest_evaluation_run()
    if latest:
        return {"has_results": True, **latest}
    return {
        "has_results": False,
        "message": "Phase 7 RAG evaluation has not been executed yet.",
    }


def run_rag_benchmark(settings: Settings, payload: RAGBenchmarkRequest) -> Dict[str, Any]:
    try:
        cfg = _build_rag_config(settings, model_id=payload.model_id, top_k=payload.top_k)
        semantic_pipeline, sqlite_store = _build_deps(settings)
        prov = llm_service.get_llm_provider(settings)
        return run_rag_latency_benchmark(
            config=cfg,
            semantic_pipeline=semantic_pipeline,
            provider=prov,
            registry=llm_service._GENERATION_REGISTRY,
            sqlite_store=sqlite_store,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
            warm_iterations=payload.warm_iterations,
            test_context_2048=payload.test_context_2048,
        )
    except Exception as exc:
        _raise_mapped_rag_error(exc)


# ---------------------------------------------------------------------------
# Phase 8 Query Decomposition, Advanced Preview & Ablation Evaluation Services
# ---------------------------------------------------------------------------


def decompose_rag_query(payload: QueryDecomposeRequest) -> Dict[str, Any]:
    return decompose_query(
        question=payload.question,
        max_subqueries=payload.max_subqueries,
        allow_decomposition=True,
    )


def preview_advanced_rag(settings: Settings, payload: AdvancedRAGPreviewRequest) -> Dict[str, Any]:
    try:
        cfg = _build_rag_config(settings, top_k=payload.top_k)
        adv_pipe = advanced_retrieval_service.build_advanced_retrieval_pipeline(
            settings, rerank_device=payload.rerank_device or "auto"
        )
        prepared = prepare_advanced_rag_inputs(
            question=payload.question,
            config=cfg,
            advanced_retrieval=adv_pipe,
            retrieval_mode=payload.retrieval_mode,
            enable_mmr=payload.enable_mmr,
            mmr_lambda=payload.mmr_lambda,
            enable_decomposition=payload.enable_decomposition,
            enable_multi_hop=payload.enable_multi_hop,
            enable_compression=payload.enable_compression,
            rerank_device=payload.rerank_device,
            filters=payload.filters,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
            rrf_k=payload.rrf_k,
            use_cache=payload.use_cache,
        )
        return {
            "query_analysis": prepared["query_analysis"].to_dict(),
            "decomposition": prepared["decomposition"],
            "retrieval_diagnostics": prepared.get("retrieval_diagnostics"),
            "raw_candidates": prepared.get("raw_candidates", []),
            "compression": prepared["compression"],
            "selection_report": prepared["selection_report"].to_dict(),
            "context_budget": prepared["context_budget"].to_dict() if prepared["context_budget"] else None,
            "prompt_messages_preview": prepared["messages"],
            "short_circuit_status": prepared["short_circuit_status"].value if prepared["short_circuit_status"] else None,
            "short_circuit_answer": prepared["short_circuit_answer"],
            "latency_breakdown_ms": {k: round(float(v), 2) for k, v in prepared["latencies"].items()},
        }
    except Exception as exc:
        _raise_mapped_rag_error(exc)


def _v8_dataset_path(settings: Settings) -> Path:
    return settings.evaluation_dir / "rag_eval_v8.json"


def _phase8_full_eval_path(settings: Settings) -> Path:
    return settings.storage_llm_eval_dir / "phase8_full_eval_and_ablation.json"


def run_advanced_rag_evaluation(settings: Settings, payload: AdvancedRAGEvaluationRunRequest) -> Dict[str, Any]:
    try:
        v8_path = _v8_dataset_path(settings)
        if not v8_path.exists():
            raise ResourceNotFoundError("Phase 8 evaluation dataset rag_eval_v8.json not found.")
        cfg = _build_rag_config(settings)
        adv_pipe = advanced_retrieval_service.build_advanced_retrieval_pipeline(
            settings, rerank_device=payload.rerank_device
        )
        from ai.retrieval.exact_search import AuthoritativeSQLiteStore

        sqlite_store = AuthoritativeSQLiteStore(settings.storage_database_path)
        selected_cfgs = (
            [c for c in ABLATION_CONFIGS if c["id"] in set(payload.config_ids)]
            if payload.config_ids
            else ABLATION_CONFIGS
        )

        ret_ablation = evaluate_retrieval_only_ablation(
            dataset_path=v8_path,
            advanced_retrieval=adv_pipe,
            sqlite_store=sqlite_store,
            config=cfg,
            tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
            split_filter=payload.split,
            configs=selected_cfgs,
            rerank_device=payload.rerank_device,
        )
        if payload.retrieval_only:
            return {
                "mode": "retrieval_only",
                "split": payload.split,
                "retrieval_ablation": ret_ablation,
            }

        prov = llm_service.get_llm_provider(settings)
        e2e = {}
        for cfg_spec in selected_cfgs:
            e2e[cfg_spec["id"]] = evaluate_end_to_end_rag_config(
                dataset_path=v8_path,
                cfg_spec=cfg_spec,
                advanced_retrieval=adv_pipe,
                provider=prov,
                registry=llm_service._GENERATION_REGISTRY,
                sqlite_store=sqlite_store,
                config=cfg,
                tokenizer_cache_dir=settings.storage_tokenizer_cache_dir,
                split=payload.split,
                rerank_device=payload.rerank_device,
            )
        return {
            "mode": "end_to_end",
            "split": payload.split,
            "retrieval_ablation": ret_ablation,
            "e2e_ablation": e2e,
        }
    except Exception as exc:
        _raise_mapped_rag_error(exc)


def get_advanced_rag_evaluation_results(settings: Settings) -> Dict[str, Any]:
    full_path = _phase8_full_eval_path(settings)
    stage1_path = settings.storage_llm_eval_dir / "phase8_stage1_diagnostics.json"
    dev_path = settings.storage_llm_eval_dir / "phase8_dev_ablation.json"
    v8_path = _v8_dataset_path(settings)
    if not full_path.exists():
        return {
            "has_results": False,
            "message": "Phase 8 full evaluation & ablation results not found yet.",
        }
    full_data = json.loads(full_path.read_text(encoding="utf-8"))
    dataset_meta = json.loads(v8_path.read_text(encoding="utf-8")).get("dataset_metadata", {}) if v8_path.exists() else {}
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8")) if stage1_path.exists() else {}
    dev_data = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.exists() else {}
    return {
        "has_results": True,
        "dataset_metadata": dataset_meta,
        "stage1_diagnostics": {
            "ce_cpu_vs_cuda": stage1.get("ce_cpu_vs_cuda"),
            "selected_ce_device": stage1.get("selected_ce_device"),
            "hnsw_study": stage1.get("hnsw_study"),
            "cache_check": stage1.get("cache_check"),
        },
        "dev_ablation": dev_data.get("e2e_dev"),
        **full_data,
    }
