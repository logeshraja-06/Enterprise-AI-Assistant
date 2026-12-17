"""Backend service layer bridging Phase 6 FastAPI routes with ai.llm."""

from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ai.llm.chat_templates import PROMPT_TEMPLATES, render_chatml_preview
from ai.llm.config import GenerationParameters, LLMConfig, LLMValidationError
from ai.llm.conversation import ConversationRepository
from ai.llm.diagnostics import collect_llm_diagnostics, run_llm_benchmarks
from ai.llm.evaluation import run_llm_evaluation_suite
from ai.llm.generation import ActiveGenerationRegistry, execute_non_streaming_chat
from ai.llm.model_registry import RECOMMENDED_LOCAL_MODELS, compute_theoretical_quantization_memory
from ai.llm.ollama_provider import OllamaProvider
from ai.llm.provider import BaseLLMProvider, LLMProviderError
from ai.llm.streaming import format_sse_event, stream_chat_events
from app.core.config import Settings
from app.core.exceptions import AppException, ResourceNotFoundError
from app.schemas.llm import (
    ConversationCreateRequest,
    ConversationUpdateRequest,
    GenerationParamsInput,
    LLMBenchmarkRequest,
    LLMChatRequest,
    LLMEvaluationRequest,
    LLMGenerateRequest,
    LLMModelActionRequest,
    QuantizationCalculatorRequest,
)

logger = logging.getLogger(__name__)

# Process-wide generation concurrency limiter + cancel token registry (protects 6GB VRAM)
_GENERATION_REGISTRY = ActiveGenerationRegistry(max_concurrent=1)


def get_llm_config(settings: Settings) -> LLMConfig:
    return LLMConfig(
        provider_name="ollama",
        base_url=settings.ollama_base_url,
        default_model=settings.llm_default_model,
        request_timeout_seconds=settings.llm_request_timeout_seconds,
        max_concurrent_generations=settings.llm_max_concurrent,
        default_keep_alive=settings.llm_default_keep_alive,
    ).validate()


def get_llm_provider(settings: Settings) -> BaseLLMProvider:
    cfg = get_llm_config(settings)
    return OllamaProvider(
        base_url=cfg.base_url,
        request_timeout_seconds=cfg.request_timeout_seconds,
    )


def get_conversation_repo(settings: Settings) -> ConversationRepository:
    return ConversationRepository(db_path=settings.storage_database_path)


def _to_domain_params(inp: GenerationParamsInput) -> GenerationParameters:
    return GenerationParameters(
        temperature=inp.temperature,
        top_p=inp.top_p,
        top_k=inp.top_k,
        max_tokens=inp.max_tokens,
        context_length=inp.context_length,
        repeat_penalty=inp.repeat_penalty,
        seed=inp.seed,
        stop_sequences=inp.stop_sequences,
        keep_alive=inp.keep_alive,
    ).validate()


def _raise_mapped_error(exc: Exception) -> None:
    if isinstance(exc, LLMValidationError):
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    if isinstance(exc, LLMProviderError):
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code, details=exc.details) from exc
    raise exc


def _eval_cache_path(settings: Settings) -> Path:
    return settings.storage_llm_eval_dir / "latest_llm_evaluation.json"


# --- Model Management ---


def get_llm_status(settings: Settings, provider: Optional[BaseLLMProvider] = None) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    health = prov.health_check()
    installed = prov.list_models() if health["available"] else []
    default_installed = any(m.model_id == cfg.default_model for m in installed)
    running = prov.list_running_models() if health["available"] else []
    return {
        **health,
        "default_model": cfg.default_model,
        "default_model_installed": default_installed,
        "installed_model_ids": [m.model_id for m in installed],
        "running_models": running,
        "concurrency": _GENERATION_REGISTRY.status(),
        "local_only_notice": "Localhost-only Ollama runtime (Phase 6). No paid APIs, no RAG policy grounding yet.",
    }


def list_models(settings: Settings, provider: Optional[BaseLLMProvider] = None) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    try:
        installed = [asdict(m) for m in prov.list_models()]
        health = prov.health_check()
        return {
            "runtime_available": health["available"],
            "runtime_version": health.get("version"),
            "default_model": cfg.default_model,
            "total_installed": len(installed),
            "installed_models": installed,
            "recommended_catalog": RECOMMENDED_LOCAL_MODELS,
            "runtime_error": health.get("error"),
        }
    except Exception as exc:
        _raise_mapped_error(exc)


def get_model_detail(
    settings: Settings, model_id: str, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    prov = provider or get_llm_provider(settings)
    try:
        meta = prov.show_model(model_id)
        params_b = meta.parameter_count_billions or 3.09
        layers = int(meta.details.get("block_count") or 36)
        kv_heads = int(meta.details.get("attention_head_count_kv") or 2)
        emb_len = int(meta.details.get("embedding_length") or 2048)
        heads = int(meta.details.get("attention_head_count") or 16)
        head_dim = max(64, emb_len // max(1, heads))
        quant_calc = compute_theoretical_quantization_memory(
            parameters_billions=params_b,
            context_length=meta.effective_runtime_context,
            num_layers=layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
        )
        return {
            **asdict(meta),
            "theoretical_quantization_breakdown": quant_calc,
        }
    except Exception as exc:
        _raise_mapped_error(exc)


def load_model(
    settings: Settings, payload: LLMModelActionRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    prov = provider or get_llm_provider(settings)
    try:
        return prov.load_model(
            model_id=payload.model_id,
            keep_alive=payload.keep_alive,
            num_ctx=payload.context_length,
        )
    except Exception as exc:
        _raise_mapped_error(exc)


def unload_model(
    settings: Settings, payload: LLMModelActionRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    prov = provider or get_llm_provider(settings)
    try:
        return prov.unload_model(model_id=payload.model_id)
    except Exception as exc:
        _raise_mapped_error(exc)


# --- Templates & Quantization Education ---


def list_templates_and_preview() -> Dict[str, Any]:
    sample_preview = render_chatml_preview(
        [
            {"role": "system", "content": PROMPT_TEMPLATES["general_assistant"]["system_prompt"]},
            {"role": "user", "content": "Explain KV cache in 2 sentences."},
        ]
    )
    return {
        "templates": list(PROMPT_TEMPLATES.values()),
        "chatml_conceptual_preview": sample_preview,
    }


def calculate_quantization(req: QuantizationCalculatorRequest) -> Dict[str, Any]:
    return compute_theoretical_quantization_memory(
        parameters_billions=req.parameters_billions,
        context_length=req.context_length,
        num_layers=req.num_layers,
        num_kv_heads=req.num_kv_heads,
        head_dim=req.head_dim,
    )


# --- Generation & Streaming ---


def generate_single(
    settings: Settings, payload: LLMGenerateRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    repo = get_conversation_repo(settings)
    try:
        params = _to_domain_params(payload.params)
        res = execute_non_streaming_chat(
            provider=prov,
            registry=_GENERATION_REGISTRY,
            config=cfg,
            user_message=payload.prompt,
            model_id=payload.model_id,
            template_id=payload.template_id,
            system_prompt=payload.system_prompt,
            manual_context=payload.manual_context,
            params=params,
            conversation_repo=repo,
        )
        return {
            "run_id": res.run_id,
            "model_id": res.model_id,
            "content": res.content,
            "finish_status": res.finish_status,
            "metrics": asdict(res.metrics),
            "context_report": asdict(res.context_report),
            "prompt_messages_count": len(res.prompt_snapshot),
            "ungrounded_notice": "Local LLM output only — no automated company policy retrieval connected in Phase 6.",
        }
    except Exception as exc:
        _raise_mapped_error(exc)


def _prepare_conversation_context(
    repo: ConversationRepository,
    payload: LLMChatRequest,
) -> Tuple[Optional[str], List[Dict[str, str]], str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Resolve conversation history, handle user-turn persistence or assistant regeneration,
    and return `(conv_id, history, effective_user_msg, parent_user_msg_id, regen_from_id, effective_sys, effective_tpl)`.
    """
    if not payload.conversation_id:
        hist = (
            [{"role": m.role, "content": m.content} for m in payload.history]
            if payload.history
            else []
        )
        return (None, hist, payload.message, None, None, payload.system_prompt, payload.template_id)

    conv = repo.get_conversation_with_messages(payload.conversation_id)
    if conv is None:
        raise ResourceNotFoundError(f"Conversation '{payload.conversation_id}' not found.")

    eff_sys = payload.system_prompt if payload.system_prompt is not None else conv.get("system_prompt")
    eff_tpl = payload.template_id if payload.template_id is not None else conv.get("template_id")

    if payload.regenerate_message_id:
        target = repo.get_message(payload.regenerate_message_id)
        if not target or target["conversation_id"] != payload.conversation_id:
            raise ResourceNotFoundError(
                f"Assistant message '{payload.regenerate_message_id}' not found in conversation."
            )
        parent_user_id = target.get("parent_message_id")
        if parent_user_id:
            parent_msg = repo.get_message(parent_user_id)
            if parent_msg:
                history = repo.get_active_messages_before(payload.conversation_id, parent_user_id)
                return (
                    payload.conversation_id,
                    history,
                    parent_msg["content"],
                    parent_user_id,
                    payload.regenerate_message_id,
                    eff_sys,
                    eff_tpl,
                )
        # Fallback if regenerating without parent pointer
        history = repo.get_active_messages_before(payload.conversation_id, payload.regenerate_message_id)
        return (
            payload.conversation_id,
            history,
            payload.message,
            None,
            payload.regenerate_message_id,
            eff_sys,
            eff_tpl,
        )

    prior_msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in conv["messages"]
        if m["role"] in {"user", "assistant"}
    ]
    user_saved = repo.append_message(
        conversation_id=payload.conversation_id,
        role="user",
        content=payload.message.strip(),
        model_id=payload.model_id or conv["model_id"],
        completion_status="completed",
    )
    return (
        payload.conversation_id,
        prior_msgs,
        payload.message.strip(),
        user_saved["message_id"],
        None,
        eff_sys,
        eff_tpl,
    )


def chat_non_streaming(
    settings: Settings, payload: LLMChatRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    repo = get_conversation_repo(settings)
    try:
        params = _to_domain_params(payload.params)
        conv_id, hist, user_msg, parent_uid, regen_id, eff_sys, eff_tpl = _prepare_conversation_context(
            repo, payload
        )
        res = execute_non_streaming_chat(
            provider=prov,
            registry=_GENERATION_REGISTRY,
            config=cfg,
            user_message=user_msg,
            model_id=payload.model_id,
            history_messages=hist,
            template_id=eff_tpl,
            system_prompt=eff_sys,
            manual_context=payload.manual_context,
            params=params,
            conversation_repo=repo,
            conversation_id=conv_id,
            parent_message_id=parent_uid,
            regenerated_from_message_id=regen_id,
        )
        return {
            "run_id": res.run_id,
            "conversation_id": conv_id,
            "model_id": res.model_id,
            "content": res.content,
            "finish_status": res.finish_status,
            "metrics": asdict(res.metrics),
            "context_report": asdict(res.context_report),
            "ungrounded_notice": "Local LLM output only — no automated company policy retrieval connected in Phase 6.",
        }
    except Exception as exc:
        _raise_mapped_error(exc)


def chat_streaming_generator(
    settings: Settings, payload: LLMChatRequest, provider: Optional[BaseLLMProvider] = None
) -> Iterator[str]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    repo = get_conversation_repo(settings)
    try:
        params = _to_domain_params(payload.params)
        conv_id, hist, user_msg, parent_uid, regen_id, eff_sys, eff_tpl = _prepare_conversation_context(
            repo, payload
        )
    except (LLMValidationError, LLMProviderError, ResourceNotFoundError) as exc:
        # Emit validation errors synchronously via HTTP exception before stream starts
        _raise_mapped_error(exc)

    def _safe_sse_iterator() -> Iterator[str]:
        try:
            yield from stream_chat_events(
                provider=prov,
                registry=_GENERATION_REGISTRY,
                config=cfg,
                user_message=user_msg,
                model_id=payload.model_id,
                history_messages=hist,
                template_id=eff_tpl,
                system_prompt=eff_sys,
                manual_context=payload.manual_context,
                params=params,
                conversation_repo=repo,
                conversation_id=conv_id,
                parent_message_id=parent_uid,
                regenerated_from_message_id=regen_id,
            )
        except Exception as exc:
            yield format_sse_event("error", {"code": "STREAM_ERROR", "message": str(exc)})

    return _safe_sse_iterator()


def cancel_generation_run(run_id: str) -> Dict[str, Any]:
    cancelled = _GENERATION_REGISTRY.cancel_run(run_id)
    return {
        "run_id": run_id,
        "cancellation_signaled": cancelled,
        "message": (
            "Cancellation signal sent to active generation run."
            if cancelled
            else "Run is no longer active or already completed."
        ),
    }


# --- Conversations ---


def list_conversations(settings: Settings, page: int = 1, page_size: int = 30) -> Dict[str, Any]:
    repo = get_conversation_repo(settings)
    items, total = repo.list_conversations(page=page, page_size=page_size)
    return {"page": page, "page_size": page_size, "total": total, "items": items}


def create_conversation(settings: Settings, payload: ConversationCreateRequest) -> Dict[str, Any]:
    repo = get_conversation_repo(settings)
    return repo.create_conversation(
        title=payload.title,
        model_id=payload.model_id,
        system_prompt=payload.system_prompt,
        template_id=payload.template_id,
        settings_snapshot=payload.settings,
    )


def get_conversation(settings: Settings, conversation_id: str) -> Dict[str, Any]:
    from ai.rag.storage import RAGStorageRepository

    repo = get_conversation_repo(settings)
    conv = repo.get_conversation_with_messages(conversation_id)
    if conv is None:
        raise ResourceNotFoundError(f"Conversation '{conversation_id}' not found.")
    rag_map = RAGStorageRepository(db_path=settings.storage_database_path).get_rag_metadata_for_conversation(
        conversation_id
    )
    for msg in conv.get("messages", []):
        if msg.get("role") == "assistant":
            msg["rag"] = rag_map.get(msg.get("message_id"))
    return conv


def update_conversation(
    settings: Settings, conversation_id: str, payload: ConversationUpdateRequest
) -> Dict[str, Any]:
    repo = get_conversation_repo(settings)
    updated = repo.update_conversation(
        conversation_id=conversation_id,
        title=payload.title,
        model_id=payload.model_id,
        system_prompt=payload.system_prompt,
        template_id=payload.template_id,
        settings_snapshot=payload.settings,
    )
    if updated is None:
        raise ResourceNotFoundError(f"Conversation '{conversation_id}' not found.")
    return updated


def delete_conversation(settings: Settings, conversation_id: str) -> Dict[str, Any]:
    repo = get_conversation_repo(settings)
    deleted = repo.delete_conversation(conversation_id)
    if not deleted:
        raise ResourceNotFoundError(f"Conversation '{conversation_id}' not found.")
    return {"deleted": True, "conversation_id": conversation_id}


def clear_all_conversations(settings: Settings) -> Dict[str, Any]:
    repo = get_conversation_repo(settings)
    count = repo.clear_all_conversations()
    return {"cleared": True, "deleted_count": count}


# --- Diagnostics, Benchmarks & Evaluation ---


def get_diagnostics(settings: Settings, provider: Optional[BaseLLMProvider] = None) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    repo = get_conversation_repo(settings)
    recent_runs = repo.get_recent_generation_runs(limit=15)
    return collect_llm_diagnostics(prov, _GENERATION_REGISTRY, cfg, recent_runs=recent_runs)


def run_benchmark(
    settings: Settings, payload: LLMBenchmarkRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    target = payload.model_id or cfg.default_model
    try:
        res = run_llm_benchmarks(
            provider=prov,
            model_id=target,
            test_minilm_coexistence=payload.test_minilm_coexistence,
            minilm_cache_dir=settings.storage_model_cache_dir,
        )
        bench_cache = settings.storage_llm_eval_dir / "latest_llm_benchmark.json"
        bench_cache.parent.mkdir(parents=True, exist_ok=True)
        bench_cache.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    except Exception as exc:
        _raise_mapped_error(exc)


def run_evaluation(
    settings: Settings, payload: LLMEvaluationRequest, provider: Optional[BaseLLMProvider] = None
) -> Dict[str, Any]:
    cfg = get_llm_config(settings)
    prov = provider or get_llm_provider(settings)
    target = payload.model_id or cfg.default_model
    dataset_path = settings.evaluation_dir / "llm_eval_prompts.json"
    if not dataset_path.exists():
        raise ResourceNotFoundError("Phase 6 LLM evaluation prompt dataset not found.")
    try:
        res = run_llm_evaluation_suite(
            provider=prov,
            model_id=target,
            dataset_path=dataset_path,
            max_prompts=payload.max_prompts,
        )
        out_path = _eval_cache_path(settings)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    except Exception as exc:
        _raise_mapped_error(exc)


def get_latest_evaluation_results(settings: Settings) -> Dict[str, Any]:
    path = _eval_cache_path(settings)
    if not path.exists():
        return {
            "has_results": False,
            "message": "No Phase 6 LLM evaluation run saved yet. Trigger POST /api/llm/evaluation/run.",
        }
    return {"has_results": True, **json.loads(path.read_text(encoding="utf-8"))}

