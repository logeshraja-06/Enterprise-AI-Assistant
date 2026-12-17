"""Deterministic Phase 6 unit tests (parameters, context budget, quantization, SQLite history & SSE)."""

import codecs
import json
from pathlib import Path
import threading

import pytest

from ai.llm.chat_templates import PROMPT_TEMPLATES, render_chatml_preview
from ai.llm.config import (
    GenerationParameters,
    LLMConfig,
    LLMValidationError,
    validate_localhost_url,
)
from ai.llm.context_manager import fit_messages_to_context_budget
from ai.llm.conversation import ConversationRepository
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.model_registry import compute_theoretical_quantization_memory
from ai.llm.ollama_provider import OllamaProvider, classify_placement, compute_tok_per_sec, ns_to_ms
from ai.llm.prompt_builder import build_chat_prompt_payload
from ai.llm.provider import LLMProviderError
from ai.llm.streaming import stream_chat_events


def test_localhost_guardrails_and_generation_parameter_bounds():
    assert validate_localhost_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_localhost_url("http://localhost:11434") == "http://localhost:11434"

    with pytest.raises(LLMValidationError) as ext:
        validate_localhost_url("https://api.openai.com")
    assert ext.value.code == "EXTERNAL_PROVIDER_BLOCKED"

    valid = GenerationParameters(temperature=0.2, top_p=0.9, top_k=40, max_tokens=512, context_length=4096).validate()
    opts = valid.to_ollama_options()
    assert opts["num_predict"] == 512
    assert opts["num_ctx"] == 4096

    for bad_kwargs in (
        {"temperature": 2.5},
        {"top_p": 0.0},
        {"top_k": 0},
        {"max_tokens": 4096, "context_length": 4096},
        {"repeat_penalty": 3.0},
        {"stop_sequences": ["a"] * 9},
    ):
        with pytest.raises(LLMValidationError):
            GenerationParameters(**bad_kwargs).validate()


def test_prompt_builder_templates_and_context_window_truncation():
    assert "general_assistant" in PROMPT_TEMPLATES
    assert "manual_context_qa" in PROMPT_TEMPLATES
    preview = render_chatml_preview([{"role": "system", "content": "Hi"}, {"role": "user", "content": "Hello"}])
    assert "<|im_start|>system" in preview and preview.endswith("<|im_start|>assistant\n")

    history = [
        {"role": "user", "content": "First old turn " + ("word " * 140)},
        {"role": "assistant", "content": "First old reply " + ("word " * 140)},
        {"role": "user", "content": "Recent question about Python"},
        {"role": "assistant", "content": "Recent concise Python reply"},
    ]
    msgs, report = fit_messages_to_context_budget(
        system_prompt="System guardrails active.",
        history_messages=history,
        latest_user_message="Follow-up question?",
        context_length=512,
        max_output_tokens=128,
    )
    assert report.truncated is True
    assert report.dropped_message_count == 2  # Complete oldest turn removed together
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["content"] == "Follow-up question?"
    assert "estimated_" in report.accounting_method

    # Unfittable prompt must fail cleanly instead of dropping user prompt
    with pytest.raises(LLMValidationError) as exc:
        build_chat_prompt_payload(
            user_message="x " * 900,
            params=GenerationParameters(context_length=512, max_tokens=256),
        )
    assert exc.value.code == "CONTEXT_BUDGET_EXCEEDED"


def test_quantization_calculator_and_runtime_metrics_math():
    q = compute_theoretical_quantization_memory(parameters_billions=3.09, context_length=4096)
    by_fmt = {r["format"]: r for r in q["formats"]}
    assert by_fmt["FP32 (32-bit float)"]["fits_6gb_rtx4050"] is False
    assert by_fmt["Q4_K_M (4-bit k-quant mixed)"]["fits_6gb_rtx4050"] is True
    assert by_fmt["Q4_K_M (4-bit k-quant mixed)"]["weights_gb"] < 2.0

    assert ns_to_ms(2_500_000) == 2.5
    assert compute_tok_per_sec(100, 2_000_000_000) == 50.0
    assert classify_placement(1000, 1000) == "gpu"
    assert classify_placement(1000, 400) == "hybrid"
    assert classify_placement(1000, 0) == "cpu"


def test_sqlite_conversation_persistence_regeneration_and_delete(tmp_path: Path):
    db_path = tmp_path / "conv.db"
    repo = ConversationRepository(db_path)
    conv = repo.create_conversation(model_id="qwen2.5:3b")
    cid = conv["conversation_id"]

    u = repo.append_message(cid, "user", "Explain causal masks clearly.")
    a1 = repo.append_message(cid, "assistant", "Old response.", parent_message_id=u["message_id"], run_id="run_1")
    repo.record_generation_run(
        {"run_id": "run_1", "conversation_id": cid, "message_id": a1["message_id"], "model_id": "qwen2.5:3b", "finish_status": "completed", "eval_count": 12}
    )

    # Regenerate replaces old assistant turn cleanly while keeping history clean
    a2 = repo.append_message(
        cid,
        "assistant",
        "Improved response.",
        parent_message_id=u["message_id"],
        regenerated_from_message_id=a1["message_id"],
        run_id="run_2",
    )
    loaded = repo.get_conversation_with_messages(cid)
    assert len(loaded["messages"]) == 2
    assert loaded["messages"][1]["message_id"] == a2["message_id"]
    assert loaded["messages"][1]["content"] == "Improved response."

    repo.update_conversation(cid, title="Causal Mask Study")
    assert repo.get_conversation(cid)["title"] == "Causal Mask Study"
    assert repo.delete_conversation(cid) is True
    assert repo.get_conversation(cid) is None


def test_streaming_utf8_partial_chunks_and_cancellation_lock_release(tmp_path: Path, monkeypatch):
    # Verify OllamaProvider.stream_chat handles split multi-byte UTF-8 + split NDJSON lines cleanly
    import httpx

    raw = (
        '{"message":{"content":"Price: \u20ac50 "},"done":false}\n'
        '{"message":{"content":"\u2705 done"},"done":true,"eval_count":4,"eval_duration":100000000}\n'
    ).encode("utf-8")
    # Slice inside € (bytes) and inside JSON keys deliberately
    split_chunks = [raw[:27], raw[27:30], raw[30:55], raw[55:]]

    class FakeStreamResp:
        def raise_for_status(self): ...
        def iter_bytes(self):
            for c in split_chunks:
                yield c
        def __enter__(self): return self
        def __exit__(self, *args): ...

    class FakeClient:
        def stream(self, *args, **kwargs): return FakeStreamResp()
        def __enter__(self): return self
        def __exit__(self, *args): ...

    prov = OllamaProvider()
    monkeypatch.setattr(prov, "_client", lambda **kw: FakeClient())

    registry = ActiveGenerationRegistry(max_concurrent=1)
    repo = ConversationRepository(tmp_path / "stream.db")
    conv = repo.create_conversation(model_id="qwen2.5:3b")
    cid = conv["conversation_id"]
    u = repo.append_message(cid, "user", "Stream utf8 test")

    events = list(
        stream_chat_events(
            provider=prov,
            registry=registry,
            config=LLMConfig(),
            user_message="Stream utf8 test",
            conversation_repo=repo,
            conversation_id=cid,
            parent_message_id=u["message_id"],
        )
    )
    deltas = [json.loads(e.split("data: ", 1)[1])["text"] for e in events if e.startswith("event: delta")]
    assert "".join(deltas) == "Price: €50 ✅ done"
    assert registry.status()["busy"] is False  # Lock cleanly released

    # Verify simulated cancellation triggers partial persistence + releases semaphore
    class CancelMidStreamProvider(OllamaProvider):
        def stream_chat(self, model_id, messages, params, cancel_event=None):
            yield {"message": {"content": "Partial answer "}, "done": False}
            if cancel_event:
                cancel_event.set()
            yield {"message": {"content": "should not emit"}, "done": False}

    cancel_events = list(
        stream_chat_events(
            provider=CancelMidStreamProvider(),
            registry=registry,
            config=LLMConfig(),
            user_message="Cancel test",
            conversation_repo=repo,
            conversation_id=cid,
            parent_message_id=u["message_id"],
        )
    )
    assert any(e.startswith("event: cancelled") for e in cancel_events)
    assert registry.status()["busy"] is False
    saved = repo.get_conversation_with_messages(cid)["messages"][-1]
    assert saved["completion_status"] == "cancelled"
    assert "Partial answer" in saved["content"]
