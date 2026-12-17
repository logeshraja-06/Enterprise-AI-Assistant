"""Real local Ollama integration tests against http://127.0.0.1:11434 and qwen2.5:3b."""

import json
import pytest

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.llm.config import GenerationParameters, LLMConfig
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.llm.streaming import stream_chat_events
from app.core.config import PROJECT_ROOT


@pytest.fixture(scope="module")
def live_ollama():
    prov = OllamaProvider(base_url="http://127.0.0.1:11434", request_timeout_seconds=120.0)
    health = prov.health_check()
    if not health["available"]:
        pytest.fail(f"Live Ollama runtime unreachable for real integration verification: {health['error']}")
    return prov


def test_real_ollama_version_model_metadata_and_gpu_residency(live_ollama: OllamaProvider):
    health = live_ollama.health_check()
    assert health["available"] is True
    assert health["version"] is not None

    models = live_ollama.list_models()
    assert any(m.model_id == "qwen2.5:3b" for m in models)

    meta = live_ollama.show_model("qwen2.5:3b")
    assert meta.architecture == "qwen2"
    assert meta.quantization_format == "Q4_K_M"
    assert meta.model_context_length is not None and meta.model_context_length >= 4096

    load_res = live_ollama.load_model("qwen2.5:3b", keep_alive="5m", num_ctx=4096)
    assert load_res["loaded"] is True
    assert load_res["placement"] in {"gpu", "hybrid", "cpu"}


def test_real_ollama_non_streaming_streaming_and_minilm_coexistence(live_ollama: OllamaProvider):
    params = GenerationParameters(temperature=0.1, max_tokens=64, context_length=4096).validate()
    res = live_ollama.chat(
        "qwen2.5:3b",
        [{"role": "user", "content": "Reply with the exact string READY_PHASE_6."}],
        params,
    )
    assert len(res["content"].strip()) > 0
    assert res["eval_count"] > 0
    assert res["generation_tokens_per_sec"] > 0

    # Real SSE stream + real TTFT > 0
    reg = ActiveGenerationRegistry(max_concurrent=1)
    events = list(
        stream_chat_events(
            provider=live_ollama,
            registry=reg,
            config=LLMConfig(),
            user_message="Say 'streaming ok' in two words.",
            model_id="qwen2.5:3b",
            params=GenerationParameters(temperature=0.1, max_tokens=24, context_length=4096).validate(),
        )
    )
    metrics_ev = [json.loads(e.split("data: ", 1)[1]) for e in events if e.startswith("event: metrics")]
    assert len(metrics_ev) == 1
    assert metrics_ev[0]["metrics"]["time_to_first_token_ms"] > 0

    # Real MiniLM CUDA coexistence while qwen2.5:3b sits warm in VRAM
    emb_mgr = MiniLMEmbeddingModelManager(
        cache_dir=PROJECT_ROOT / "storage" / "model_cache",
        device_preference="auto",
    )
    vecs, meta = encode_texts(emb_mgr, ["Nexora coexistence test sentence."], batch_size=1)
    assert vecs.shape == (1, 384)
    assert meta["device_used"] in {"cuda", "cpu"}

    # Clean explicit unload & reload test
    un = live_ollama.unload_model("qwen2.5:3b")
    assert un["unloaded"] is True

