"""Mocked FastAPI API tests for Phase 6 LLM routes, error mapping, concurrency & conversations."""

from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from fastapi.testclient import TestClient
import pytest

from ai.llm.config import GenerationParameters
from ai.llm.models import LLMModelMetadata
from ai.llm.provider import BaseLLMProvider, LLMProviderError
from app.core.config import Settings, get_settings
from app.main import create_app
from app.services import llm_service


class MockOllamaProvider(BaseLLMProvider):
    provider_name = "ollama"

    def __init__(self, fail_mode: Optional[str] = None, slow_seconds: float = 0.0) -> None:
        self.fail_mode = fail_mode
        self.slow_seconds = slow_seconds
        self.loaded = True

    def health_check(self) -> Dict[str, Any]:
        if self.fail_mode == "unavailable":
            return {
                "available": False,
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "version": None,
                "installed_models_count": 0,
                "loaded_models_count": 0,
                "latency_ms": 1.2,
                "error": "Connection refused",
            }
        return {
            "available": True,
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "version": "0.40.22",
            "installed_models_count": 1,
            "loaded_models_count": 1 if self.loaded else 0,
            "latency_ms": 2.1,
            "error": None,
        }

    def list_models(self) -> List[LLMModelMetadata]:
        if self.fail_mode == "unavailable":
            raise LLMProviderError("OLLAMA_UNAVAILABLE", "Ollama offline", 503)
        return [
            LLMModelMetadata(
                model_id="qwen2.5:3b",
                name="qwen2.5",
                tag="3b",
                digest="sha256:mockdigest1234",
                size_bytes=1929912420,
                size_gb=1.797,
                family="qwen2",
                architecture="qwen2",
                parameter_count="3.09B",
                parameter_count_billions=3.09,
                quantization_format="Q4_K_M",
                loaded=self.loaded,
                placement="gpu" if self.loaded else "unloaded",
                vram_bytes=2100000000 if self.loaded else None,
                ram_bytes=0 if self.loaded else None,
            )
        ]

    def show_model(self, model_id: str) -> LLMModelMetadata:
        if model_id != "qwen2.5:3b":
            raise LLMProviderError("LLM_MODEL_NOT_FOUND", f"Model '{model_id}' not installed", 404)
        meta = self.list_models()[0]
        meta.model_context_length = 32768
        meta.effective_runtime_context = 4096
        meta.capabilities = ["completion", "tools"]
        meta.license_name = "Apache License 2.0"
        meta.details = {"block_count": 36, "attention_head_count": 16, "attention_head_count_kv": 2, "embedding_length": 2048}
        return meta

    def list_running_models(self) -> List[Dict[str, Any]]:
        if not self.loaded:
            return []
        return [{"name": "qwen2.5:3b", "placement": "gpu", "size_bytes": 2100000000, "size_vram_bytes": 2100000000, "size_ram_bytes": 0, "context_length": 4096}]

    def load_model(self, model_id: str, keep_alive: str = "5m", num_ctx: int = 4096) -> Dict[str, Any]:
        self.loaded = True
        return {"model_id": model_id, "loaded": True, "load_duration_ms": 145.0, "wall_time_ms": 150.0, "placement": "gpu", "vram_bytes": 2100000000, "ram_bytes": 0, "keep_alive": keep_alive}

    def unload_model(self, model_id: str) -> Dict[str, Any]:
        self.loaded = False
        return {"model_id": model_id, "unloaded": True, "wall_time_ms": 12.0}

    def chat(self, model_id: str, messages: List[Dict[str, str]], params: GenerationParameters, cancel_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        if self.fail_mode == "unavailable":
            raise LLMProviderError("OLLAMA_UNAVAILABLE", "Ollama offline", 503)
        if self.fail_mode == "timeout":
            raise LLMProviderError("LLM_REQUEST_TIMEOUT", "Upstream Ollama timed out", 504)
        if self.slow_seconds > 0:
            time.sleep(self.slow_seconds)
        last_user = messages[-1]["content"]
        return {
            "content": f"Mocked response for: {last_user[:40]}",
            "done_reason": "stop",
            "prompt_eval_count": 28,
            "eval_count": 14,
            "total_duration_ms": 240.0,
            "load_duration_ms": 2.0,
            "prompt_eval_duration_ms": 40.0,
            "eval_duration_ms": 190.0,
            "prompt_tokens_per_sec": 700.0,
            "generation_tokens_per_sec": 73.68,
        }

    def stream_chat(self, model_id: str, messages: List[Dict[str, str]], params: GenerationParameters, cancel_event: Optional[threading.Event] = None) -> Iterator[Dict[str, Any]]:
        if self.fail_mode == "unavailable":
            raise LLMProviderError("OLLAMA_UNAVAILABLE", "Ollama offline", 503)
        for token in ["Hello ", "from ", "mock ", "stream."]:
            if cancel_event and cancel_event.is_set():
                return
            yield {"message": {"content": token}, "done": False}
        yield {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 24,
            "eval_count": 4,
            "total_duration": 180_000_000,
            "load_duration": 1_000_000,
            "prompt_eval_duration": 20_000_000,
            "eval_duration": 150_000_000,
        }

    def generate(self, model_id: str, prompt: str, system: Optional[str], params: GenerationParameters, cancel_event: Optional[threading.Event] = None) -> Dict[str, Any]:
        return self.chat(model_id, [{"role": "user", "content": prompt}], params, cancel_event)


@pytest.fixture()
def mocked_llm_client(tmp_path: Path, monkeypatch):
    mock_prov = MockOllamaProvider()
    monkeypatch.setattr(llm_service, "get_llm_provider", lambda settings: mock_prov)

    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True)
    test_settings = Settings(storage_dir_override=str(storage_dir))
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        yield client, mock_prov


def test_llm_routes_conversations_streaming_and_error_states(mocked_llm_client):
    client, mock_prov = mocked_llm_client

    # Model status & inspection
    st = client.get("/api/llm/status")
    assert st.status_code == 200
    assert st.json()["version"] == "0.40.22"

    models = client.get("/api/llm/models")
    assert models.status_code == 200
    assert models.json()["installed_models"][0]["quantization_format"] == "Q4_K_M"

    detail = client.get("/api/llm/models/qwen2.5:3b")
    assert detail.status_code == 200
    assert detail.json()["details"]["block_count"] == 36

    missing = client.get("/api/llm/models/nonexistent:9b")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "LLM_MODEL_NOT_FOUND"

    # Unload & Load
    assert client.post("/api/llm/models/unload", json={"model_id": "qwen2.5:3b"}).json()["unloaded"] is True
    assert client.post("/api/llm/models/load", json={"model_id": "qwen2.5:3b"}).json()["loaded"] is True

    # Non-streaming generate & parameter validation
    gen = client.post("/api/llm/generate", json={"prompt": "Explain KV cache."})
    assert gen.status_code == 200
    assert gen.json()["metrics"]["eval_count"] == 14

    bad_param = client.post("/api/llm/generate", json={"prompt": "Hi", "params": {"temperature": 5.0}})
    assert bad_param.status_code == 422

    # Conversations CRUD + streaming chat + regeneration + rename + delete
    c = client.post("/api/conversations", json={"model_id": "qwen2.5:3b"}).json()
    cid = c["conversation_id"]

    with client.stream(
        "POST",
        "/api/llm/chat/stream",
        json={"conversation_id": cid, "message": "Hello stream"},
    ) as s_resp:
        assert s_resp.status_code == 200
        body = "".join(s_resp.iter_text())
        assert "event: started" in body
        assert "event: delta" in body
        assert "event: metrics" in body
        assert "event: done" in body

    conv_detail = client.get(f"/api/conversations/{cid}").json()
    assert len(conv_detail["messages"]) == 2
    assert conv_detail["messages"][1]["content"] == "Hello from mock stream."
    asst_id = conv_detail["messages"][1]["message_id"]

    # Regenerate assistant response cleanly
    regen = client.post(
        "/api/llm/chat",
        json={"conversation_id": cid, "message": "Regenerate", "regenerate_message_id": asst_id},
    )
    assert regen.status_code == 200
    conv_after = client.get(f"/api/conversations/{cid}").json()
    assert len(conv_after["messages"]) == 2  # Still 1 user + 1 active assistant turn

    # Rename via PATCH and Delete
    patched = client.patch(f"/api/conversations/{cid}", json={"title": "Renamed Study"})
    assert patched.status_code == 200 and patched.json()["title"] == "Renamed Study"
    assert client.delete(f"/api/conversations/{cid}").status_code == 200
    assert client.get(f"/api/conversations/{cid}").status_code == 404

    # Error states: Ollama unavailable (503) & Timeout (504)
    mock_prov.fail_mode = "unavailable"
    assert client.post("/api/llm/generate", json={"prompt": "Hi"}).status_code == 503
    mock_prov.fail_mode = "timeout"
    assert client.post("/api/llm/generate", json={"prompt": "Hi"}).status_code == 504


def test_concurrency_guard_returns_429_when_busy(mocked_llm_client):
    client, mock_prov = mocked_llm_client
    mock_prov.slow_seconds = 0.5

    results = []

    def fire():
        r = client.post("/api/llm/generate", json={"prompt": "Concurrency probe"})
        results.append(r.status_code)

    t1 = threading.Thread(target=fire)
    t2 = threading.Thread(target=fire)
    t1.start()
    time.sleep(0.08)
    t2.start()
    t1.join()
    t2.join()

    assert sorted(results) == [200, 429]

