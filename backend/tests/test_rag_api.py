"""Phase 7 FastAPI endpoint tests (mocked/isolated DB — does not alter canonical corpus)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from ai.rag.models import EvidenceItem
from app.core.config import Settings, get_settings
from app.main import app


def test_rag_config_validation_evaluation_questions_and_mocked_endpoints(tmp_path):
    temp_settings = Settings(storage_dir_override=str(tmp_path / "storage"))
    app.dependency_overrides[get_settings] = lambda: temp_settings

    fake_e1 = EvidenceItem("E1", "chk_1", "doc_1", "POL-HR-001", "Employee Leave Policy", "v2.1", "HR", "2. PTO", [1], 1, "Employees receive 20 PTO days per year.", 0.85, 1, "hash1", "eh1", "rev", "1.0")

    class _FakeSearch:
        def search(self, query, top_k=5, filters=None, similarity_threshold=None):
            return {"results": [fake_e1], "query_meta": {"token_count": 6}, "retrieval_config": {"top_k": top_k}, "latency_ms": {"end_to_end_ms": 3.0}}

    class _FakeProvider:
        def health_check(self): return {"available": True, "version": "0.40.22"}
        def list_models(self): return []
        def list_running_models(self): return []
        def chat(self, model_id, messages, params, cancel_event=None):
            return {"content": "Full-time employees receive 20 PTO days [E1].", "prompt_eval_count": 30, "eval_count": 12, "total_duration_ms": 15.0}
        def stream_chat(self, model_id, messages, params, cancel_event=None):
            yield {"message": {"content": "Full-time employees receive 20 PTO days [E1]."}, "done": True, "prompt_eval_count": 30, "eval_count": 12}

    try:
        with TestClient(app) as client:
            cfg = client.get("/api/rag/config")
            assert cfg.status_code == 200
            assert cfg.json()["defaults"]["top_k"] == 5

            q_resp = client.get("/api/rag/evaluation/questions")
            assert q_resp.status_code == 200
            assert q_resp.json()["primary_counts"]["total"] == 36
            assert q_resp.json()["challenge_count"] == 10

            # Validation rejects overly long query cleanly with HTTP 422 / 400
            too_long = client.post("/api/rag/ask", json={"question": "x" * 1600})
            assert too_long.status_code == 422

            with patch("app.services.rag_service._build_deps", return_value=(_FakeSearch(), None)), \
                 patch("app.services.llm_service.get_llm_provider", return_value=_FakeProvider()):
                prev = client.post("/api/rag/preview", json={"question": "How many PTO days?"})
                assert prev.status_code == 200
                assert prev.json()["selection_report"]["selected_count"] == 1

                ask = client.post("/api/rag/ask", json={"question": "How many PTO days?"})
                assert ask.status_code == 200
                data = ask.json()
                assert data["status"] == "answered"
                assert data["verified"] is True
                assert data["citations"][0]["policy_id"] == "POL-HR-001"

                runs = client.get("/api/rag/runs")
                assert runs.status_code == 200
                assert runs.json()["total"] >= 1

                run_detail = client.get(f"/api/rag/runs/{data['run_id']}")
                assert run_detail.status_code == 200
                assert run_detail.json()["run_id"] == data["run_id"]

                missing = client.get("/api/rag/runs/rag_does_not_exist")
                assert missing.status_code == 404

                with client.stream("POST", "/api/rag/ask/stream", json={"question": "How many PTO days?"}) as stream_r:
                    assert stream_r.status_code == 200
                    body = "".join(stream_r.iter_text())
                    assert "event: delta" in body
                    assert "event: completed" in body
    finally:
        app.dependency_overrides.clear()

