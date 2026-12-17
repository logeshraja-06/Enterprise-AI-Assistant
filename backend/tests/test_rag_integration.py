"""Phase 7 live end-to-end RAG integration tests against real SQLite, ChromaDB & Ollama Qwen2.5."""

from fastapi.testclient import TestClient

from app.main import app


def test_real_rag_status_flag_and_end_to_end_grounded_conversation():
    with TestClient(app) as client:
        sys_info = client.get("/api/system/info").json()
        assert sys_info["feature_flags"]["company_policy_assistant_enabled"] is True
        assert sys_info["feature_flags"]["rag_pipeline_enabled"] is True

        rag_st = client.get("/api/rag/status")
        assert rag_st.status_code == 200
        assert rag_st.json()["rag_ready"] is True
        assert rag_st.json()["indexed_vectors"] == 54

        # Create real conversation & test answerable + conversational follow-up + persistence
        conv = client.post("/api/conversations", json={"title": "RAG Integration Test", "template_id": "rag_policy_assistant"}).json()
        conv_id = conv["conversation_id"]
        try:
            r1 = client.post(
                "/api/rag/ask",
                json={
                    "question": "How many Paid Time Off (PTO) days do full-time Nexora employees receive per calendar year?",
                    "conversation_id": conv_id,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["status"] == "answered" and d1["verified"] is True
            assert "20" in d1["answer"]
            assert any(c["policy_id"] == "POL-HR-001" for c in d1["citations"])

            r2 = client.post(
                "/api/rag/ask",
                json={
                    "question": "How many of those unused days can I carry forward to next year?",
                    "conversation_id": conv_id,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["query_analysis"]["was_rewritten"] is True
            assert "5" in d2["answer"] or "March 31" in d2["answer"]

            # Reload conversation to verify persisted RAG citations metadata
            detail = client.get(f"/api/conversations/{conv_id}")
            assert detail.status_code == 200
            asst_msgs = [m for m in detail.json()["messages"] if m["role"] == "assistant"]
            assert len(asst_msgs) == 2
            assert asst_msgs[0]["rag"]["rag_status"] == "answered"
            assert len(asst_msgs[0]["rag"]["citations"]) >= 1

            # Verify unsupported query abstains honestly
            r_unans = client.post(
                "/api/rag/ask",
                json={"question": "Does Nexora offer paid pet bereavement leave if an employee's dog passes away?"},
            )
            assert r_unans.status_code == 200
            assert r_unans.json()["status"] == "insufficient_evidence"
        finally:
            client.delete(f"/api/conversations/{conv_id}")

