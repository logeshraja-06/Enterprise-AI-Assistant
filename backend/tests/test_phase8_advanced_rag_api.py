"""Phase 8 FastAPI endpoint tests covering sparse BM25, hybrid RRF, rerank, compare, cache, decomposition & ablation APIs."""

from fastapi.testclient import TestClient

from app.main import app


def test_phase8_advanced_retrieval_status_config_and_search_endpoints():
    with TestClient(app) as client:
        st = client.get("/api/retrieval/advanced/status")
        assert st.status_code == 200
        st_json = st.json()
        assert st_json["sparse_bm25"]["chunk_count"] == 54
        assert "hybrid_reranked" in st_json["modes_available"]

        cfg = client.get("/api/retrieval/advanced/config")
        assert cfg.status_code == 200
        assert cfg.json()["frozen_defaults"]["retrieval_mode"] == "hybrid_reranked"
        assert cfg.json()["frozen_defaults"]["enable_mmr"] is False

        # Validation error on empty query
        bad = client.post("/api/retrieval/sparse/search", json={"query": ""})
        assert bad.status_code in (400, 422)

        # Sparse BM25 exact identifier search
        sp = client.post("/api/retrieval/sparse/search", json={"query": "POL-SEC-001 password 14 characters", "top_k": 5})
        assert sp.status_code == 200
        sp_json = sp.json()
        assert sp_json["mode"] == "sparse_only"
        assert sp_json["results"][0]["policy_id"] == "POL-SEC-001"

        # Hybrid RRF search
        hyb = client.post("/api/retrieval/hybrid/search", json={"query": "home office stipend clawback", "mode": "hybrid_rrf", "top_k": 5})
        assert hyb.status_code == 200
        assert len(hyb.json()["results"]) == 5

        # Cross-Encoder Rerank endpoint
        rer = client.post("/api/retrieval/rerank", json={"query": "Are gift cards under $75 allowed?", "top_k": 3})
        assert rer.status_code == 200
        rer_json = rer.json()
        assert rer_json["results"][0]["policy_id"] == "POL-GOV-001"
        assert "reranker_score" in rer_json["results"][0]

        # 4-way comparison + Phase 5 /compare preserved
        cmp8 = client.post("/api/retrieval/advanced/compare", json={"query": "401k employer match", "top_k": 3})
        assert cmp8.status_code == 200
        assert set(cmp8.json()["comparisons"].keys()) == {"dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranked"}

        cmp5 = client.post("/api/retrieval/compare", json={"query": "401k employer match", "top_k": 3})
        assert cmp5.status_code == 200
        assert "chroma" in cmp5.json() and "exact_numpy" in cmp5.json()

        # Cache stats & clear
        cs = client.get("/api/retrieval/cache/stats")
        assert cs.status_code == 200 and "caches" in cs.json()
        cc = client.post("/api/retrieval/cache/clear")
        assert cc.status_code == 200 and cc.json()["cleared"] is True


def test_phase8_rag_decomposition_preview_and_evaluation_results_endpoints():
    with TestClient(app) as client:
        dec = client.post(
            "/api/rag/query/decompose",
            json={"question": "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately."},
        )
        assert dec.status_code == 200
        assert dec.json()["was_decomposed"] is True
        assert 2 <= len(dec.json()["subqueries"]) <= 3

        prev = client.post(
            "/api/rag/advanced/preview",
            json={"question": "How many Paid Time Off days do full-time employees receive?", "retrieval_mode": "hybrid_reranked"},
        )
        assert prev.status_code == 200
        prev_json = prev.json()
        assert len(prev_json["raw_candidates"]) >= 1
        assert prev_json["selection_report"]["selected_count"] >= 1

        ev = client.get("/api/rag/advanced/evaluation/results")
        assert ev.status_code == 200
        ev_json = ev.json()
        assert ev_json["has_results"] is True
        assert ev_json["frozen_default_config_id"] == "G_full_advanced_multihop"
        assert len(ev_json["primary_retrieval_ablation_a_to_g"]["configurations"]) == 7
        assert ev_json["holdout_12_e2e"]["G_full_advanced_multihop"]["summary"]["mandatory_answerable_correctness"]["numerator"] == 9

