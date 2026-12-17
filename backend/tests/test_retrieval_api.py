"""Isolated end-to-end Phase 5 FastAPI route, lifecycle auto-sync, evaluation & regression tests."""

from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.main import create_app


@pytest.fixture()
def isolated_retrieval_client(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    (storage_dir / "documents").mkdir(parents=True)

    # Copy all 8 Nexora PDFs so sample ingest + chunk + embed + index + 36-Q evaluation run cleanly
    real_docs_dir = PROJECT_ROOT / "storage" / "documents"
    for pdf in sorted(real_docs_dir.glob("*.pdf")):
        shutil.copy2(pdf, storage_dir / "documents" / pdf.name)

    test_settings = Settings(
        storage_dir_override=str(storage_dir),
        embedding_device_preference="auto",
        embedding_batch_size=16,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        yield client, test_settings, storage_dir


def test_retrieval_api_end_to_end_and_lifecycle_sync(isolated_retrieval_client):
    client, _, _ = isolated_retrieval_client

    # Initial status before ingestion
    st0 = client.get("/api/retrieval/status")
    assert st0.status_code == 200
    assert st0.json()["telemetry_disabled"] is True
    assert st0.json()["index_ready"] is False

    # Upload an isolated Markdown file -> ingest -> chunk -> embed -> index sync
    md_bytes = (
        b"# POL-TEST-900: Contractor Equipment Rules\n\n"
        b"Contractors must return Nexora hardware within 48 hours of project completion.\n"
    )
    up = client.post(
        "/api/documents/upload",
        files=[("files", ("contractor_rules.md", md_bytes, "text/markdown"))],
    )
    assert up.status_code == 200
    uploaded_doc_id = up.json()["results"][0]["document"]["document_id"]

    # Also ingest copied sample PDFs, chunk corpus, generate embeddings
    assert client.post("/api/documents/ingest-samples").status_code == 200
    assert client.post("/api/chunks/generate", json={"strategy": "structure_aware"}).status_code == 200
    gen_emb = client.post("/api/embeddings/generate", json={"device_preference": "auto"})
    assert gen_emb.status_code == 200
    total_active_embs = gen_emb.json()["total_eligible_chunks"]
    assert total_active_embs > 1

    # Sync ChromaDB index explicitly
    sync_res = client.post("/api/retrieval/index/sync", json={"job_type": "api_test_sync"})
    assert sync_res.status_code == 200
    assert sync_res.json()["chroma_vector_count"] == total_active_embs

    # Collections & stats endpoints
    cols = client.get("/api/retrieval/collections")
    assert cols.status_code == 200
    assert len(cols.json()["collections"]) == 1

    idx_stats = client.get("/api/retrieval/index/stats")
    assert idx_stats.status_code == 200
    assert idx_stats.json()["in_sync"] is True
    assert idx_stats.json()["roundtrip_verification"]["consistent"] is True

    # Semantic search + exact search + compare endpoints
    search_res = client.post(
        "/api/retrieval/search",
        json={"query": "hardware return 48 hours contractors", "top_k": 3},
    )
    assert search_res.status_code == 200
    s_data = search_res.json()
    assert s_data["result_count"] >= 1
    assert s_data["results"][0]["document_id"] == uploaded_doc_id

    exact_res = client.post(
        "/api/retrieval/exact-search",
        json={"query": "hardware return 48 hours contractors", "top_k": 3},
    )
    assert exact_res.status_code == 200

    cmp_res = client.post(
        "/api/retrieval/compare",
        json={"query": "hardware return 48 hours contractors", "top_k": 3},
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["agreement"]["topk_recall_agreement"] == pytest.approx(1.0)

    # Unsupported metadata filter field rejected with 400
    bad_filter = client.post(
        "/api/retrieval/search",
        json={"query": "hardware", "filters": {"secret_column": "x"}},
    )
    assert bad_filter.status_code == 400
    assert bad_filter.json()["error"]["code"] == "UNSUPPORTED_FILTER_FIELD"

    # Regenerate chunks with fixed_size -> automatic vector sync updates ChromaDB safely!
    regen = client.post(
        f"/api/documents/{uploaded_doc_id}/chunks/regenerate",
        json={"strategy": "fixed_size"},
    )
    assert regen.status_code == 200
    after_regen_stats = client.get("/api/retrieval/status").json()
    assert after_regen_stats["in_sync"] is True

    # Delete uploaded document -> auto-sync removes its vectors from ChromaDB cleanly
    del_res = client.delete(f"/api/documents/{uploaded_doc_id}")
    assert del_res.status_code == 200
    after_del_search = client.post(
        "/api/retrieval/search",
        json={"query": "hardware return 48 hours contractors", "top_k": 5},
    )
    assert all(r["document_id"] != uploaded_doc_id for r in after_del_search.json()["results"])

    # Rebuild endpoint restores active vectors cleanly
    reb = client.post("/api/retrieval/index/rebuild")
    assert reb.status_code == 200
    assert reb.json()["status"] == "completed"


def test_retrieval_evaluation_and_benchmark_endpoints(isolated_retrieval_client):
    client, _, _ = isolated_retrieval_client
    assert client.post("/api/documents/ingest-samples").status_code == 200
    assert client.post("/api/chunks/generate", json={"strategy": "structure_aware"}).status_code == 200
    assert client.post("/api/embeddings/generate", json={"device_preference": "auto"}).status_code == 200
    assert client.post("/api/retrieval/index/sync", json={}).status_code == 200

    qs = client.get("/api/retrieval/evaluation/questions")
    assert qs.status_code == 200
    assert qs.json()["total_questions"] == 36

    ev_run = client.post(
        "/api/retrieval/evaluation/run",
        json={"ks": [1, 3, 5], "include_chunking_ablation": False},
    )
    assert ev_run.status_code == 200
    ev_data = ev_run.json()
    assert "by_k" in ev_data["answerable_metrics"]
    assert ev_data["dataset_summary"]["answerable_count"] == 24

    latest = client.get("/api/retrieval/evaluation/results")
    assert latest.status_code == 200
    assert latest.json()["has_results"] is True

    bench = client.post(
        "/api/retrieval/benchmark",
        json={"repetitions": 2, "include_synthetic_scaling": True, "synthetic_sizes": [100]},
    )
    assert bench.status_code == 200
    b_data = bench.json()
    assert b_data["vector_search_latency"]["chroma_hnsw_median_ms"] >= 0.0
    assert len(b_data["synthetic_scaling"]) == 1
