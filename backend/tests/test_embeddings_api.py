"""Isolated end-to-end Phase 4 API, idempotency, persistence, and lifecycle invalidation tests."""

from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.main import create_app


@pytest.fixture()
def isolated_embedding_client(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    (storage_dir / "documents").mkdir(parents=True)

    # Copy 2 small Nexora PDFs so API lifecycle + corpus tests run fast & deterministically
    real_docs_dir = PROJECT_ROOT / "storage" / "documents"
    pdfs = sorted(real_docs_dir.glob("*.pdf"))[:2]
    for pdf_file in pdfs:
        shutil.copy2(pdf_file, storage_dir / "documents" / pdf_file.name)

    test_settings = Settings(
        storage_dir_override=str(storage_dir),
        embedding_device_preference="auto",
        embedding_batch_size=16,
    )
    test_app = create_app()
    test_app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(test_app) as client:
        yield client, test_settings, storage_dir


def test_embedding_playgrounds_and_preview_isolation(isolated_embedding_client):
    client, _, _ = isolated_embedding_client

    status_res = client.get("/api/embeddings/model/status")
    assert status_res.status_code == 200
    assert status_res.json()["model_identifier"] == "sentence-transformers/all-MiniLM-L6-v2"

    info_res = client.get("/api/embeddings/model/info?load=true")
    assert info_res.status_code == 200
    assert info_res.json()["embedding_dimension"] == 384
    assert info_res.json()["total_parameters"] == 22713216

    enc_res = client.post(
        "/api/embeddings/encode",
        json={"texts": ["Employees receive 20 annual PTO days."], "normalize_embeddings": True},
    )
    assert enc_res.status_code == 200
    enc_data = enc_res.json()
    assert enc_data["items"][0]["dimension"] == 384
    assert len(enc_data["items"][0]["vector_values"]) == 384
    assert enc_data["items"][0]["vector_norm"] == pytest.approx(1.0, abs=1e-4)

    # Oversized text rejection (> 256 encoded tokens)
    bad_enc = client.post(
        "/api/embeddings/encode",
        json={"texts": ["compliance security leave rule " * 90]},
    )
    assert bad_enc.status_code == 400
    assert bad_enc.json()["error"]["code"] == "INPUT_EXCEEDS_MAX_SEQ_LENGTH"

    # Transformer inspector
    insp = client.post(
        "/api/embeddings/inspect",
        json={"text": "MFA is mandatory for all Nexora employees."},
    )
    assert insp.status_code == 200
    assert insp.json()["transformer_layer_count"] == 6
    assert insp.json()["last_hidden_state_shape"][2] == 384

    # Pairwise similarity playground
    cmp_res = client.post(
        "/api/embeddings/compare",
        json={
            "text_a": "Employees receive 10 leave days.",
            "text_b": "Employees receive 20 leave days.",
        },
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["cosine_similarity"] > 0.7

    # Preview isolation: no embeddings persisted to SQLite from playground routes
    stats = client.get("/api/embeddings/stats").json()
    assert stats["active_embeddings"] == 0


def test_embedding_corpus_generation_idempotency_lifecycle_and_restart_persistence(
    isolated_embedding_client,
):
    client, test_settings, storage_dir = isolated_embedding_client

    # Upload an isolated test markdown document, chunk it, and generate embeddings
    upload = client.post(
        "/api/documents/upload",
        files=[
            (
                "files",
                (
                    "remote_backup_policy.md",
                    b"# Remote Backup Policy\n\n## 1. Encryption\nAll company backups must use AES-256 encryption.\n\n## 2. Retention\nBackups are retained for 90 calendar days.",
                    "text/markdown",
                ),
            )
        ],
    )
    assert upload.status_code == 200
    doc_id = upload.json()["results"][0]["document"]["document_id"]

    chk = client.post(
        "/api/chunks/generate",
        json={"document_id": doc_id, "strategy": "structure_aware"},
    )
    assert chk.status_code == 200
    assert chk.json()["total_chunks"] >= 1

    gen1 = client.post(
        "/api/embeddings/generate",
        json={"document_id": doc_id, "input_mode": "heading_plus_text", "batch_size": 8},
    )
    assert gen1.status_code == 200
    d1 = gen1.json()
    assert d1["skipped_idempotent"] is False
    assert d1["newly_encoded_chunks"] >= 1
    assert d1["quality_report"]["passed"] is True

    # Repeat call must idempotently reuse unchanged embeddings
    gen2 = client.post(
        "/api/embeddings/generate",
        json={"document_id": doc_id, "input_mode": "heading_plus_text", "batch_size": 8},
    )
    assert gen2.status_code == 200
    assert gen2.json()["skipped_idempotent"] is True
    assert gen2.json()["reused_chunks"] == d1["total_eligible_chunks"]

    # Inspect paginated list, detail, document embeddings, and chunk embedding
    listing = client.get(f"/api/embeddings?document_id={doc_id}&page=1&page_size=20")
    assert listing.status_code == 200
    items = listing.json()["items"]
    assert len(items) == d1["total_eligible_chunks"]
    first_emb_id = items[0]["embedding_id"]
    first_chk_id = items[0]["chunk_id"]

    detail = client.get(f"/api/embeddings/{first_emb_id}")
    assert detail.status_code == 200
    assert len(detail.json()["vector_values"]) == 384

    by_chunk = client.get(f"/api/chunks/{first_chk_id}/embedding")
    assert by_chunk.status_code == 200
    assert by_chunk.json()["embedding_id"] == first_emb_id

    by_doc = client.get(f"/api/documents/{doc_id}/embeddings")
    assert by_doc.status_code == 200
    assert by_doc.json()["total"] == len(items)

    # Check PCA safely handles < 3 points vs >= 3 points
    pca = client.get("/api/embeddings/visualization")
    assert pca.status_code == 200
    assert "available" in pca.json()

    # Lifecycle check 1: Reprocessing document invalidates active chunks & embeddings cleanly
    reproc = client.post(f"/api/documents/{doc_id}/reprocess")
    assert reproc.status_code == 200
    after_reproc = client.get(f"/api/documents/{doc_id}/embeddings")
    assert after_reproc.status_code == 200
    assert after_reproc.json()["total"] == 0

    # Regenerate chunks + embeddings after reprocessing
    client.post("/api/chunks/generate", json={"document_id": doc_id, "strategy": "fixed_size", "chunk_size_tokens": 40, "chunk_overlap_tokens": 5, "min_chunk_tokens": 10})
    regen = client.post(f"/api/documents/{doc_id}/embeddings/regenerate", json={"input_mode": "heading_plus_text"})
    assert regen.status_code == 200
    assert regen.json()["newly_encoded_chunks"] >= 1

    # Lifecycle check 2: Simulated restart (new FastAPI app instance pointing at same tmp_path storage)
    restarted_app = create_app()
    restarted_app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(restarted_app) as c2:
        persisted = c2.get(f"/api/documents/{doc_id}/embeddings")
        assert persisted.status_code == 200
        assert persisted.json()["total"] == regen.json()["total_eligible_chunks"]

        # Lifecycle check 3: Delete document cascades and removes embeddings + orphaned artifacts
        del_res = c2.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200
        stats_after_del = c2.get("/api/embeddings/stats").json()
        assert stats_after_del["active_embeddings"] == 0

    # Verify any saved .npy artifacts still in runs/ (if none exist after cleanup)
    npy_left = list((storage_dir / "embeddings" / "runs").glob("*.npy"))
    assert len(npy_left) == 0
