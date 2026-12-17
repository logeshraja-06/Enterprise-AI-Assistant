"""Isolated end-to-end Phase 3 chunking, lifecycle, and API tests."""

from pathlib import Path
import shutil

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from fpdf import FPDF
import io
import pytest

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.main import create_app


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    pdf = FPDF()
    for text in pages_text:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.core_properties.title = "Security Handbook"
    doc.add_heading("1. Password Policy", level=1)
    doc.add_paragraph(
        "POL-SEC-001: Passwords must be 14+ characters and must NEVER be shared."
    )
    doc.add_heading("2. Incident SLA", level=1)
    doc.add_paragraph("Report lost laptops within 1 hour to security@nexora-tech.example.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def isolated_chunk_client(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    (storage_dir / "documents").mkdir(parents=True)

    real_docs_dir = PROJECT_ROOT / "storage" / "documents"
    for pdf_file in real_docs_dir.glob("*.pdf"):
        shutil.copy2(pdf_file, storage_dir / "documents" / pdf_file.name)

    test_settings = Settings(
        storage_dir_override=str(storage_dir),
        max_upload_file_size_mb=5,
        max_upload_batch_size=10,
    )
    test_app = create_app()
    test_app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(test_app) as c:
        yield c, test_settings


def test_tokenizer_endpoints_and_preview_isolation(isolated_chunk_client):
    client, _ = isolated_chunk_client

    info = client.get("/api/nlp/tokenizer/info")
    assert info.status_code == 200
    assert info.json()["vocab_size"] == 30522
    assert info.json()["embedding_effective_max_length"] == 256

    tok = client.post(
        "/api/nlp/tokenize",
        json={
            "text": "POL-HR-001: Employees must NOT exceed $50/day (100% rule).",
            "include_special_tokens": False,
            "include_padding_truncation_demo": True,
            "demo_max_length": 10,
        },
    )
    assert tok.status_code == 200
    assert tok.json()["token_count"] > 10
    assert tok.json()["padding_truncation_demo"]["truncated"] is True

    # Preview must remain completely isolated (0 rows persisted in DB)
    prev = client.post(
        "/api/chunks/preview",
        json={
            "text": "1. Leave Policy\nEmployees get 20 PTO days.\n\n2. Sick Leave\n10 sick days available.",
            "title": "Preview Doc",
            "strategy": "structure_aware",
            "chunk_size_tokens": 100,
            "chunk_overlap_tokens": 15,
            "min_chunk_tokens": 10,
        },
    )
    assert prev.status_code == 200
    p_data = prev.json()
    assert p_data["preview_only"] is True
    assert p_data["persisted"] is False
    assert len(p_data["chunks"]) == 2
    assert client.get("/api/chunks/stats").json()["active_chunks"] == 0

    # Invalid chunk config rejected cleanly
    bad = client.post(
        "/api/chunks/preview",
        json={
            "text": "Test",
            "strategy": "fixed_size",
            "chunk_size_tokens": 40,
            "chunk_overlap_tokens": 40,
            "min_chunk_tokens": 10,
        },
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "INVALID_CHUNK_CONFIG"


def test_deterministic_ids_idempotent_generation_regeneration_and_compare(
    isolated_chunk_client,
):
    client, _ = isolated_chunk_client

    # Ingest 8 sample policies into isolated DB
    ing = client.post("/api/documents/ingest-samples")
    assert ing.status_code == 200
    assert ing.json()["newly_ingested"] == 8

    # Generate chunks (run 1)
    g1 = client.post(
        "/api/chunks/generate",
        json={
            "strategy": "structure_aware",
            "chunk_size_tokens": 200,
            "chunk_overlap_tokens": 30,
            "min_chunk_tokens": 40,
        },
    )
    assert g1.status_code == 200
    assert g1.json()["newly_chunked_documents"] == 8
    total_chunks = g1.json()["total_chunks"]
    assert total_chunks > 20

    # Idempotent run 2 skips all 8
    g2 = client.post(
        "/api/chunks/generate",
        json={
            "strategy": "structure_aware",
            "chunk_size_tokens": 200,
            "chunk_overlap_tokens": 30,
            "min_chunk_tokens": 40,
        },
    )
    assert g2.status_code == 200
    assert g2.json()["newly_chunked_documents"] == 0
    assert g2.json()["skipped_idempotent_documents"] == 8

    # Listing, pagination, filtering, and single chunk retrieval
    listed = client.get("/api/chunks?page=1&page_size=5&policy_id=POL-HR-001")
    assert listed.status_code == 200
    l_data = listed.json()
    assert l_data["total"] >= 5
    first_chunk = l_data["items"][0]
    assert first_chunk["policy_id"] == "POL-HR-001"
    assert first_chunk["encoded_token_count"] <= 256

    one = client.get(f"/api/chunks/{first_chunk['chunk_id']}")
    assert one.status_code == 200
    assert one.json()["chunk_id"] == first_chunk["chunk_id"]

    # Deterministic chunk ID check: regenerate with same config -> identical chunk IDs
    doc_id = first_chunk["document_id"]
    regen_same = client.post(
        f"/api/documents/{doc_id}/chunks/regenerate",
        json={
            "strategy": "structure_aware",
            "chunk_size_tokens": 200,
            "chunk_overlap_tokens": 30,
            "min_chunk_tokens": 40,
        },
    )
    assert regen_same.status_code == 200
    after_same = client.get(f"/api/documents/{doc_id}/chunks").json()["chunks"]
    assert after_same[0]["chunk_id"] == first_chunk["chunk_id"]

    # Regenerate with recursive strategy -> updates active chunks cleanly
    regen_rec = client.post(
        f"/api/documents/{doc_id}/chunks/regenerate",
        json={
            "strategy": "recursive",
            "chunk_size_tokens": 200,
            "chunk_overlap_tokens": 30,
            "min_chunk_tokens": 40,
        },
    )
    assert regen_rec.status_code == 200
    doc_chunks = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert doc_chunks["active_run"]["strategy"] == "recursive"
    assert all(c["chunking_strategy"] == "recursive" for c in doc_chunks["chunks"])

    # Strategy comparison endpoint across single document
    cmp = client.post(
        "/api/chunks/compare-strategies",
        json={
            "chunk_size_tokens": 200,
            "chunk_overlap_tokens": 30,
            "min_chunk_tokens": 40,
            "document_id": doc_id,
        },
    )
    assert cmp.status_code == 200
    strats = {s["strategy"]: s for s in cmp.json()["strategies"]}
    assert set(strats.keys()) == {"fixed_size", "recursive", "structure_aware"}
    assert all(s["token_limit_violations"] == 0 for s in strats.values())


def test_reprocess_invalidation_deletion_cascade_and_docx_refs(
    isolated_chunk_client,
):
    client, _ = isolated_chunk_client

    # Upload DOCX (no fabricated page numbers, section refs preserved)
    r_up = client.post(
        "/api/documents/upload",
        files=[
            (
                "files",
                (
                    "security.docx",
                    _make_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            )
        ],
    )
    assert r_up.status_code == 200
    doc_id = r_up.json()["results"][0]["document"]["document_id"]

    # Generate chunks for uploaded DOCX
    gen = client.post(
        "/api/chunks/generate",
        json={"strategy": "structure_aware", "document_ids": [doc_id]},
    )
    assert gen.status_code == 200
    dc = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert dc["chunk_status"] == "CHUNKED"
    assert dc["total_chunks"] >= 2
    assert all(c["source_page_numbers"] == [] for c in dc["chunks"])
    assert any("Password" in (c["section_heading"] or "") for c in dc["chunks"])

    # Reprocess document -> must mark existing chunks STALE and inactive!
    rep = client.post(f"/api/documents/{doc_id}/reprocess")
    assert rep.status_code == 200
    dc_after_rep = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert dc_after_rep["chunk_status"] == "STALE"
    assert dc_after_rep["stale_chunk_count"] >= 2
    assert dc_after_rep["total_chunks"] == 0

    # Delete uploaded document -> cascades to delete all chunk_runs & document_chunks
    chk_id = dc["chunks"][0]["chunk_id"]
    d_del = client.delete(f"/api/documents/{doc_id}")
    assert d_del.status_code == 200
    assert client.get(f"/api/chunks/{chk_id}").status_code == 404


def test_chunks_persist_across_restart(tmp_path: Path):
    storage_dir = tmp_path / "restart_chunks_storage"
    (storage_dir / "documents").mkdir(parents=True)

    s1 = Settings(storage_dir_override=str(storage_dir))
    app1 = create_app()
    app1.dependency_overrides[get_settings] = lambda: s1
    with TestClient(app1) as c1:
        up = c1.post(
            "/api/documents/upload",
            files=[("files", ("p.pdf", _make_pdf_bytes(["POL-RST-001: Leave is 20 days."]), "application/pdf"))],
        )
        doc_id = up.json()["results"][0]["document"]["document_id"]
        c1.post("/api/chunks/generate", json={"document_ids": [doc_id]})

    s2 = Settings(storage_dir_override=str(storage_dir))
    app2 = create_app()
    app2.dependency_overrides[get_settings] = lambda: s2
    with TestClient(app2) as c2:
        dc = c2.get(f"/api/documents/{doc_id}/chunks")
        assert dc.status_code == 200
        assert dc.json()["chunk_status"] == "CHUNKED"
        assert dc.json()["total_chunks"] == 1
        assert dc.json()["chunks"][0]["source_page_numbers"] == [1]

