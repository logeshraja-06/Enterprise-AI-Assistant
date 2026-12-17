"""Comprehensive Phase 2 document ingestion, validation, storage, and API tests.

Uses isolated temporary storage and SQLite databases via dependency overrides
so real repository data is never mutated during tests.
"""

import io
import json
from pathlib import Path
import shutil
import zipfile

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from fpdf import FPDF
from PIL import Image
import pytest
from pypdf import PdfWriter

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.main import create_app


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    pdf = FPDF()
    for text in pages_text:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


def _make_encrypted_pdf_bytes(text: str = "Secret Policy") -> bytes:
    raw = _make_pdf_bytes([text])
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("nexora-secret")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_scanned_pdf_bytes(tmp_path: Path) -> bytes:
    img_path = tmp_path / "scan.png"
    Image.new("RGB", (40, 40), color=(240, 240, 240)).save(img_path)
    pdf = FPDF()
    pdf.add_page()
    pdf.image(str(img_path), x=20, y=20, w=30)
    return bytes(pdf.output())


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.core_properties.title = "Travel Guidelines"
    doc.core_properties.author = "Finance Team"
    doc.add_heading("1. Overview", level=1)
    doc.add_paragraph("Employees must NOT exceed $50 per day for domestic meals.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Daily Limit"
    table.cell(1, 0).text = "Domestic"
    table.cell(1, 1).text = "$50 USD"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def isolated_client(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    (storage_dir / "documents").mkdir(parents=True)

    # Copy the 8 synthetic sample PDFs into the isolated storage for sample ingestion tests
    real_docs_dir = PROJECT_ROOT / "storage" / "documents"
    for pdf_file in real_docs_dir.glob("*.pdf"):
        shutil.copy2(pdf_file, storage_dir / "documents" / pdf_file.name)

    test_settings = Settings(
        storage_dir_override=str(storage_dir),
        max_upload_file_size_mb=1,  # 1 MB threshold for fast oversized test
        max_upload_batch_size=5,
    )

    test_app = create_app()
    test_app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(test_app) as c:
        yield c, test_settings


def test_upload_valid_pdf_docx_txt_markdown_and_content_persistence(isolated_client):
    client, settings = isolated_client

    # 1. Valid PDF upload (2 pages)
    pdf_bytes = _make_pdf_bytes(
        [
            "POL-TST-001 (v1.0)\nPage one says employees receive 20 PTO days.",
            "Page two says employees must NOT share passwords.",
        ]
    )
    r_pdf = client.post(
        "/api/documents/upload",
        files=[("files", ("sample_policy.pdf", pdf_bytes, "application/pdf"))],
    )
    assert r_pdf.status_code == 200
    pdf_doc = r_pdf.json()["results"][0]["document"]
    assert pdf_doc["processing_status"] == "PROCESSED"
    assert pdf_doc["page_count"] == 2
    assert pdf_doc["policy_id"] == "POL-TST-001"
    assert pdf_doc["policy_version"] == "v1.0"

    # Verify PDF page-level metadata & raw/cleaned endpoints
    content_both = client.get(f"/api/documents/{pdf_doc['document_id']}/content?view=both")
    assert content_both.status_code == 200
    c_data = content_both.json()
    assert len(c_data["units"]) == 2
    assert c_data["units"][0]["page_number"] == 1
    assert c_data["units"][1]["page_number"] == 2
    assert "20 PTO days" in c_data["units"][0]["cleaned_text"]
    assert "must NOT share passwords" in c_data["units"][1]["cleaned_text"]

    # Verify raw & cleaned JSON persisted on disk
    assert (settings.storage_processed_dir / "raw" / f"{pdf_doc['document_id']}.json").exists()
    assert (settings.storage_processed_dir / "cleaned" / f"{pdf_doc['document_id']}.json").exists()

    # 2. Valid DOCX upload (verify section references and NO fabricated page numbers)
    docx_bytes = _make_docx_bytes()
    r_docx = client.post(
        "/api/documents/upload",
        files=[
            (
                "files",
                (
                    "travel.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            )
        ],
    )
    assert r_docx.status_code == 200
    docx_doc = r_docx.json()["results"][0]["document"]
    assert docx_doc["file_type"] == "docx"
    assert docx_doc["page_count"] is None  # Never fabricate DOCX page numbers
    assert docx_doc["policy_title"] == "Travel Guidelines"

    docx_prev = client.get(f"/api/documents/{docx_doc['document_id']}/preview")
    assert docx_prev.status_code == 200
    units = docx_prev.json()["units"]
    assert any(u["unit_type"] == "section" and u["section_title"] == "1. Overview" for u in units)
    assert any(u["unit_type"] == "table" and "$50 USD" in u["cleaned_text"] for u in units)
    assert all(u["page_number"] is None for u in units)

    # 3. Valid TXT upload (with UTF-8 BOM)
    txt_bytes = "\ufeffLine one rule.\n\nLine three cannot be ignored.".encode("utf-8")
    r_txt = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.txt", txt_bytes, "text/plain"))],
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["results"][0]["document"]["file_type"] == "txt"

    # 4. Valid Markdown upload
    md_bytes = b"# Remote Work\n\n| Day | Rule |\n| --- | --- |\n| Tue | In Office |\n"
    r_md = client.post(
        "/api/documents/upload",
        files=[("files", ("remote.md", md_bytes, "text/markdown"))],
    )
    assert r_md.status_code == 200
    md_doc = r_md.json()["results"][0]["document"]
    assert md_doc["file_type"] == "markdown"
    md_prev = client.get(f"/api/documents/{md_doc['document_id']}/preview").json()
    assert any(u["unit_type"] == "table" for u in md_prev["units"])


def test_multiple_file_uploads_and_duplicate_detection(isolated_client):
    client, _ = isolated_client

    files = [
        ("files", ("a.txt", b"Policy Alpha content with 10 days leave.", "text/plain")),
        ("files", ("b.md", b"# Policy Beta\n\nNo cash gifts allowed.", "text/markdown")),
    ]
    r1 = client.post("/api/documents/upload", files=files)
    assert r1.status_code == 200
    assert r1.json()["processed_count"] == 2
    assert r1.json()["duplicate_count"] == 0

    # Re-upload identical content under a different filename -> duplicate detected by SHA-256
    r2 = client.post(
        "/api/documents/upload",
        files=[("files", ("a_copy.txt", b"Policy Alpha content with 10 days leave.", "text/plain"))],
    )
    assert r2.status_code == 200
    data2 = r2.json()
    assert data2["duplicate_count"] == 1
    assert data2["processed_count"] == 0
    assert data2["results"][0]["duplicate"] is True


def test_validation_rejects_unsupported_empty_corrupted_encrypted_oversized_and_traversal(
    isolated_client,
):
    client, _ = isolated_client

    # Unsupported file type
    r_unsup = client.post(
        "/api/documents/upload",
        files=[("files", ("script.exe", b"MZ...", "application/octet-stream"))],
    )
    assert r_unsup.status_code == 400
    assert r_unsup.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"

    # Empty file
    r_empty = client.post(
        "/api/documents/upload",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert r_empty.status_code == 400
    assert r_empty.json()["error"]["code"] == "EMPTY_FILE"

    # Corrupted PDF
    r_bad_pdf = client.post(
        "/api/documents/upload",
        files=[("files", ("broken.pdf", b"%PDF-1.4\nnot-real-pdf-body", "application/pdf"))],
    )
    assert r_bad_pdf.status_code == 422
    assert r_bad_pdf.json()["error"]["code"] == "CORRUPTED_FILE"

    # Corrupted DOCX (missing word/document.xml)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("random.txt", "hello")
    r_bad_docx = client.post(
        "/api/documents/upload",
        files=[("files", ("broken.docx", buf.getvalue(), "application/octet-stream"))],
    )
    assert r_bad_docx.status_code == 400
    assert r_bad_docx.json()["error"]["code"] == "CORRUPTED_FILE"

    # Password-protected PDF
    r_enc = client.post(
        "/api/documents/upload",
        files=[("files", ("locked.pdf", _make_encrypted_pdf_bytes(), "application/pdf"))],
    )
    assert r_enc.status_code == 422
    assert r_enc.json()["error"]["code"] == "PASSWORD_PROTECTED_FILE"

    # Oversized file (> 1 MB configured in fixture)
    oversized = b"A" * (1024 * 1024 + 100)
    r_big = client.post(
        "/api/documents/upload",
        files=[("files", ("huge.txt", oversized, "text/plain"))],
    )
    assert r_big.status_code == 400
    assert r_big.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Unsafe filename / path traversal (HTTP upload + direct validator checks)
    for bad_name in ("../../etc/passwd.txt", "..\\secret.pdf", "subdir/evil.txt"):
        r_trav = client.post(
            "/api/documents/upload",
            files=[("files", (bad_name, b"hello world", "text/plain"))],
        )
        assert r_trav.status_code == 400
        assert r_trav.json()["error"]["code"] == "UNSAFE_FILENAME"

    from ai.ingestion.validators import validate_document_bytes

    for unit_bad in ("bad\x00name.txt", "C:\\Windows\\evil.txt"):
        res = validate_document_bytes(unit_bad, b"hello world")
        assert res.is_valid is False
        assert res.error_code == "UNSAFE_FILENAME"


def test_scanned_pdf_detection_marks_ocr_required(isolated_client, tmp_path: Path):
    client, _ = isolated_client
    scanned_bytes = _make_scanned_pdf_bytes(tmp_path)

    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("scanned_scan.pdf", scanned_bytes, "application/pdf"))],
    )
    assert resp.status_code == 200
    doc = resp.json()["results"][0]["document"]
    assert doc["processing_status"] == "OCR_REQUIRED"
    assert any("OCR_REQUIRED" in w for w in doc["extraction_warnings"])


def test_reprocess_safe_delete_and_sample_protection(isolated_client):
    client, settings = isolated_client

    # Upload a TXT file
    r_up = client.post(
        "/api/documents/upload",
        files=[("files", ("reproc.txt", b"Initial   rule  cannot change.", "text/plain"))],
    )
    doc_id = r_up.json()["results"][0]["document"]["document_id"]

    # Reprocess from immutable original
    r_reproc = client.post(f"/api/documents/{doc_id}/reprocess")
    assert r_reproc.status_code == 200
    assert r_reproc.json()["processing_status"] == "PROCESSED"

    # Safe delete removes DB record, processed JSONs, and uploaded file
    r_del = client.delete(f"/api/documents/{doc_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert not (settings.storage_processed_dir / "raw" / f"{doc_id}.json").exists()
    assert not (settings.storage_documents_dir / "uploads" / f"{doc_id}.txt").exists()

    # Ingest 8 sample policies and ensure repeated ingestion is idempotent
    r_s1 = client.post("/api/documents/ingest-samples")
    assert r_s1.status_code == 200
    assert r_s1.json()["total_sample_policies"] == 8
    assert r_s1.json()["newly_ingested"] == 8
    assert r_s1.json()["failed"] == 0

    r_s2 = client.post("/api/documents/ingest-samples")
    assert r_s2.status_code == 200
    assert r_s2.json()["newly_ingested"] == 0
    assert r_s2.json()["already_present_skipped"] == 8

    # Sample policies are protected from deletion
    sample_doc_id = r_s1.json()["documents"][0]["document_id"]
    r_del_sample = client.delete(f"/api/documents/{sample_doc_id}")
    assert r_del_sample.status_code == 403
    assert r_del_sample.json()["error"]["code"] == "PROTECTED_SAMPLE_DOCUMENT"


def test_persistence_across_app_restarts(tmp_path: Path):
    storage_dir = tmp_path / "restart_storage"
    (storage_dir / "documents").mkdir(parents=True)

    settings_run1 = Settings(storage_dir_override=str(storage_dir))
    app1 = create_app()
    app1.dependency_overrides[get_settings] = lambda: settings_run1

    with TestClient(app1) as c1:
        up = c1.post(
            "/api/documents/upload",
            files=[("files", ("persist.txt", b"Persistent policy rule 42.", "text/plain"))],
        )
        assert up.status_code == 200
        doc_id = up.json()["results"][0]["document"]["document_id"]

    # Create a completely fresh FastAPI app instance pointing to the same storage
    settings_run2 = Settings(storage_dir_override=str(storage_dir))
    app2 = create_app()
    app2.dependency_overrides[get_settings] = lambda: settings_run2

    with TestClient(app2) as c2:
        got = c2.get(f"/api/documents/{doc_id}")
        assert got.status_code == 200
        assert got.json()["original_filename"] == "persist.txt"
        content = c2.get(f"/api/documents/{doc_id}/content?view=cleaned")
        assert content.status_code == 200
        assert "Persistent policy rule 42." in content.json()["cleaned_text"]
