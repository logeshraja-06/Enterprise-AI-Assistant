# Phase 2 Backend API Documentation

> **Development Security Note:** Document upload, reprocessing, and deletion APIs are restricted to local development (`http://localhost:5173`) and do **not** claim production security until authentication and role-based authorization are added in a future phase.

All Phase 1 endpoints (`/api/health`, `/api/system/info`, `/api/policies`, `/api/policies/{policy_id}`, `/api/evaluation/questions`, `/docs`, `/redoc`) remain preserved.

---

## Document Ingestion & Management Endpoints (`/api/documents`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/documents/upload` | Multipart upload (`files`) supporting single or multiple PDF, DOCX, TXT, MD files (20 MB/file, 20 files/batch). Checks SHA-256 duplicates. |
| `POST` | `/api/documents/ingest-samples` | Idempotently ingests all 8 canonical Nexora PDFs in `storage/documents/` and returns Markdown comparison audit. |
| `GET` | `/api/documents/stats` | Returns live SQLite counts (total, processed, OCR-required, failed, sample vs. uploaded, pages, raw/cleaned chars, words, by file type). |
| `GET` | `/api/documents` | Paginated list (`page`, `page_size`, `search`, `status`, `file_type`, `source_type`). |
| `GET` | `/api/documents/{document_id}` | Full metadata, timings, extraction warnings, quality checks, and preprocessing operations. |
| `GET` | `/api/documents/{document_id}/content` | Returns extracted text (`?view=raw|cleaned|both`, optional `?page=1`). |
| `GET` | `/api/documents/{document_id}/preview` | Returns unit-by-unit (page or section/table) raw vs. cleaned comparison. |
| `POST` | `/api/documents/{document_id}/reprocess` | Re-runs parsing, cleaning, metadata, and quality checks from the immutable original file. |
| `DELETE` | `/api/documents/{document_id}` | Safely deletes an uploaded document's SQLite rows, processed JSONs, and uploaded file. Rejects `sample_policy` deletion with `403 PROTECTED_SAMPLE_DOCUMENT`. |

---

## Educational NLP Playground Endpoint (`/api/nlp`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/nlp/preprocess` | Accepts `{"text": "...", "simulate_pdf_mode": false}` and runs the exact `ai/ingestion/preprocessing.py` function, returning cleaned text, counts, latency, and operation checklist. |

### Error Envelope Standard
All errors return structured JSON with an `X-Request-ID` header:
```json
{
  "status": "error",
  "error": {
    "code": "PASSWORD_PROTECTED_FILE",
    "message": "PDF 'locked.pdf' is encrypted/password-protected and cannot be ingested without decryption.",
    "details": null,
    "request_id": "06a411a1",
    "timestamp": "2026-12-15T11:56:17+00:00"
  }
}
```

