# Phase 2 Test & Verification Report

All results below reflect real commands executed against the codebase on **Windows 11 / Python 3.10.11 / Node v24.6.0**.

---

## 1. Summary Matrix

| Verification Area | Outcome | Measured Result |
| :--- | :--- | :--- |
| Complete Backend Pytest Suite (`backend/.venv/Scripts/python.exe -m pytest -v`) | **PASSED (20/20)** | 10 Phase 1 tests + 10 Phase 2 tests passed in `4.20s` |
| Frontend Production Build (`npm run build`) | **PASSED** | `vite v5.4.21` transformed `1593` modules in `2.78s` |
| Sample Policy PDF Ingestion & Idempotency (`ingest_samples`) | **PASSED** | Run 1: `8` ingested, `0` failed; Run 2: `0` ingested, `8` duplicates skipped |
| Live FastAPI + Vite HTTP & CORS Verification | **PASSED** | All Phase 1 & Phase 2 endpoints returned `200`, `OPTIONS` CORS `DELETE` allowed, `http://localhost:5173/` returned `200` |
| Automated Browser UI Verification (`browser` subagent) | **BLOCKED** | Chrome DevTools remote debugging not active (`DevToolsActivePort` missing) |

---

## 2. Pytest Breakdown (20/20 Passed)

- **Phase 1 Preserved Tests (10/10):**
  - `tests/test_api.py` (7 tests: health, safe system info, CORS, structured 404, Swagger/OpenAPI, policies, evaluation questions)
  - `tests/test_dataset_consistency.py` (3 tests: 8 PDFs + synthetic notices, cross-policy factual consistency, 36 eval references)
- **Phase 2 Ingestion & API Tests (`tests/test_ingestion_api.py`, 6/6):**
  - `test_upload_valid_pdf_docx_txt_markdown_and_content_persistence` (PDF page metadata, DOCX section/table extraction with `page_count is None`, UTF-8 BOM TXT, Markdown tables, raw/cleaned JSON disk persistence)
  - `test_multiple_file_uploads_and_duplicate_detection` (multi-file batch + SHA-256 duplicate skip)
  - `test_validation_rejects_unsupported_empty_corrupted_encrypted_oversized_and_traversal` (`.exe`, 0-byte, corrupted PDF/DOCX, password-protected PDF, >1 MB oversized, `../../`, `..\`, NUL-byte, drive prefix)
  - `test_scanned_pdf_detection_marks_ocr_required` (image-only PDF flagged `OCR_REQUIRED`)
  - `test_reprocess_safe_delete_and_sample_protection` (reprocess from immutable file, safe delete cleanup, idempotent sample ingestion, `403 PROTECTED_SAMPLE_DOCUMENT` on sample delete)
  - `test_persistence_across_app_restarts` (fresh FastAPI app reads previously persisted SQLite + JSON records)
- **Phase 2 NLP Preprocessing Tests (`tests/test_nlp_preprocessing.py`, 4/4):**
  - `test_unicode_nfc_and_whitespace_normalization`
  - `test_preserves_numbers_dates_currency_percentages_ids_emails_and_negations`
  - `test_pdf_hyphen_repair_and_conservative_header_footer_removal`
  - `test_nlp_playground_endpoint_uses_backend_pipeline`

## 3. Live Endpoint & Browser Blocker Notes

- Live `uvicorn` (`127.0.0.1:8000`) + `vite` (`localhost:5173`) checks verified:
  - `GET /api/health` -> `200`
  - `GET /api/system/info` -> `200` (`document_ingestion_enabled: True`, `nlp_preprocessing_enabled: True`)
  - `GET /api/documents` -> `200` (`total: 8`)
  - `GET /api/documents/stats` -> `200` (`processed_count: 8`, `total_pages: 16`)
  - `POST /api/documents/ingest-samples` -> `200` (`newly_ingested: 0, already_present_skipped: 8, failed: 0`)
  - `POST /api/documents/upload` -> `200` (`live_check.txt`), `POST .../reprocess` -> `200`, `DELETE /api/documents/{id}` -> `200` (`deleted: True`)
  - `POST /api/nlp/preprocess` -> `200` (`POL-HR-001: must NOT exceed 20 days.`)
  - `OPTIONS /api/documents/stats` (`Origin: http://localhost:5173`, `Access-Control-Request-Method: DELETE`) -> `access-control-allow-origin: http://localhost:5173`
  - `GET http://localhost:5173/` -> `200`
- **Browser Automation Blocker:** Chrome remote debugging (`C:\Users\sugun\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`) was not active; follow Section 4 of `docs/phase-02/MANUAL_IMPLEMENTATION_GUIDE.md` for visual browser checks.

