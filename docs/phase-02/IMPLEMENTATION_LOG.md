# Phase 2 Implementation Log

Chronological record of Phase 2 design choices, bugs caught during implementation, and final resolutions.

1. **Repository & Dependency Baseline:** Verified Phase 1 repository files, ran `pytest -v` (`10 passed` in `9.11s`) and `npm run build` (`passed` in `22.20s`). Added `python-multipart` (`0.0.32`) and `python-docx` (`1.2.0` + `lxml 6.2.1`) to `backend/.venv` and `backend/requirements.txt`.
2. **Import Path Resolution:** Updated `backend/app/__init__.py` to append `PROJECT_ROOT` to `sys.path` so `import ai.ingestion...` resolves identically whether invoked from `backend/` (`uvicorn app.main:app` / `pytest`) or repo root.
3. **Ingestion Pipeline Construction (`ai/ingestion/`):** Implemented `models.py`, `validators.py` (with path traversal checks & DOCX zip-bomb limits), `parsers/{pdf,docx,txt,markdown}_parser.py`, `preprocessing.py`, `metadata.py`, `quality.py`, `storage.py`, and `pipeline.py`.
4. **Bug Caught During Initial Sample Ingestion (`quality.py` vs. `preprocessing.py`):**
   - Initial ingestion of the 8 sample PDFs flagged `FAILED` on `negation_preservation` (`4/6` negations).
   - Root cause: The running PDF footer (`SYNTHETIC LEARNING DATA - NOT REAL COMPANY POLICIES | Page X of 2`) contained the word `NOT` on both pages, so stripping repeated running footers legitimately removed 2 occurrences of `NOT` from page furniture while preserving all 4 occurrences in policy body text.
   - Fix: Updated `PreprocessingResult` to record `removed_header_footer_lines` and updated `quality.py` to verify `cleaned_negations >= (raw_negations - header_footer_negations)`. Reprocessed all 8 PDFs: `8/8 PROCESSED`, `0 warnings`.
5. **Backend API & Startup Lifespan:** Added `backend/app/schemas/documents.py`, `services/document_service.py`, `api/routes/documents.py`, and `api/routes/nlp.py`; enabled `DELETE` in CORS; wired idempotent startup sample PDF ingestion in `main.py`.
6. **Frontend Upgrades (`frontend/src/`):** Upgraded `client.js` (with `XMLHttpRequest` upload progress), `DocumentManagementPage.jsx`, `DocumentInspectorModal.jsx`, `KnowledgeBasePage.jsx`, `AIPipelinePage.jsx` (including Educational NLP Playground), `OverviewPage.jsx`, `Sidebar.jsx`, and `navigation.js`.
   - Fixed a relative import path typo in `DocumentInspectorModal.jsx` (`../components/ui/` -> `../ui/`) caught by `vite build`, then confirmed clean `vite build` in `2.78s`.
7. **Test Suite & Live Integration:** Expanded `pytest` from 10 to 20 tests (all passing). Note on HTTP multipart test: `python-multipart` strips drive prefixes like `C:\Windows\` before FastAPI receives `UploadFile.filename`, so path traversal (`../../`, `..\`, `subdir/`) was tested over HTTP and NUL-byte / drive-prefix checks were tested directly against `validate_document_bytes()`.

