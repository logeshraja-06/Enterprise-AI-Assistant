# Phase 2 Implementation Plan — Document Ingestion & NLP Preprocessing

## 1. Objective
Build a modular, deterministic, CPU-friendly document ingestion and rule-based NLP preprocessing pipeline supporting **PDF, DOCX, TXT, and Markdown** files, backed by **SQLite** metadata persistence and **atomic JSON** raw/cleaned text storage—while strictly deferring chunking, embeddings, vector databases, LLMs, RAG, and OCR to later phases.

## 2. Scope & Deliverables
1. **Repository Audit & Baseline:** Verify Phase 1 tests (`10 passed`) and Vite build before changes.
2. **Modular Ingestion Pipeline (`ai/ingestion/`):**
   - `validators.py`: Extension, 20 MB size cap, batch limit, filename sanitization & path traversal prevention, magic-byte & DOCX ZIP-bomb defense, SHA-256 hashing.
   - `parsers/`: `pdf_parser.py` (PyPDF, page numbers, scanned PDF `OCR_REQUIRED` detection, encrypted/corrupted rejection), `docx_parser.py` (python-docx, ordered paragraphs/tables, section refs, no fabricated pages), `txt_parser.py` & `markdown_parser.py` (UTF-8 / BOM, tables, line refs).
   - `preprocessing.py`: Deterministic NFC Unicode, line endings, control chars, conservative PDF header/footer stripping, PDF hyphen-wrap repair, whitespace/blank-line normalization while strictly preserving numbers, dates, currency, percentages, policy IDs, emails, and negation words.
   - `metadata.py` & `quality.py`: Policy ID/version/date extraction, trusted `manifest.json` enrichment, negation/ID preservation checks.
   - `storage.py` & `pipeline.py`: SQLite (`enterprise_ai.db`) + atomic raw/cleaned JSON writes + immutable uploads + rollback on failure + idempotent sample PDF ingestion.
3. **Backend APIs (`backend/app/api/routes/documents.py`, `nlp.py`):** Upload, list (paginated), detail, content (`raw`/`cleaned`/`both`), preview, reprocess, safe delete (sample policies protected), sample ingestion, stats, and NLP Playground endpoint.
4. **Frontend Upgrades (`frontend/src/`):** Drag-and-drop uploader with real `XMLHttpRequest` progress, duplicate feedback, document table, raw/cleaned/page-by-page inspector modal, Knowledge Base integration, live 8-stage Pipeline view, and Educational NLP Playground.
5. **Testing, Measurements & Docs:** Isolated `pytest` suite (`20 passed`), Vite build, live endpoint verification, measured CPU timings, and 9 documentation guides in `docs/phase-02/`.

