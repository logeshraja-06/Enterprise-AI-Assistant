# Document Ingestion Architecture (Phase 2)

## 1. Nine-Stage Ingestion Flow

Every uploaded or sample document passes through a deterministic 9-stage pipeline orchestrated by `ai/ingestion/pipeline.py`:

```text
Document Upload / Source Bytes
   │
   ▼ 1. Validation (validators.py)
   │    - Reject path traversal / NUL bytes / unsafe filenames
   │    - Verify extension (.pdf, .docx, .txt, .md, .markdown)
   │    - Enforce non-empty & max size (20 MB)
   │    - Check PDF %PDF- header / DOCX ZIP-bomb limits / text binary NULs
   │    - Compute SHA-256 content hash
   │
   ▼ 2. Duplicate Detection (storage.py)
   │    - Query SQLite `documents.sha256`
   │    - If matched: return existing record immediately (idempotent, 0 duplicates)
   │
   ▼ 3. Immutable Original Storage (storage.py)
   │    - Uploaded files written atomically to storage/documents/uploads/<doc_id>.<ext>
   │    - Sample PDFs stay untouched in storage/documents/POL-*.pdf
   │
   ▼ 4. Format Parsing (parsers/)
   │    - PDF -> PyPDF page-by-page extraction + OCR_REQUIRED check
   │    - DOCX -> python-docx ordered headings/paragraphs/tables (no fake pages)
   │    - TXT / MD -> UTF-8 / BOM decoding + line numbers & Markdown tables
   │
   ▼ 5. Deterministic NLP Preprocessing (preprocessing.py)
   │    - NFC Unicode, LF line endings, control char strip
   │    - Conservative multi-page PDF header/footer removal & hyphen repair
   │    - Whitespace & empty-line normalization (preserves numbers, dates, negations)
   │
   ▼ 6. Metadata Extraction (metadata.py)
   │    - Match trusted manifest.json for canonical Nexora policies
   │    - Extract policy_id, version, effective_date, title, owner via regex/headers
   │
   ▼ 7. Quality Validation (quality.py)
   │    - Non-empty text check, alphanumeric readability ratio
   │    - Negation preservation check & Policy ID preservation check
   │
   ▼ 8. Atomic Processed Storage (storage.py)
        - Atomic JSON write -> storage/processed/raw/<doc_id>.json
        - Atomic JSON write -> storage/processed/cleaned/<doc_id>.json
        - Transactional SQLite insert -> documents & document_units tables
```

## 2. Failure & Atomicity Guarantees
- **Parsing / Validation Failure:** If an uploaded file fails validation or raises `PDFParsingError` / `DOCXParsingError`, any newly saved upload file is immediately deleted and **no** SQLite or processed JSON records are created.
- **Atomic File Writes:** All bytes and JSON files write to a sibling `.tmp.<uuid>` file, `flush()` + `os.fsync()`, and swap via `os.replace()`.
- **Non-Blocking FastAPI Event Loop:** Synchronous CPU/disk work (`ingest_uploaded_files`, `ingest_samples`, `reprocess_document`, etc.) runs inside `fastapi.concurrency.run_in_threadpool(...)` so concurrent `/api/health` requests never stall.
- **Path Safety:** Internal absolute paths are never returned by API schemas; `storage_rel_path` is stripped by `_strip_internal_fields()` before serialization.

