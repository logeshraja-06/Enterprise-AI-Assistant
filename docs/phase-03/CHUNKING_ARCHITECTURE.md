# Phase 3 Chunking Architecture

## 1. Pipeline Overview

```text
Processed Document (SQLite documents + document_units)
   │
   ▼ 1. Unit Span Builder (strategies/base.py)
   │    - Joins cleaned units into canonical full_text
   │    - Records exact global [char_start, char_end) per unit/page/section
   │
   ▼ 2. MiniLM WordPiece Tokenizer (tokenizer.py)
   │    - sentence-transformers/all-MiniLM-L6-v2 (BertTokenizerFast, CPU)
   │    - Cached locally in storage/tokenizer_cache/ (no weights downloaded)
   │    - Effective embedding max_seq_length = 256 (max 254 content tokens)
   │
   ▼ 3. Strategy Dispatch (strategies/{fixed_size,recursive,structure_aware}.py)
   │    - Validates ChunkConfig (overlap < chunk_size, budget <= 254)
   │    - Maps every DraftChunk back to exact source unit IDs, page numbers, offsets
   │    - Keeps contextual_heading separate from original chunk_text
   │
   ▼ 4. Quality Validation (quality.py)
   │    - Checks encoded_token_count <= 256, coverage, zero duplicates
   │    - Verifies policy IDs, numbers, dates, currency, percentages, negations
   │
   ▼ 5. Deterministic IDs & Transactional SQLite Storage (pipeline.py + storage.py)
        - Generates deterministic chunk_id & run_id from doc hash + config + span
        - Deactivates prior runs; inserts chunk_runs & document_chunks
        - Lifecycle hooks: reprocess -> mark stale; delete -> ON DELETE CASCADE
```

## 2. Database Schema Extension (`storage/database/enterprise_ai.db`)
- **`chunk_runs`:** Tracks `run_id` (PK), `document_id` (FK ON DELETE CASCADE), `strategy`, token config, `tokenizer_identifier`, `tokenizer_revision`, `document_content_hash`, `config_hash`, `source_coverage_ratio`, `quality_passed`, `quality_report_json`, `generation_time_ms`, `storage_time_ms`, `is_active`, `is_stale`.
- **`document_chunks`:** Tracks `chunk_id` (PK), `run_id` (FK), `document_id` (FK), `policy_id`, `chunk_index`, `chunk_text`, `contextual_heading`, `section_heading`, `source_unit_ids_json`, `source_page_numbers_json`, `source_character_offsets_json`, `token_count`, `encoded_token_count`, `overlap_token_count`, `previous_chunk_id`, `next_chunk_id`, `quality_warnings_json`, `is_active`, `is_stale`, with `UNIQUE (document_id, run_id, chunk_index)`.

