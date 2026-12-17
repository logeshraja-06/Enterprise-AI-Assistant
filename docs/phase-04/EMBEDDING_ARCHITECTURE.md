# Phase 4 Embedding Pipeline Architecture

## 1. End-to-End Flow
```text
Active Structure-Aware Chunk (Phase 3 SQLite)
   │
   ▼ [ai/embeddings/encoder.py: build_embedding_input]
Contextual Heading + Original Chunk Text (heading_plus_text v1.0.0)
   │
   ▼ [all-MiniLM-L6-v2 Fast Tokenizer]
Input IDs + Attention Mask + Exact Token Validation (<= 256, no truncation)
   │
   ▼ [ai/embeddings/storage.py: idempotent hash check]
Unchanged chunk + model revision + input_mode? ── YES ─► Reuse active vector
   │ NO
   ▼ [ai/embeddings/model_loader.py: singleton, eval(), inference_mode()]
6-Layer MiniLM Transformer Encoder (hidden_size=384, 12 heads, 22.71M params)
   │
   ▼ [ai/embeddings/pooling.py: attention-mask-aware mean pooling]
384-d Sentence Vector
   │
   ▼ [ai/embeddings/normalization.py: L2 normalization]
Unit Vector (||v||_2 ≈ 1.0, float32)
   │
   ▼ [ai/embeddings/quality.py: validate_embedding_matrix]
Dimension / Dtype / Finite / Norm / Span Gate
   │
   ▼ [ai/embeddings/storage.py: transactional SQLite + atomic .npy & manifest]
Persistent Embeddings (chunk_embeddings + embedding_runs + runs/*.npy)
```

## 2. Contextual Input Construction (`heading_plus_text`)
Original chunk text in Phase 3 SQLite is **never modified**. Before tokenization and model encoding, [`build_embedding_input`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/encoder.py#L18-L30) prepends the separately stored `section_heading`:
```text
<section_heading>

<chunk_text>
```
The **exact** constructed string is fed to both `count_encoded_tokens()` (enforcing `<= 256` including `[CLS]` and `[SEP]`) and `SentenceTransformer.encode()`. `text_only` mode is also supported cleanly for Phase 5/6 retrieval ablation experiments.

## 3. Storage Schema & Atomic Lifecycle
Implemented in [`ai/embeddings/storage.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/storage.py):
- `embedding_models`: Registry of loaded model revisions, parameters, dimensions, pooling mode, and license.
- `embedding_runs`: Audit record per corpus/document embedding run (counts, device, latencies, artifact `.npy` path, JSON quality report, active/stale state).
- `chunk_embeddings`: Foreign-key linked to `embedding_runs`, `document_chunks`, and `documents` (`ON DELETE CASCADE`), storing both little-endian FP32 binary BLOB (`<f4`, `1536` bytes per vector) and `.npy` row mapping (`allow_pickle=False`).
- **Rollback Safety**: `.npy` and `.json` manifests are written via temp-file + `os.replace()`. If SQLite commit fails, `save_embedding_run()` unlinks the disk artifacts before re-raising.
- **Lifecycle Invalidation**:
  - Document reprocessing (`ai/ingestion/storage.py`) → marks affected `chunk_embeddings` & `embedding_runs` stale (`is_active=0, is_stale=1`).
  - Chunk regeneration (`ai/chunking/storage.py`) → marks old embeddings for that document stale before inserting new chunks.
  - Document deletion (`backend/app/services/document_service.py`) → SQLite `ON DELETE CASCADE` removes rows and triggers `cleanup_orphaned_artifacts()` for unused `.npy` / manifest files.

