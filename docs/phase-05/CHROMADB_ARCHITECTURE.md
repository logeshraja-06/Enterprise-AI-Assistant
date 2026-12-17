# ChromaDB Vector Index Architecture

## 1. Design Principles

1. **SQLite Remains Authoritative:** `storage/database/enterprise_ai.db` owns `documents`, `document_units`, `document_chunks`, `embedding_runs`, `chunk_embeddings` (with `float32` BLOBs), plus Phase 5 tables `vector_sync_jobs` and `vector_index_registry`.
2. **ChromaDB as a Rebuildable Derived Index:** Stored under `storage/vector_db/chroma/`. Deleting `storage/vector_db/chroma/` and calling `POST /api/retrieval/index/rebuild` deterministically reconstructs the identical `54`-vector collection from SQLite without re-running PyTorch inference.
3. **Zero Implicit Embedding Downloads:** Every collection is opened with `embedding_function=None`. Both indexed chunks and user search queries are encoded exclusively by our pinned `MiniLMEmbeddingModelManager` (`sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`).
4. **Explicit Telemetry & Local Storage:** Configured with `Settings(anonymized_telemetry=False, allow_reset=True)` inside [chroma_client.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/retrieval/chroma_client.py).

## 2. Collection Naming & Space Guardrails

Collection names are derived deterministically in `RetrievalConfig.collection_name()` from:
```text
sentence-transformers/all-MiniLM-L6-v2|1110a243fdf4706b3f48f1d95db1a4f5529b4d41|384|l2|1.0.0|heading_plus_text|structure_aware|5.0.0|cosine
```
→ SHA-256 prefix `2a66614e5ed1` → **`nexora_policies_structure__2a66614e5ed1`**.

`ChromaCollectionManager.validate_collection_compatibility()` verifies six metadata keys on every access (`model_identifier`, `model_revision`, `embedding_dimension`, `normalization_method`, `input_format_version`, `index_schema_version`) plus explicit `hnsw.space == "cosine"`, raising `409 EMBEDDING_SPACE_MISMATCH` if incompatible vectors ever touch the collection.

## 3. Stored Vector Schema & Primitive Metadata

ChromaDB (`1.5.9`) only permits scalar primitives (`str`, `int`, `float`, `bool`) in vector metadata. Every vector row stores:
- **Vector ID:** Authoritative `embedding_id` (e.g., `emb_77b05ca6e66a2939`)
- **Embedding:** `384`-d normalized `float32` vector copied from SQLite
- **Document:** Original `chunk_text`
- **Metadata Fields:** `embedding_id`, `chunk_id`, `document_id`, `policy_id`, `policy_title`, `policy_version`, `category`, `section_heading`, `source_page_numbers` (JSON-serialized list, e.g. `"[1, 2]"`), `chunk_index`, `chunk_content_hash`, `embedding_input_hash`, `model_revision`, `embedding_dimension`, `input_format_version`.

## 4. Storage & Windows Handle Safety

- **Observed Index Size:** `872,612` bytes (`~852.2 KiB`) under `storage/vector_db/chroma/` for `54` vectors + HNSW segment files + Chroma's internal `chroma.sqlite3` catalog.
- **Process Shutdown / Test Teardown:** On Windows, `chromadb.PersistentClient` caches a global singleton registry (`SharedSystemClient`). `ChromaClientManager.reset_client()` stops `_system` and invokes `SharedSystemClient.clear_system_cache()` during FastAPI lifespan shutdown and test teardown so temporary directories unlock cleanly without `PermissionError`.

