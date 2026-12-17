# Semantic Search Pipeline Architecture

## 1. End-to-End Request Flow

```text
User Query (<= 1,500 chars)
   │
   ▼  [query_encoder.py]
1. Input Validation (non-empty string, <= 256 encoded tokens; reject with 400—never truncate)
   │
   ▼  [MiniLMEmbeddingModelManager]
2. Query Embedding (all-MiniLM-L6-v2, PyTorch FP32 CUDA/CPU, L2-normalized 384-d vector)
   │
   ▼  [filters.py + chroma_client.py]
3. ChromaDB HNSW Search (explicit `cosine` space, optional `where` filter, bounded Top-K 1..20)
   │
   ▼  [semantic_search.py + exact_search.py]
4. Authoritative SQLite Resolution (join active `chunk_embeddings` + `document_chunks` + `documents`; drop stale/deleted IDs)
   │
   ▼  [similarity.py]
5. Score Parity & Latency Breakdown (`cosine_similarity`, `cosine_distance`, `dot_product`, `euclidean_distance`)
   │
   ▼
Ranked Source Evidence (No LLM Synthesis / No Fabricated Answers)
```

## 2. Key Architectural Safeguards

1. **No Silent Truncation:** Queries exceeding `1,500` characters (`QUERY_TOO_LONG`) or `256` WordPiece tokens (`INPUT_EXCEEDS_MAX_SEQ_LENGTH`) return HTTP `400` explicitly rather than dropping trailing policy conditions.
2. **Stale & Deleted Vector Defense-in-Depth:**
   - Primary defense: Document upload, chunk regeneration, document reprocessing, embedding generation, and document deletion hooks trigger `try_reconcile_on_lifecycle_change()`, removing orphaned IDs from ChromaDB.
   - Secondary defense: At search time, `SemanticSearchPipeline` resolves every candidate vector ID through `AuthoritativeSQLiteStore.fetch_records_by_embedding_ids()`. Any hit marked `is_stale = 1`, `is_active = 0`, or deleted in SQLite is excluded (`unvalidated_stale_filtered` count incremented) before returning evidence to the user.
3. **Separate Latency Instrumentation:** Every search response reports `query_embedding_latency_ms` (neural Transformer pass), `vector_search_latency_ms` (CPU HNSW traversal), `sqlite_resolution_latency_ms`, and total `end_to_end_latency_ms`.
4. **Metadata Filters Are Not Security:** `ALLOWED_FILTER_FIELDS` (`policy_id`, `document_id`, `category`, `policy_version`, `section_heading`) enable scoped search exploration only; role-based access control (RBAC) remains reserved for a dedicated AI Security phase.
5. **Cancellation & Concurrency:** Frontend `AbortController` signals cancel superseded search requests cleanly, while backend routes execute blocking PyTorch/Chroma calls inside `fastapi.concurrency.run_in_threadpool`.

