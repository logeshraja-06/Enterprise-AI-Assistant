# Safe Retrieval Caching & Auto-Invalidation (`ai/retrieval/optimization/cache.py`)

## Architecture

`RetrievalCacheManager` maintains five thread-safe bounded LRU + TTL (`max_entries=128`, `ttl_seconds=900.0`) namespaces:
- `query_embeddings`
- `dense_results`
- `sparse_results`
- `hybrid_results`
- `reranker_scores`

## Cache Safety & Invalidation Rules

1. **Corpus-Fingerprint Auto-Invalidation**: Every index-dependent lookup runs `sync_corpus_fingerprint(corpus_fingerprint)` derived deterministically from active SQLite `(chunk_id, chunk_content_hash)` and BM25 parameters. Any document upload, deletion, deactivation, or chunk regeneration automatically flushes `dense_results`, `sparse_results`, `hybrid_results`, and `reranker_scores`.
2. **Never Caches Generated Answers**: Only retrieval scores and vectors are cached so stochastic/conversational LLM answers and prompt contexts are never served across unrelated turns.
3. **Key Isolation**: SHA-256 keys cover normalized query, retrieval mode, Top-K, RRF `k`, filters, MMR flag, and active corpus fingerprint.
4. **Local Development Boundary**: Caches are strictly per-instance local development artifacts; Phase 9 multi-tenant RBAC must include user/role permissions inside cache keys.

## Verified Latency Benefit (`phase8_stage1_diagnostics.json`)

- **Cache Miss**: `188.74 ms`
- **Cache Hit**: **`2.92 ms`** (`64.6x` speedup)
- **Invalidation Verification**: `sync_corpus_fingerprint("simulated_new_corpus_hash_v999")` flushed cached entries immediately (`invalidated_on_change = True`).

