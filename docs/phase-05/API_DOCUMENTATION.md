# Phase 5 Retrieval API Documentation

All endpoints are served under **`http://127.0.0.1:8000`** (local development only until authentication & authorization are added). Phase 1–4 endpoints remain unchanged.

| Method | Path | Purpose | Status Codes |
|---|---|---|---|
| `GET` | `/api/retrieval/status` | ChromaDB version, telemetry status, HNSW config, SQLite sync count, job counts | `200` |
| `GET` | `/api/retrieval/collections` | List ChromaDB collections with metadata & active-space match | `200` |
| `GET` | `/api/retrieval/index/stats` | Detailed per-document indexed vector counts, recent outbox jobs & float32 roundtrip parity | `200` |
| `POST` | `/api/retrieval/index/sync` | Idempotently reconcile ChromaDB against SQLite active `chunk_embeddings` | `200`, `409` |
| `POST` | `/api/retrieval/index/rebuild` | Drop derived Chroma collection and reconstruct deterministically from SQLite | `200`, `409` |
| `POST` | `/api/retrieval/search` | ChromaDB cosine HNSW semantic search + SQLite validation (returns evidence only) | `200`, `400`, `503` |
| `POST` | `/api/retrieval/exact-search` | Brute-force NumPy exact nearest-neighbor reference scan over active SQLite matrix | `200`, `400` |
| `POST` | `/api/retrieval/compare` | Side-by-side comparison of ChromaDB HNSW vs. Exact NumPy for one query vector | `200`, `400`, `503` |
| `GET` | `/api/retrieval/evaluation/questions` | Fetch all 36 benchmark questions with provisional span-derived relevance mappings | `200` |
| `POST` | `/api/retrieval/evaluation/run` | Compute Hit@K, Precision@K, Recall@K, MRR, nDCG@K & optional 4-way chunking ablation | `200`, `503` |
| `GET` | `/api/retrieval/evaluation/results` | Fetch latest persisted evaluation JSON without fabricating metrics | `200` |
| `POST` | `/api/retrieval/benchmark` | Measure cold/warm Chroma, query CUDA/CPU embedding, Exact NumPy & synthetic scaling | `200` |

## Example Search Request (`POST /api/retrieval/search`)

```json
{
  "query": "What is the home office equipment stipend?",
  "top_k": 5,
  "filters": { "category": "Workplace & Remote" },
  "similarity_threshold": null,
  "device_preference": "auto"
}
```

## Example Guardrail Errors

- Empty or >1,500-char query → `400 EMPTY_QUERY` / `422` validation error
- Query >256 WordPiece tokens → `400 INPUT_EXCEEDS_MAX_SEQ_LENGTH` (never silently truncated)
- Unsupported filter key → `400 UNSUPPORTED_FILTER_FIELD` (allowed: `policy_id`, `document_id`, `category`, `policy_version`, `section_heading`)
- Incompatible collection space → `409 EMBEDDING_SPACE_MISMATCH`
- Missing/uninitialized Chroma collection → `503 VECTOR_INDEX_NOT_INITIALIZED`

