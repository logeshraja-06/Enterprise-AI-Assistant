# Phase 8 FastAPI API Documentation

All Phase 1–7 endpoints remain intact (including Phase 5 `POST /api/retrieval/compare`). Phase 8 adds:

## Advanced Retrieval & Optimization (`/api/retrieval/*`)

- `GET /api/retrieval/advanced/status` — Active sparse BM25 chunk/vocab count, `corpus_fingerprint`, Cross-Encoder device/status, and LRU+TTL cache stats.
- `GET /api/retrieval/advanced/config` — Frozen Phase 8 defaults, selectable modes, pinned model revision, and bounds.
- `POST /api/retrieval/sparse/search` — Standalone Okapi BM25 search (`query`, `top_k`, `k1`, `b`, `filters`, `use_cache`).
- `POST /api/retrieval/hybrid/search` — Configurable search across `dense_only`, `sparse_only`, `hybrid_rrf`, `dense_reranked`, `hybrid_reranked` (`rrf_k`, `dense_weight`, `sparse_weight`, `enable_mmr`, `mmr_lambda`, `rerank_device`).
- `POST /api/retrieval/rerank` — Standalone Cross-Encoder reranking on Stage-1 candidates returning `before_ids`, `after_ids`, logits, and truncation counts.
- `POST /api/retrieval/advanced/compare` — Side-by-side comparison of `dense_only`, `sparse_only`, `hybrid_rrf`, and `hybrid_reranked`.
- `POST /api/retrieval/hnsw/benchmark` — On-demand isolated ChromaDB HNSW scaling benchmark (`vector_count`, `distribution`, `query_sample_count`, `top_k`).
- `GET /api/retrieval/cache/stats` & `POST /api/retrieval/cache/clear` — Live cache inspection and manual flush.

## Advanced RAG & Evaluation (`/api/rag/*`)

- `POST /api/rag/query/decompose` — Inspect conservative entity-preserving decomposition (`<=3` subqueries).
- `POST /api/rag/advanced/preview` — Trace decomposition, multi-hop rounds, retrieval scores, extractive compression, and token budget without LLM generation.
- `POST /api/rag/ask` & `POST /api/rag/ask/stream` — Extended optionally with `retrieval_mode`, `enable_mmr`, `enable_decomposition`, `enable_multi_hop`, `enable_compression`, `rerank_device`, `rrf_k`, `use_cache` (defaulting live calls to frozen Phase 8 `hybrid_reranked` while keeping `dense_only` selectable).
- `POST /api/rag/advanced/evaluation/run` & `GET /api/rag/advanced/evaluation/results` — Trigger or retrieve persisted Phase 8 A–G ablation, unseen holdout, CPU vs CUDA, and HNSW study data.

