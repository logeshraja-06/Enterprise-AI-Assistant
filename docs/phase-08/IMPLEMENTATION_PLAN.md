# Phase 8 Implementation Plan — Hybrid Search, Cross-Encoder Reranking, Multi-Hop & Optimization

> **Goal:** Measurably improve Nexora Policy RAG retrieval quality, multi-policy synthesis, exception preservation, and HNSW / cache / VRAM performance using only local open-source components, backed by strict ablation studies and unseen holdout evaluation.

---

## 1. Audited Pre-Implementation Environment & Baselines

- **GPU / RAM / Disk:** NVIDIA GeForce RTX 4050 (`6141 MiB` total / `5610 MiB` free idle), `~15.65 GiB` RAM, `C:` `15.25 GB` free, `E:` `21.48 GB` free.
- **Models & Indexes Verified:** `sentence-transformers/all-MiniLM-L6-v2` (`rev 1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-d FP32), `54` active SQLite chunks, ChromaDB `nexora_policies_structure__2a66614e5ed1` (`54` cosine vectors), Ollama `v0.40.22` serving `qwen2.5:3b` (`Q4_K_M`, `digest 357c53fb...`, `num_ctx=4096`).
- **Candidate Reranker Audited (Pre-Download Metadata Check):** `cross-encoder/ms-marco-MiniLM-L6-v2` (`sha 233902d25c440f23af6f7d6e94d2946bac0bee0a`, `apache-2.0`, `model.safetensors = 90,870,598` bytes / `86.66 MiB`, 6-layer MiniLM, `max_position_embeddings=512`).
- **Test & Build Baselines:** `pytest -q` -> **`70 passed, 4 warnings in 68.54s`**; `vite build` -> **`exit 0` in `3.16s`** (`1,607` modules); `pip check` -> `No broken requirements found.`

---

## 2. Modular Phase 8 Architecture Roadmap

### A. Sparse Retrieval (`ai/retrieval/sparse/`)
- `tokenizer.py`: Unicode NFC lexical tokenizer preserving `POL-XXX-NNN` codes, currencies (`$75`), percentages (`4%`), dates (`March 31`), numbers, and negation markers (`not`, `never`, `prohibited`) with exact identifier/phrase signals.
- `bm25.py`, `index.py`, `storage.py`: Pure educational/deterministic Okapi BM25 (`k1=1.5`, `b=0.75`), corpus-hash tracked JSON sparse index invalidated/rebuilt automatically on document ingestion/reprocess/deletion.

### B. Hybrid Fusion & Cross-Encoder Reranking (`ai/retrieval/hybrid/`, `ai/retrieval/reranking/`)
- `fusion.py`, `pipeline.py`: Configurable modes (`dense_only`, `sparse_only`, `hybrid_rrf`, `dense_reranked`, `hybrid_reranked`) implementing one-based RRF `sum(w_i / (k + rank_i(d)))` (`k=60` default, dedup by `chunk_id`, dense top-10 + sparse top-10 -> fused 15 -> final 5).
- `config.py`, `model_registry.py`, `cross_encoder.py`: Pinned singleton `cross-encoder/ms-marco-MiniLM-L6-v2` loader with CPU/CUDA benchmarking, `512`-token truncation tracking, and graceful fallback when offline/unavailable.

### C. Diversity, HNSW Tuning & Thread-Safe Caching (`ai/retrieval/optimization/`)
- `diversity.py`, `coverage.py`: Optional MMR balancing query relevance vs. inter-chunk redundancy while protecting multi-section / exception / conflict coverage.
- `hnsw_tuning.py`: Multi-seed (`>= 10` queries) reproducible HNSW benchmark comparing isolated Chroma collections (`ef_construction`, `ef_search`, `max_neighbors`) on `1k` and `10k` synthetic isotropic vs. clustered vectors AND exact brute-force parity on `54` real vectors.
- `cache.py`, `diagnostics.py`: Thread-safe LRU+TTL caches keyed by `(query, corpus_fingerprint, model_revision, mode, filters)` with automatic corpus-mutation invalidation (never caches final LLM answers or leaks cross-user secrets).

### D. Query Decomposition, Multi-Hop RAG, Extractive Compression & Improved Validation (`ai/rag/`)
- `query_decomposition.py`: Deterministic + selective Qwen fallback decomposition (`<= 3` subqueries) validating entity/date/negation preservation.
- `multi_hop.py`: Bounded multi-stage retrieval (`<= 3` subqueries, `<= 2` sequential rounds) tracking per-subquery evidence coverage.
- `context_compression.py`: Extractive span compression keeping complete policy rules, negations, limits, exceptions, and section headers inside `num_ctx=4096`.
- Upgrade `evidence_selector.py`, `answer_validator.py`, and `ai/rag/evaluation.py`: Fix cross-doc exception false-conflicts (`EVAL-013`), check exception-inversion patterns (`EVAL-023`), evaluate revised benchmark (`mandatory` vs `optional` claims, `dev` / `regression` / `holdout`), and execute the full **7-Configuration Ablation Study (A–G)**.

### E. APIs, UI, Experiments, Tests & Documentation
- Mount `/api/retrieval/advanced/*`, `/api/retrieval/sparse/search`, `/api/retrieval/hybrid/search`, `/api/retrieval/rerank`, `/api/retrieval/hnsw/benchmark`, `/api/retrieval/cache/*`, `/api/rag/query/decompose`, `/api/rag/advanced/*`.
- Upgrade `RetrievalLabPage.jsx` + `ModelEvaluationPage.jsx` preserving `NEXORA / INTELLIGENCE` theme.
- Author `27` experiments + `run_all.py` + `README.md` under `ai/experiments/phase_08/`, comprehensive unit/API/integration tests preserving all `70` baseline tests, Playwright verification, and `24` Phase 8 reports under `docs/phase-08/`.

