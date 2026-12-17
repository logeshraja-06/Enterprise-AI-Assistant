# Hybrid Retrieval & Reciprocal Rank Fusion (RRF)

## Why Raw Score Addition Fails

Observed live ranges on Nexora (`07_score_scale_incompatibility.py`):
- **BM25 scores**: `5.14` to `16.00+` (unbounded positive log-weighted frequencies).
- **ChromaDB cosine similarity**: `0.33` to `0.49` (bounded `[-1, 1]`).

Adding `bm25 + cosine` directly causes BM25 to outweigh dense semantics ~15:1.

## Reciprocal Rank Fusion (`ai/retrieval/hybrid/fusion.py`)

RRF combines rankings strictly via **1-based ordinal ranks**:

$$\text{RRF}(d) = \frac{w_{\text{dense}}}{k + \text{rank}_{\text{dense}}(d)} + \frac{w_{\text{sparse}}}{k + \text{rank}_{\text{sparse}}(d)}$$

- Default: `k = 60`, `dense_weight = 1.0`, `sparse_weight = 1.0`.
- Missing candidate in one list contributes `0.0` (never drops sparse-only or dense-only matches).
- Strictly deduplicates by authoritative `chunk_id` with deterministic tie-breaking (`(-rrf_score, best_single_rank, chunk_id)`).

## Five Selectable Retrieval Modes (`ai/retrieval/hybrid/pipeline.py`)

1. `dense_only` — Phase 5 ChromaDB cosine baseline.
2. `sparse_only` — Phase 8 Okapi BM25 lexical engine.
3. `hybrid_rrf` — Dense Top-10 + Sparse Top-10 -> RRF Top-15 -> Final Top-K (`34.99 ms` median, `Hit@1 = 22/24`, `MRR = 0.9375`).
4. `dense_reranked` — Dense Top-10 -> Cross-Encoder rerank.
5. `hybrid_reranked` — Dense Top-10 + Sparse Top-10 -> RRF Top-15 -> Cross-Encoder rerank (`106.69 ms` median on CUDA).

