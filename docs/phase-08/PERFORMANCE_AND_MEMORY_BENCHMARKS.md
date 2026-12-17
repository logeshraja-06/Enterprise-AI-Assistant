# Phase 8 Performance & Memory Benchmarks

## Retrieval & Reranking Stage Latencies

- **Sparse BM25 (`54` chunks, uncached)**: `5.92 ms` median (`18.73 ms` P95)
- **Dense ChromaDB (`54` vectors, CUDA)**: `22.89 ms` median
- **Hybrid RRF Fusion (`k=60`, uncached)**: `34.99 ms` median
- **Hybrid RRF (Cached Repeat Hit)**: **`2.92 ms`** (vs `188.74 ms` cold miss -> `64.6x` faster)
- **Cross-Encoder Reranker (`ms-marco-MiniLM-L6-v2`, 10 candidates)**:
  - **CPU**: `2949.16 ms` cold (with model load), `451.01 ms` warm median
  - **RTX 4050 CUDA**: `151.81 ms` cold (with load), **`36.53 ms` warm median** (`12.3x` faster than CPU!)

## End-to-End Generation Latencies (`qwen2.5:3b` Q4_K_M @ `ctx=4096`)

| Configuration | Primary 36 Median | Primary 36 P95 | Holdout 12 Median |
| --- | --- | --- | --- |
| `A_dense_baseline` | `1238.10 ms` | `2545.39 ms` | `1747.05 ms` |
| `B_bm25_only` | `1067.26 ms` | `3547.27 ms` | — |
| `C_hybrid_rrf` | `1292.24 ms` | `3221.37 ms` | — |
| `E_hybrid_reranked` | `1175.94 ms` | `2950.28 ms` | — |
| `G_full_advanced_multihop` | **`1054.66 ms`** | `2621.57 ms` | **`1488.41 ms`** |

Extractive context compression trimmed noisy preambles inside retrieved chunks, cutting prompt-prefill overhead enough that full `G` ran **faster** end-to-end than the simpler Dense Baseline `A`.

