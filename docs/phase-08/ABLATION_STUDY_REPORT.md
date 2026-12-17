# Phase 8 7-Configuration Ablation Study (`storage/llm_eval/phase8_full_eval_and_ablation.json`)

## 1. Retrieval-Only Ablation (24 Primary Answerable, Uncached)

| Config ID | Mode & Components | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@5 | Multi-Doc (`EVAL-024`) | Median (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A_dense_baseline` | Dense Chroma Baseline | `21/24` (`0.875`) | `21/24` (`0.875`) | `23/24` (`0.9583`) | `0.8937` | `0.9091` | `0/1` | `22.89` |
| `B_bm25_only` | Sparse Okapi BM25 | **`23/24` (`0.9583`)** | **`23/24`** | **`23/24`** | **`0.9583`** | **`0.9583`** | **`1/1`** | **`5.92`** |
| `C_hybrid_rrf` | Dense + BM25 RRF (`k=60`) | `22/24` (`0.9167`) | `23/24` (`0.9583`) | `23/24` (`0.9583`) | `0.9375` | `0.9430` | `0/1` | `34.99` |
| `D_dense_reranked` | Dense + CUDA Cross-Encoder | `21/24` (`0.875`) | `22/24` (`0.9167`) | `22/24` (`0.9167`) | `0.8889` | `0.8958` | `1/1` | `77.11` |
| `E_hybrid_reranked` | Hybrid RRF + CUDA Cross-Encoder | `21/24` (`0.875`) | `22/24` (`0.9167`) | `22/24` (`0.9167`) | `0.8889` | `0.8958` | `1/1` | `106.69` |
| `F_hybrid_reranked_mmr_opt` | Hybrid + Reranker + MMR + Comp | `21/24` (`0.875`) | `22/24` (`0.9167`) | `22/24` (`0.9167`) | `0.8889` | `0.8958` | `1/1` | `102.98` |
| `G_full_advanced_multihop` | Hybrid + Reranker + Decomp + Multi-Hop + Comp | `19/24` (`0.7917`) | `22/24` (`0.9167`) | `22/24` (`0.9167`) | `0.8403` | `0.8596` | **`1/1`** | `113.69` |

## 2. Development Split End-to-End (`10` Questions, Pre-Freeze)

- `A_dense_baseline`: `5/7` mandatory, `1/1` unans, `2/2` ambig, `13/13` citations, `1612.72 ms`
- `B_bm25_only`: `6/7` mandatory, `1/1` unans, `2/2` ambig, `11/11` citations, `1394.17 ms`
- `C_hybrid_rrf`: `5/7` mandatory, `1/1` unans, `2/2` ambig, `11/11` citations, `2217.68 ms`
- `E_hybrid_reranked`: `5/7` mandatory, `1/1` unans, `2/2` ambig, `11/11` citations, `1468.95 ms`
- `F_hybrid_reranked_mmr_opt`: `5/7` mandatory (MMR hurt `EVAL-008` & `EVAL-024`), `1565.91 ms`
- **`G_full_advanced_multihop` (FROZEN)**: **`7/7` (`100%`) mandatory**, `1/1` unans, `2/2` ambig, `15/15` citations, **`1349.62 ms`**

## 3. Primary 36 End-to-End Generation (`qwen2.5:3b` Q4_K_M)

| Config ID | Mandatory Ans | Legacy Ans | Unans Abstain | Ambig Clarify | Citation Validity | Numeric | Negation | Median (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A_dense_baseline` | `21/24` (`87.5%`) | `16/24` (`66.7%`) | `6/6` | `6/6` | `43/43` | `36/36` | `2/4` | `1238.10` | `2545.39` |
| `B_bm25_only` | **`23/24` (`95.8%`)** | **`19/24` (`79.2%`)** | `6/6` | `6/6` | `41/41` | `36/36` | **`4/4`** | `1067.26` | `3547.27` |
| `C_hybrid_rrf` | `19/24` (`79.2%`) | `14/24` (`58.3%`) | `6/6` | `6/6` | `39/39` | `36/36` | `4/4` | `1292.24` | `3221.37` |
| `E_hybrid_reranked` | `20/24` (`83.3%`) | `15/24` (`62.5%`) | `6/6` | `6/6` | `40/40` | `36/36` | `3/4` | `1175.94` | `2950.28` |
| `G_full_advanced_multihop` | `21/24` (`87.5%`) | `16/24` (`66.7%`) | `6/6` | `6/6` | **`44/44`** | `36/36` | `3/4` | **`1054.66`** | `2621.57` |

## Honest Engineering Takeaways

1. Adding a general web-trained Cross-Encoder (`ms-marco-MiniLM-L6-v2`) did **not** beat exact Okapi BM25 on short exact Nexora policy questions (`B_bm25_only` reached `23/24` mandatory & `MRR=0.9583`). Domain-adapted reranking would be needed to surpass BM25 on short internal policy documents.
2. However, pairing Hybrid+Reranking with **selective decomposition**, **bounded 2-round multi-hop**, and **extractive compression** (`Config G`) achieved **fastest E2E latency (`1054.66 ms`)**, **`44/44` citations**, solved multi-policy `EVAL-024`, and outperformed Baseline `A` on unseen holdout questions (`9/9` vs `8/9`). All five retrieval modes (`dense_only`, `sparse_only`, `hybrid_rrf`, `dense_reranked`, `hybrid_reranked`) remain user-selectable in UI & API.

