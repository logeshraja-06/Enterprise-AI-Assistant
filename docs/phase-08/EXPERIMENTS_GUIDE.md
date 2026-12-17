# Phase 8 Educational Experiments Guide (`ai/experiments/phase_08/`)

All **27 self-contained scripts** executed cleanly via `ai/experiments/phase_08/run_all.py` (`exit 0` in `377.1s`, plus isolated re-verification of `16_evidence_redundancy_mmr.py`):

| # | Script | Core Concept Demonstrated |
| --- | --- | --- |
| 01 | `01_sparse_vs_dense_retrieval.py` | Exact-identifier BM25 strength vs paraphrase MiniLM strength |
| 02 | `02_lexical_tokenization.py` | Preserving `POL-SEC-001`, `$75`, `90-day`, `14`, and `not` |
| 03 | `03_manual_bm25_math.py` | Step-by-step Robertson IDF, TF saturation, and `avgdl` math |
| 04 | `04_bm25_vs_production_parity.py` | Floating-point parity (`2.63e-07` diff) vs `BM25Scorer` |
| 05 | `05_bm25_parameter_sensitivity.py` | Length normalization effect across `b = 0.0 / 0.75 / 1.0` |
| 06 | `06_exact_policy_id_matching.py` | `POL-FIN-001 SpendFlow` and `POL-HR-003` identifier ranking |
| 07 | `07_score_scale_incompatibility.py` | Observed range incompatibility: BM25 `5.14–16.00` vs cosine `0.33–0.49` |
| 08 | `08_reciprocal_rank_fusion.py` | Scale-invariant `1/(k+rank)` rank combination |
| 09 | `09_rrf_k_sensitivity.py` | Top-rank gap across `k = 10 / 30 / 60 / 120` |
| 10 | `10_hybrid_retrieval_comparison.py` | Live 4-mode rank & latency inspection (`dense_only`..`hybrid_reranked`) |
| 11 | `11_biencoder_vs_cross_encoder.py` | `O(1)` dual-vector search vs `O(K)` pairwise self-attention funnel |
| 12 | `12_cross_encoder_reranking.py` | Live `ms-marco-MiniLM-L6-v2` rank shifts & logit inspection |
| 13 | `13_reranker_truncation_audit.py` | Explicit 512-token boundary truncation counter verification |
| 14 | `14_reranker_cpu_vs_gpu.py` | Live RTX 4050 CUDA (`36.53 ms`) vs CPU (`451.01 ms`) reranking |
| 15 | `15_reranker_score_interpretation.py` | Demonstrating positive logits on false contradictory numbers (`99 chars`) |
| 16 | `16_evidence_redundancy_mmr.py` | Diversity vs relevance trade-off across Nexora HR policies |
| 17 | `17_multi_doc_evidence_coverage.py` | Policy completeness check on `EVAL-024` |
| 18 | `18_query_decomposition.py` | Selective compound splitting preserving `4 PTO` and `2 days` |
| 19 | `19_bounded_multi_hop.py` | Deterministic `<= 2`-round retrieval with `POL-HR-004` cross-ref |
| 20 | `20_extractive_compression.py` | Zero-LLM boilerplate pruning protecting numeric/prohibition lines |
| 21 | `21_hnsw_parameter_tuning.py` | Isolated ChromaDB scaling (`m/ef_search`) vs Exact NumPy |
| 22 | `22_retrieval_caching_invalidation.py` | Cache hit latency + corpus-fingerprint invalidation verification |
| 23 | `23_ablation_metrics_inspection.py` | Printing full A–G retrieval ablation metrics |
| 24 | `24_legacy_vs_revised_scoring.py` | Fair comparison of verbatim vs mandatory/optional scoring |
| 25 | `25_holdout_generalization_audit.py` | Auditing unseen holdout (`Baseline A` `8/9` vs `Frozen G` `9/9`) |
| 26 | `26_multi_model_gpu_coexistence.py` | Confirming `2682 MiB / 6141 MiB` simultaneous VRAM footprint |
| 27 | `27_advanced_rag_end_to_end.py` | Full live `EVAL-024` RAG pass with Ollama `qwen2.5:3b` (`Verified: True`) |

