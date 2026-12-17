# Phase 8 Educational Experiments — Advanced RAG, Hybrid Search, Reranking & Optimization

Run all 27 self-contained experiments sequentially via:

```powershell
& "backend/.venv/Scripts/python.exe" ai/experiments/phase_08/run_all.py
```

1. `01_sparse_vs_dense_retrieval.py` — Sparse BM25 vs. Dense MiniLM semantic strengths/blind spots
2. `02_lexical_tokenization.py` — Preserving `POL-HR-001`, `$75`, `90-day`, `14`, and negations
3. `03_manual_bm25_math.py` — Step-by-step TF, DF, IDF, avgdl, `k1=1.5`, `b=0.75` math
4. `04_bm25_vs_production_parity.py` — Verify `BM25Scorer` matches manual math to `1e-9`
5. `05_bm25_parameter_sensitivity.py` — Effect of varying `k1` and `b` on length normalization
6. `06_exact_policy_id_matching.py` — Why BM25 dominates exact identifier queries
7. `07_score_scale_incompatibility.py` — Why adding unbounded BM25 (`~18.4`) + cosine (`~0.64`) directly breaks ranking
8. `08_reciprocal_rank_fusion.py` — Rank-based RRF (`1 / (k + r)`) combining heterogeneous retrievers
9. `09_rrf_k_sensitivity.py` — Effect of `k=10` vs `k=30` vs `k=60` on rank fusion spread
10. `10_hybrid_retrieval_comparison.py` — Side-by-side Dense vs Sparse vs Hybrid RRF vs Hybrid+Rerank
11. `11_biencoder_vs_cross_encoder.py` — Precomputed dual vectors `O(1)` vs pairwise full self-attention `O(K)`
12. `12_cross_encoder_reranking.py` — Live `cross-encoder/ms-marco-MiniLM-L6-v2` pairwise scoring
13. `13_reranker_truncation_audit.py` — Inspecting 512-token boundary truncation on long passages
14. `14_reranker_cpu_vs_gpu.py` — Verifying CUDA vs CPU Cross-Encoder latency (`~36.5ms` vs `~451ms`)
15. `15_reranker_score_interpretation.py` — Why logits (`-10..+10`) are relevance rankers, NOT entailment probability
16. `16_evidence_redundancy_mmr.py` — Balancing similarity vs redundancy with Maximal Marginal Relevance
17. `17_multi_doc_evidence_coverage.py` — Measuring complete multi-policy evidence coverage (`EVAL-024`)
18. `18_query_decomposition.py` — Conservative entity-preserving splitting of multi-clause queries
19. `19_bounded_multi_hop.py` — Deterministic max-2-round multi-hop without agent loops
20. `20_extractive_compression.py` — Query-focused sentence compression removing intra-chunk noise
21. `21_hnsw_parameter_tuning.py` — Isolated ChromaDB 1.5.9 scaling (`m=16/ef=64` vs `m=48/ef=200`)
22. `22_retrieval_caching_invalidation.py` — LRU+TTL hit latency vs automatic corpus-fingerprint invalidation
23. `23_ablation_metrics_inspection.py` — Reading real 7-config retrieval & E2E ablation numbers
24. `24_legacy_vs_revised_scoring.py` — Mandatory claims vs optional supporting details & equivalent negations
25. `25_holdout_generalization_audit.py` — Auditing unseen 12-question holdout (`Baseline A` vs `Frozen G`)
26. `26_multi_model_gpu_coexistence.py` — Measuring MiniLM + Cross-Encoder + Qwen2.5:3b inside 6GB RTX 4050 VRAM
27. `27_advanced_rag_end_to_end.py` — Live end-to-end Phase 8 RAG trace with Ollama `qwen2.5:3b`

