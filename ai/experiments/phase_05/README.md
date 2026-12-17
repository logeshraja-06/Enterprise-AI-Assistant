# Phase 5 Educational Experiments — Vector Databases & Semantic Retrieval

Twenty standalone Python learning scripts demonstrating vector database internals, ChromaDB HNSW storage, exact NumPy vs. approximate nearest-neighbor retrieval, synchronization lifecycles, and IR evaluation metrics.

## Scripts

| # | Script | Core Concept |
|---|---|---|
| 01 | `01_vector_db_fundamentals.py` | SQLite relational store vs. ChromaDB derived vector index |
| 02 | `02_persistent_chroma_collection.py` | Explicit cosine-space collection setup (`embedding_function=None`) |
| 03 | `03_adding_existing_embeddings.py` | Idempotent upsert of precomputed 384-d float32 vectors |
| 04 | `04_retrieving_stored_vectors.py` | Fetching stored vectors & metadata by ID |
| 05 | `05_manual_cosine_similarity.py` | Manual NumPy cosine similarity vs. dot product & Euclidean distance |
| 06 | `06_manual_exact_nn_search.py` | Brute-force NumPy exact nearest-neighbor matrix scan |
| 07 | `07_top_k_retrieval.py` | Top-K ranking behavior (`K = 1, 3, 5`) |
| 08 | `08_query_embedding_generation.py` | Encoding queries with the pinned MiniLM model & validation |
| 09 | `09_metadata_filtering.py` | Filtered semantic search (`policy_id`, `category`) |
| 10 | `10_chroma_vs_numpy_comparison.py` | Exact NumPy reference vs. ChromaDB HNSW parity |
| 11 | `11_hnsw_graph_concept.py` | HNSW config inspection & 1,000-vector synthetic recall/latency |
| 12 | `12_cosine_distance_vs_similarity.py` | Verifying `cosine_similarity = 1 - cosine_distance` |
| 13 | `13_similarity_threshold_behavior.py` | Answerable vs. ambiguous vs. unanswerable score ranges |
| 14 | `14_sqlite_chroma_sync.py` | Outbox sync jobs, idempotent skip & vector round-trip |
| 15 | `15_stale_vector_cleanup.py` | Pruning orphaned/stale vectors safely in isolated store |
| 16 | `16_retrieval_evaluation_dataset.py` | Inspecting non-circular authoritative relevance labels |
| 17 | `17_hit_rate_precision_recall.py` | Computing Hit Rate@K, Precision@K, and Recall@K |
| 18 | `18_mrr_and_ndcg.py` | Computing MRR and logarithmic nDCG@K |
| 19 | `19_chunking_retrieval_comparison.py` | Fixed-size vs. recursive vs. structure-aware retrieval ablation |
| 20 | `20_semantic_retrieval_limitations.py` | Numerical conflicts and negation blind spots in dense search |

## Run All Experiments

```powershell
& "backend\.venv\Scripts\python.exe" ai\experiments\phase_05\run_all.py
```

