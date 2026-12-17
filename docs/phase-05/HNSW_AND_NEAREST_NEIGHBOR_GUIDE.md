# HNSW and Nearest-Neighbor Search Guide

## 1. Brute-Force Exact Search vs. Approximate Nearest Neighbors

- **Brute-Force / Exact $K$-Nearest Neighbors ($K$-NN):** Computes similarity against every vector in the corpus via a dense matrix multiplication ($Q \cdot M^T$, cost $O(N \cdot D)$), then sorts or partitions the top $K$ items.
  - **Pros:** Guaranteed 100% exact top-$K$ ordering (`exact_search.py`). Zero graph memory overhead.
  - **Cons:** Query cost scales linearly with dataset size $N$.
- **Approximate Nearest Neighbor (ANN) via HNSW:** **Hierarchical Navigable Small World (HNSW)** inserts vectors into a multi-layer proximity graph so search begins with long-range skip edges in sparse upper layers and greedily descends to dense layer 0.
  - **Pros:** Sub-linear query latency on large corpora (hundreds of thousands to millions of vectors).
  - **Cons:** Small probability of missing a true nearest neighbor (recall vs. latency trade-off), plus extra graph RAM/storage overhead.

## 2. Installed ChromaDB `1.5.9` HNSW Parameters

Inspected directly from `collection.configuration_json["hnsw"]` on `nexora_policies_structure__2a66614e5ed1`:

| Parameter | Configured Value | Role |
|---|---|---|
| `space` | `cosine` | Distance metric (`1 - cosine_similarity`) |
| `ef_construction` | `100` | Dynamic candidate list width during index insertion (higher → better graph quality, slower build) |
| `ef_search` | `64` | Dynamic candidate beam width during query traversal (higher → higher recall, slightly slower search) |
| `max_neighbors` | `16` | Maximum bidirectional graph degree $M$ per node at non-zero layers |
| `resize_factor` | `1.2` | ChromaDB internal HNSW capacity growth factor |
| `sync_threshold` | `1000` | ChromaDB HNSW segment persistence threshold |

> [!NOTE]
> The conceptual HNSW layer diagram shown on the **Retrieval Lab** UI is explicitly labeled conceptual—it illustrates skip-list traversal rather than inspecting internal C++ `hnswlib` pointer adjacency lists.

## 3. Why NumPy Exact Search Beats HNSW on Tiny or Random Vectors

In our measured benchmarks (`ai/retrieval/diagnostics.py`):
- **54 real policy vectors:** ChromaDB HNSW median `4.893 ms` vs. SQLite-loaded Exact NumPy `8.687 ms` (Exact NumPy's `8.687 ms` includes reading `54` BLOB rows from SQLite each call; in-memory matrix scan alone is `< 0.1 ms`).
- **1,000 random unit vectors (in-memory matrix vs. Chroma HNSW):** NumPy scan `0.214 ms` vs. Chroma HNSW `5.156 ms` (with HNSW recall@5 = `0.60` on uniform isotropic random noise).
- **10,000 random unit vectors:** NumPy scan `1.830 ms` vs. Chroma HNSW `7.317 ms` (`recall@5 = 0.40` on isotropic random vectors without semantic clusters).

**Key Takeaway:** Vector databases shine when $N$ grows into $10^5$–$10^7$ vectors, when combining **pre-filtered metadata `where` queries** with disk persistence, and when keeping application RAM separate from vector memory. On small corpora (`54` vectors), brute-force NumPy is an ideal exact reference oracle (`100%` agreement verified against ChromaDB on all `24` answerable queries!).

