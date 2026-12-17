# Phase 5 Retrieval & Indexing Performance Report

## 1. Measurement Methodology & Hardware
- **Host:** Windows 11 laptop, Python `3.10.11`, PyTorch `2.14.1+cu126`, ChromaDB `1.5.9`
- **Hardware Separation:** Neural query embedding executes on **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** (or explicit CPU fallback), while **ChromaDB HNSW traversal executes strictly on CPU RAM/disk** (`chromadb` does not use CUDA).
- **Baseline:** `float32`, `384` dimensions, `54` indexed vectors across `8` Nexora policies, `repetitions = 5` measured runs after warm-up (`ai/retrieval/diagnostics.py`).

## 2. ChromaDB Initialization, Sync & Storage

| Operation / Footprint | Measured Value |
|---|---|
| Cold ChromaDB `PersistentClient` access | `113.156 ms` |
| Warm collection access | `5.898 ms` |
| Initial 54-vector batched upsert (`sync_6f31bebf8ddaf6`) | `2018.497 ms` |
| Idempotent repeat sync (`54` skipped) | `46.312 ms` |
| `storage/vector_db/chroma/` total storage footprint | **`872,612` bytes** (`~852.2 KiB`) |

## 3. Single-Query Latency Breakdown (CPU vs. CUDA + Chroma vs. Exact)

| Stage / Mode | Median Latency (ms) | p95 Latency (ms) |
|---|---|---|
| Query embedding (`CPU`) | `32.375` | `41.030` |
| Query embedding (`CUDA RTX 4050`) | **`22.470`** | **`27.815`** |
| ChromaDB HNSW search (`54` vectors, Top-5) | **`4.893`** | **`5.157`** |
| Metadata-filtered ChromaDB search (`policy_id` filter) | `5.126` | `10.431` |
| Exact NumPy reference (loading SQLite float32 BLOBs + dot product) | `8.687` | `10.244` |
| Full E2E semantic search across `24` evaluation queries | `40.051` | `64.315` |

## 4. Memory Footprint

- **Host Process RAM (RSS):** `1331.07 MiB` (Python + PyTorch runtime + Transformers + ChromaDB + SQLite)
- **GPU VRAM Allocated:** `95.40 MiB` (`peak_allocated_mib = 152.82 MiB` out of `6,144 MiB`)

## 5. Isolated Synthetic Vector Scaling Benchmark (`1,000` & `10,000` Vectors)

Measured in isolated temporary collections (`384`-d uniform random unit vectors — purely evaluates index structure latency/recall, NOT enterprise policy retrieval quality):

| Synthetic Corpus Size | Isolated Build Time (ms) | Chroma HNSW Median (ms) | Exact In-Memory NumPy Median (ms) | HNSW Recall@5 vs. Exact |
|---|---|---|---|---|
| `1,000` vectors | `654.346` | `5.156` | `0.214` | `0.60` |
| `10,000` vectors | `7870.888` | `7.317` | `1.830` | `0.40` |

**Interpretation:** For dense vectors up to `10,000` rows in RAM, contiguous NumPy BLAS (`mat @ q_rand`) is faster than ChromaDB's Python/SQLite/HNSW IPC layer (`1.83 ms` vs `7.32 ms`), and isotropic random noise without clusters produces lower HNSW graph recall (`0.40–0.60`). Vector databases add decisive value above `~100,000+` vectors, under disk-backed persistence, and for filtered ANN search.

