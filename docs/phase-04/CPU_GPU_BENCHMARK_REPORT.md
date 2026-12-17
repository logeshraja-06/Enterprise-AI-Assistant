# CPU vs. RTX 4050 CUDA Benchmark Report (Phase 4)

Measured directly via [`ai/embeddings/diagnostics.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/diagnostics.py) on the actual 54 active Nexora policy chunks (`heading_plus_text`, 50–214 encoded tokens, mean 101.65 tokens).

## 1. Benchmark Methodology
- **Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (`6140 MiB` VRAM), Windows 11, 12-core CPU host (`15.65 GB` RAM).
- **Software**: `torch 2.14.1+cu126`, `sentence-transformers 5.7.0`, `all-MiniLM-L6-v2` rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- **Protocol**: `2` uncounted warm-up runs per configuration followed by **`5` timed repetitions**, reporting **median** and **p95** latency. All CUDA timings invoke `torch.cuda.synchronize()` before starting/stopping timers to eliminate async kernel queue illusions.
- **Precision Baseline**: `float32` (with experimental `float16` comparison on CUDA batch size `16`).

## 2. Measured Single-Text & Corpus Batch Latency
| Workload | Device | Precision | Batch Size | Median (ms) | p95 (ms) | Throughput (emb/s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Single text (1) | CPU | float32 | 1 | `45.877` | `47.508` | — |
| Single text (1) | CUDA | float32 | 1 | `24.888` | `25.945` | — |
| 54-chunk corpus | CPU | float32 | 1 | `2870.637` | `2928.174` | `18.81` |
| 54-chunk corpus | CPU | float32 | 8 | **`2459.492`** | `2488.170` | **`21.96`** |
| 54-chunk corpus | CPU | float32 | 16 | `2498.282` | `2632.929` | `21.61` |
| 54-chunk corpus | CPU | float32 | 32 | `3026.360` | `3071.318` | `17.84` |
| 54-chunk corpus | CUDA | float32 | 1 | `1235.008` | `1423.138` | `43.72` |
| 54-chunk corpus | CUDA | float32 | 8 | `178.704` | `370.656` | `302.18` |
| 54-chunk corpus | CUDA | float32 | 16 | `115.340` | `121.440` | `468.18` |
| 54-chunk corpus | CUDA | float32 | 32 | **`108.051`** | **`109.302`** | **`499.76`** |
| 54-chunk corpus (exp.) | CUDA | float16 | 16 | `137.020` | `148.164` | `394.10` |

## 3. Memory & Numerical Agreement Measurements
- **Host Process RSS**: `992.86 MiB` (CPU run) → `1555.88 MiB` (after CUDA runtime + model initialization).
- **GPU VRAM Usage (RTX 4050, 6140 MiB total)**:
  - Active Allocated VRAM: **`94.78 MiB`** (~1.5% of 6 GB)
  - Cached Reserved VRAM: `270.00 MiB`
  - Peak Allocated VRAM (during batch inference): **`207.22 MiB`**
- **Model Load / Device Switch Latency**:
  - Cold offline model load (after OS process start): `22,056.58 ms` (dominated by initial `torch` / `transformers` library import + disk load)
  - In-memory device switch CPU ↔ CUDA: `60.114 ms` (→ CPU), `161.812 ms` (→ CUDA)
- **CPU FP32 vs. CUDA FP32 Output Agreement (all 54 chunks)**:
  - Max absolute coordinate difference: **`1.86e-07`**
  - Mean absolute coordinate difference: **`3.16e-08`**
  - Min / Mean Cosine Agreement: **`1.0` / `1.0`**
- **CUDA FP16 vs. FP32 Agreement (`batch_size=16`)**: Mean cosine agreement `0.9999998`.

## 4. Engineering Takeaways
1. **Batching Transforms GPU Speedup**: At `batch_size=1`, RTX 4050 CUDA is only `1.84x–2.32x` faster than CPU because per-batch Python tokenization + host-to-device copy dominates. At `batch_size=32`, CUDA reaches **`499.76 emb/s` (`108.051 ms` vs `3026.360 ms` CPU — `28.0x` speedup)**!
2. **Largest Batch Is Not Automatically Fastest on CPU**: On CPU, `batch_size=8` (`2459.492 ms`) outperformed `batch_size=32` (`3026.360 ms`) because batching 32 variable-length chunks forces all shorter rows to pad up to the longest sequence (`214` tokens), inflating CPU attention FLOPs.
3. **FP32 Baseline Retained Over FP16**: On this tiny 22.7M-parameter model and 54-chunk corpus, experimental FP16 (`137.02 ms` at `bs=16`) was slightly slower than FP32 (`115.34 ms` at `bs=16`) due to precision-casting overhead. We retain `float32` as the validated default.

