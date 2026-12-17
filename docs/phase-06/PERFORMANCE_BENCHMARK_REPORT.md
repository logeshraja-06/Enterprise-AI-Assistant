# Phase 6 Hardware Performance & Coexistence Benchmark Report

All figures measured locally via `run_llm_benchmarks()` ([diagnostics.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/diagnostics.py)) on **Windows 11, RTX 4050 Laptop GPU (6,141 MiB total VRAM), 15.65 GiB System RAM, Ollama `v0.40.22`, `qwen2.5:3b` (`Q4_K_M`, 1.797 GiB GGUF)**.

---

## 1. Cold Load, Warm Streaming TTFT & Throughput

| Benchmark Metric | Measured Value | Notes |
|---|---|---|
| Cold model load wall time (after `keep_alive=0` unload) | **`8,750.26 ms`** (`~8.75s`) | Placement: **`gpu`** (`2,163,568,803` bytes VRAM, `0` B CPU RAM spill) |
| Warm streaming TTFT (`3` reps) | **`105.955 ms` median** (`[532.83, 81.22, 105.96] ms`; standalone Exp 19: `73.13 ms`) | First streamed token emitted after prompt prefill |
| Warm prompt prefill speed | **`2,589.86 tok/s` median** | Parallel GPU matrix pass |
| Warm generation decode speed | **`69.72 tok/s` median** (`[60.92, 70.10, 69.72]`; Exp 19: `72.22 tok/s`) | Autoregressive bandwidth-bound decode |

## 2. Output Length Scaling (`num_predict` = 64, 128, 256)

| `max_tokens` | Prompt Tokens | Eval Tokens | Total Duration (ms) | Decode Speed (tok/s) |
|---|---|---|---|---|
| `64` | 46 | 64 | `1,088.64` | `67.37` |
| `128` | 46 | 128 | `1,951.46` | `68.69` |
| `256` | 46 | 256 | `3,816.56` | `67.95` |

## 3. Context Window Residency Comparison (`2048` vs. `4096`)

| `context_length` (`num_ctx`) | Prompt Tokens | Prompt Speed (tok/s) | Decode Speed (tok/s) | Ollama VRAM (`/api/ps`) |
|---|---|---|---|---|
| `2048` | 240 | `699.47` | `65.91` | `2,085,974,179` B (`1,989.3 MiB`) |
| `4096` | 240 | `916.36` | `64.67` | `2,163,568,803` B (`2,063.3 MiB`) |

Notice increasing `num_ctx` from `2048 → 4096` adds **`+74.0 MiB`** runtime VRAM (closely aligning with the `72.0 MiB` FP16 GQA theoretical KV delta!).

## 4. VRAM Lifecycle, MiniLM Coexistence & Clean Unload

| State (`nvidia-smi` + `psutil`) | GPU VRAM Used (MiB) | GPU VRAM Free (MiB) | System RAM Used (GB) | FastAPI Process RSS (MiB) |
|---|---|---|---|---|
| Before LLM load | `247` | `5,674` | `12.09` | `102.12` |
| `qwen2.5:3b` loaded (`ctx=4096`, `gpu`) | `2,403` | `3,518` | `12.83` | `101.39` |
| **`qwen2.5:3b` + PyTorch `MiniLM` (`cuda`) Coexistence** | **`2,528`** | **`3,393`** | `13.73` | `1,281.31` |
| Post `POST /api/llm/models/unload` (`keep_alive=0`, `3,147 ms`) | **`445`** | **`5,476`** | `13.25` | `1,284.73` |

Both **`all-MiniLM-L6-v2` (CUDA)** and **`qwen2.5:3b` (GPU)** run concurrently inside **`~2.53 GB` total system VRAM**, retaining **`> 3.39 GB` free VRAM**—ready for integrated Phase 7 RAG without out-of-memory swapping.

