# Phase 7 GPU & RAG Stage Latency Benchmark Report

> **Test Environment:** Windows 11, NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, driver `610.91`), 12 logical cores, `15.65 GiB` RAM, PyTorch `2.14.1+cu126` (`all-MiniLM-L6-v2` CUDA), ChromaDB `1.5.9`, Ollama `v0.40.22` (`qwen2.5:3b`, `Q4_K_M`, `num_ctx=4096`).

---

## 1. Stage-by-Stage Warm RAG Latency (`N = 5` Measured Warm Iterations, `task-2169`)

| Pipeline Stage | First Run (`ms`) | Warm Median (`ms`) | Warm p95 (`ms`) |
| :--- | :---: | :---: | :---: |
| `query_processing_ms` | `0.07` | `0.14` | `0.21` |
| `retrieval_end_to_end_ms` (MiniLM + Chroma + SQLite) | `43.49` | `44.35` | `104.28` |
| `evidence_selection_ms` | `1.15` | `4.06` | `8.58` |
| `context_assembly_ms` (Qwen BPE tokenizer) | `5.50` | `10.87` | `23.89` |
| `prompt_prefill_ms` (Ollama prefill) | `157.13` | `139.54` | `191.33` |
| `generation_ms` (Ollama decode) | `721.17` | `629.28` | `1,072.97` |
| `validation_ms` (Citations + numeric audit) | `2.45` | `2.61` | `4.14` |
| **End-to-End Total** | **`773.94`** | **`699.45`** | **`1,153.68`** |

Across the full `N = 46` evaluation run (`36` primary + `10` challenge): **Median `1,082.36 ms`, p95 `4,011.00 ms`**.

---

## 2. RTX 4050 VRAM & System RAM Coexistence (`MiniLM CUDA` + `Qwen2.5 Q4_K_M`)

| Snapshot | GPU Used (`MiB`) | GPU Free (`MiB`) | Backend Process RSS (`MiB`) |
| :--- | :---: | :---: | :---: |
| **Idle Baseline (Phase 0 Audit)** | `284` | `5,637` | — |
| **Coexistence Before Benchmark** | `2,599` | `3,322` | `1,331.57` |
| **Context Window Impact (`num_ctx=2048`)** | `2,495` | `3,426` | `1,333.61` |
| **Context Window Impact (`num_ctx=4096`)** | `2,564` | `3,357` | `1,333.64` |

**Key Observation:** Reconfiguring `num_ctx` between `2048` and `4096` triggers an Ollama runner reallocation (`~10.9 s` reload spike). Keeping `num_ctx=4096` constant avoids model churn while consuming only **`~2.56 GiB` total VRAM** (`3.36 GiB` free headroom remaining on the 6GB RTX 4050).

