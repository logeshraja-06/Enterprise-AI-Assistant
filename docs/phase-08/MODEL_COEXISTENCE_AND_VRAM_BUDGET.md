# 3-Model GPU Coexistence & RTX 4050 VRAM Budget

## Hardware Baseline

- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` total VRAM, Driver `610.91`, PyTorch CUDA `12.6`)
- **System RAM**: `15.65 GiB`
- **Active Local Models**:
  1. `sentence-transformers/all-MiniLM-L6-v2` (22.7M params, FP32 CUDA)
  2. `cross-encoder/ms-marco-MiniLM-L6-v2` (22.7M params, FP32 CUDA, `+184 MiB` total VRAM delta)
  3. `qwen2.5:3b` (`Q4_K_M`, 3.1B params, active `ctx=4096` via Ollama `v0.40.22`)

## Actual Measured Coexistence Snapshot (`phase8_full_eval_and_ablation.json`)

- **All 3 Models Resident Simultaneously**:
  - Total GPU VRAM Used: **`2682 MiB / 6141 MiB`** (`43.7%` utilization)
  - Free GPU VRAM Remaining: **`3239 MiB`** headroom
  - Python Backend Process RSS: **`813.57 MiB`**
- **Concurrency Safety**: Bounded generation semaphore (`BoundedSemaphore(1)`) prevents multiple concurrent Ollama generations from exhausting KV-cache VRAM on the 6GB GPU, while Cross-Encoder pairwise scoring (`max_length=512`, `batch_size=16`) runs safely under its dedicated `_inference_sem`.

