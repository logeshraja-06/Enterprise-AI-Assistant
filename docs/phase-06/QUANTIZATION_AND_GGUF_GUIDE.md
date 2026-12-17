# Quantization and GGUF Guide

## 1. Numeric Precisions & GGUF Format
- **GGUF (GPT-Generated Unified Format):** Single-file binary container created by `llama.cpp` storing tensor weights, tokenizer vocabulary, RoPE hyperparameters, and ChatML prompt templates together cleanly without external JSON weight shards.
- **Why Quantize Weights:** A `3.09B` parameter model needs `11.51 GB` in `FP32` (4 B/param) and `5.76 GB` in `FP16`/`BF16` (2 B/param)—neither fits comfortably in a `6 GB` laptop GPU once KV cache (`144 MiB` @ 4096 ctx) and CUDA buffers (`~320 MiB`) are added.
- **INT8 (`Q8_0`):** ~1.0625 B/param (`3.06 GB` weights + FP16 block scales every 32 weights). Nearly lossless, ~3.51 GB estimated.
- **4-Bit Quantization (`Q4_0` vs. `Q4_K_M`):** Not all 4-bit methods are equal!
  - `Q4_0` compresses uniform 32-weight blocks (`16 B` weights + `2 B` FP16 scale = `4.5 bits/weight`).
  - **`Q4_K_M` (verified on `qwen2.5:3b`):** K-quant mixed precision using hierarchical 256-weight super-blocks (`~4.5 bits/weight` effective, storing 6-bit/FP16 higher precision for sensitive attention/output layers like `attn_v` and `ffn_down`!).

## 2. Five Memory Quantities Never to Confuse

| Metric | Meaning for `qwen2.5:3b` (`Q4_K_M`) | Measured / Calculated Value |
|---|---|---|
| **Model Parameter Count** | Total neural network scalar weights | `3,085,938,688` (`3.09B`) |
| **Quantized GGUF File Size** | Disk weight size on `E:` drive | `1.797 GiB` (`1,929,912,420` bytes) |
| **FP16 GQA KV Cache (`ctx=4096`)** | $2 \cdot 36 \cdot 2 \cdot 128 \cdot 4096 \cdot 2$ bytes | `144.00 MiB` |
| **Runtime Process RAM (RSS)** | Python + CUDA host buffers (`nvidia-smi` + `psutil`) | `~1,232 MiB` backend RSS |
| **Actual GPU VRAM Used (`nvidia-smi` / `/api/ps`)** | Resident Q4_K_M weights + KV cache + CUDA ctx + MiniLM | **`2,489 MiB` total used** (`3,432 MiB` still free) |

