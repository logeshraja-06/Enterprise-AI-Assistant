# Decoder-Only Transformer Architecture (`qwen2.5:3b` vs. `all-MiniLM-L6-v2`)

## 1. Verified Architecture Telemetry (`/api/show` on `qwen2.5:3b`)

Inspected directly from local Ollama `/api/show` (no fabricated internals):

| Structural Attribute | `all-MiniLM-L6-v2` (Phase 4) | `qwen2.5:3b` (Phase 6 Verified) |
|---|---|---|
| **Transformer Type** | Encoder-Only (`BertModel`) | Decoder-Only (`qwen2`) |
| **Parameter Count** | `22,713,216` (`22.7M`) | `3,085,938,688` (`~3.09B` / reported `3.1B`) |
| **Layers (`block_count`)** | `6` | `36` |
| **Hidden Dimension** | `384` | `2048` (`embedding_length`) |
| **Query Attention Heads** | `12` | `16` (`attention_head_count`) |
| **KV Attention Heads (GQA)** | `12` (MHA, no KV cache needed) | `2` (`attention_head_count_kv`, 8:1 Grouped-Query Attention!) |
| **Position Encoding** | Learned absolute (`max=512`) | Rotary Position Embeddings (**RoPE**, `rope_freq_base=1000000`) |
| **Max Context Length** | `256` (SentenceTransformer cap) | `32,768` trained (`4,096` active default for 6GB VRAM safety) |
| **Attention Masking** | Bidirectional (`mask=1` all non-pad tokens) | Causal upper-triangular `-∞` mask (left-to-right only) |
| **Runtime Output** | Mean-pooled L2 vector `(384,)` | Autoregressive token stream until `<|im_end|>` / EOS |

## 2. Internal Pipeline Diagram (Conceptual)

```text
Structured Chat Messages (`system`, `user`, `assistant`)
   │  ChatML template formatting inside Ollama (`<|im_start|>role ... <|im_end|>`)
   ▼
Token IDs ──▶ Token Embedding Table (vocab_size × 2048)
   │
   ▼  × 36 Decoder Blocks (each block applies):
   │   ├── Pre-RMSNorm + Causal Self-Attention (16 Q heads, 2 GQA KV heads + RoPE)
   │   │      └── Reads/updates KV Cache for past positions j <= i (never future j > i)
   │   ├── Residual Add (+)
   │   └── Pre-RMSNorm + SwiGLU Feed-Forward Network + Residual Add (+)
   ▼
Final RMSNorm ──▶ LM Head Linear Projection ──▶ Vocabulary Logits
   │
   ▼  Temperature + Top-K (40) + Top-P (0.90) + Softmax Sampling
Next Token ID ──(append & loop via KV Cache until EOS or `num_predict`)──▶ Streamed Delta
```

> [!NOTE]
> Ollama exposes runtime metadata (`block_count`, `attention_head_count`, `attention_head_count_kv`), final generated tokens, and timing nanoseconds. It does **not** return raw per-layer hidden tensors or attention weight matrices via `/api/chat`; conceptual visualizations in `LLM Studio` are explicitly labeled as educational simulations.

