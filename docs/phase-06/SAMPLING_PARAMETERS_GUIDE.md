# Sampling Parameters Guide

Validated inside `GenerationParameters` ([config.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/config.py)):

| Parameter | Phase 6 Default | Validated Bounds | Role & Caution |
|---|---|---|---|
| `temperature` | `0.2` | `0.0` – `2.0` | Scales logit confidence before Softmax. `0.0` reduces randomness but **never guarantees factual correctness or cross-hardware bitwise determinism**. |
| `top_k` | `40` | `1` – `200` | Truncates sampling pool to top $K$ vocabulary tokens. **Distinct from Phase 5 Retrieval Top-K** (vector search chunks). |
| `top_p` | `0.9` | `(0.0, 1.0]` | Nucleus sampling keeping cumulative probability mass $\ge P$. |
| `max_tokens` (`num_predict`) | `512` | `16` – `4096` (strictly `< context_length`) | Hard cap on output tokens preventing runaway generation loops. |
| `context_length` (`num_ctx`) | `4096` | `512` – `32768` | Active KV cache window allocated on GPU VRAM. |
| `repeat_penalty` | `1.1` | `0.5` – `2.0` | Discourages verbatim token loops while avoiding over-penalizing valid technical identifiers. |
| `seed` | `null` | Optional `int` | Best-effort pseudo-random seed for sampling repeatability in experiments. |
| `stop_sequences` | `[]` | Up to `8` strings | Custom termination strings passed cleanly to Ollama. |

