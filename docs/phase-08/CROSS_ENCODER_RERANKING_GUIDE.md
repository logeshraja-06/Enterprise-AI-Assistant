# Cross-Encoder Neural Reranking (`ms-marco-MiniLM-L6-v2`)

## Architecture: Bi-Encoder vs. Cross-Encoder

| Property | Stage 1 Bi-Encoder (`all-MiniLM-L6-v2`) | Stage 2 Cross-Encoder (`ms-marco-MiniLM-L6-v2`) |
| --- | --- | --- |
| Token Interaction | Independent embeddings, late cosine | Joint full self-attention across `[CLS] Q [SEP] D [SEP]` |
| Output | 384-d L2-normalized vector | Single scalar ranking logit |
| Indexing Complexity | $O(1)$ HNSW lookup on precomputed corpus | $O(K)$ live forward passes (Top-15 funnel) |
| Pinned Revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` (`apache-2.0`) |
| Weights File | Cached `storage/model_cache/` | `model.safetensors = 90,870,598` bytes |

## CPU vs. RTX 4050 CUDA Benchmark (`phase8_stage1_diagnostics.json`)

| Execution Device | Cold (+ Load) ms | Warm Median ms | Process RSS (MiB) | GPU VRAM (MiB) |
| --- | --- | --- | --- | --- |
| CPU | `2949.16 ms` | `451.01 ms` | `1355.48` | `424` (MiniLM baseline) |
| CUDA (RTX 4050) | `151.81 ms` | **`36.53 ms`** (**12.3x faster**) | `1379.34` | `608` (`+184 MiB`) |

Selected default execution device: **`cuda`** (`auto` resolves to `cuda` on RTX 4050 and falls back safely to `cpu`).

## Observed Limitations & Score Semantics

- Cross-Encoder logits rank relevance; they do **not** verify factual entailment or negation (`15_reranker_score_interpretation.py`).
- Inputs exceeding `512` tokens are tracked via `truncated_inputs_count` (`13_reranker_truncation_audit.py`) so truncation is never silent.
- On Nexora's 54 concise HR/Finance chunks, MS MARCO reranking slightly lowered single-hop `MRR` (`0.9375 -> 0.8889`) compared to Hybrid RRF because the reranker was trained on web Bing passages rather than internal policy headers, while improving `EVAL-024` multi-policy coverage (`0/1 -> 1/1`).

