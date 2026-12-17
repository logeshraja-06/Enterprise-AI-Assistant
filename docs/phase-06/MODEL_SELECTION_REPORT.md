# Local Model Selection & Phase 5 Technical Limitations Review

## 1. Phase 5 Limitations Explicitly Recorded Before Phase 6
- **Recall Scope:** Phase 5 `Recall@5 = 1.0000` (`MRR = 0.9354`) covers ONLY the `24` answerable Nexora questions annotated via provisional span labels (`retrieval_relevance_labels.json`), NOT end-to-end chatbot factual accuracy.
- **Synthetic HNSW Recall Investigation (`0.60` @ 1k, `0.40` @ 10k):** Inspecting [diagnostics.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/retrieval/diagnostics.py#L180-L233) showed why synthetic random-vector recall was low: (a) it generated isotropic uniform `N(0,1)` vectors which lack natural semantic clustering (hubness & orthogonal concentration in 384 dims), (b) used **only 1 random query** (`1/5 = 0.20` quantization noise) rather than averaging over multiple representative queries, and (c) used default `ef_search = 64, max_neighbors = 16`. Re-tuning HNSW breadth across multi-query clustered distributions is logged cleanly as a **Phase 8** task.
- **Local-Only Security:** Existing APIs remain unauthenticated (`localhost` only) until auth/RBAC is added in future security phases.

## 2. RTX 4050 (6 GB VRAM) Candidate Comparison & Selection

| Candidate Model | Param Count | Est. Q4 Download | Theoretical Fits 6GB Alongside MiniLM? | Decision |
|---|---|---|---|---|
| **`qwen2.5:3b`** | **~3.09B** (`3.1B`) | **`1.797 GiB`** (`1.9 GB`) | **Yes (`~2.49 GB` total GPU VRAM measured)** | **Selected Primary Default** |
| `qwen2.5:1.5b` | ~1.54B | ~1.0 GB | Yes | Optional lightweight catalog candidate (not pulled) |
| `llama3.2:3b` | ~3.21B | ~2.0 GB | Yes | Optional comparison catalog candidate (not pulled) |
| `gemma3:4b` | ~4.30B | ~3.3 GB | Tight at high ctx | Optional catalog candidate (not pulled) |
| `7B+` models (e.g. `7B Q4`) | ~7.6B | ~4.7+ GB | Very tight / CPU spill alongside MiniLM + KV cache | Rejected as default |

**Verified `qwen2.5:3b` Selection Rationale:**
1. Installed cleanly (`digest: 357c53fb659c...`, `size: 1.797 GiB`, `quantization: Q4_K_M`, `MIT License`).
2. Loads `100%` onto the RTX 4050 GPU (`placement = "gpu"`), leaving **`> 3.4 GiB` VRAM headroom** even while `all-MiniLM-L6-v2` runs CUDA inference simultaneously!
3. Delivers **`~72 tok/s`** generation speed and **`~73 ms`** warm Time to First Token while respecting strict JSON formatting and manual-context grounding rules.

