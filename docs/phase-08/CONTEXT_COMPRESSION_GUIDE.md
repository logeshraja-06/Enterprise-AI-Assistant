# Extractive Context Compression Guide

## Why Extractive (Not Generative LLM) Compression?

Calling an extra LLM call to summarize retrieved chunks adds hundreds of milliseconds of latency and risks dropping critical numbers or flipping negations. `ai/rag/context_compression.py` instead uses **zero-LLM extractive line/clause pruning**:

1. **Preserves Small Chunks Intact**: Any chunk under `target_max_tokens_per_chunk` passes through untouched.
2. **Hard-Keep Clauses**: Any line/sentence containing:
   - Numbers, currencies (`$75`), percentages (`4%`, `100%`), dates
   - Policy identifiers (`POL-HR-001`, etc.)
   - Negation & restriction keywords (`not`, `never`, `cannot`, `prohibited`, `forbidden`, `unless`, `however`, `except`, `probation`, `mandatory`, `deadline`, `expire`, `must`)
   - Lexical query terms
   is unconditionally preserved.
3. **Noise Pruning**: Only generic preamble/filler (`Document Header`, `Purpose and Scope` boilerplate) in oversized blocks is trimmed, with exact before/after token telemetry recorded (`compression_applied`, `reduction_percent`).

## Measured Impact

In our frozen `G_full_advanced_multihop` configuration:
- Reduced prompt clutter for `qwen2.5:3b`, helping achieve the **fastest median E2E latency** across all evaluated primary configurations (**`1054.66 ms`** vs **`1238.10 ms`** for Phase 7 dense baseline `A`, despite running both hybrid retrieval and CUDA Cross-Encoder reranking!).
- Eliminated intra-chunk distractions on `EVAL-023` (gift card exception) and `EVAL-024` during development evaluation (`10/10`).

