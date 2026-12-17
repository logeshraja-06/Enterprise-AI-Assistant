# Context Window Management & KV Cache Architecture

## 1. Pre-Flight Accounting vs. Runtime Token Counts (`token_accounting.py`)
- **Do NOT reuse Phase 3 MiniLM WordPiece counts:** MiniLM (`30,522` vocab) and Qwen2.5 (`151k+` byte-level BPE vocab) tokenize identifiers, whitespace, and punctuation differently.
- **Dual Reporting:** Before inference, [token_accounting.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/token_accounting.py) computes a conservative pre-flight estimate (`estimated_bpe_pre_flight_heuristic = max(chars/3.4, words*1.38) + 6 tokens/message`). After Ollama completes, [generation.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/generation.py) records Ollama's exact runtime token counts (`prompt_eval_count`, `eval_count`) with source labeled `ollama_runtime_exact`.

## 2. Turn-Preserving Truncation (`context_manager.py`)
`fit_messages_to_context_budget()`:
1. Reserves `max_tokens + 64` safety tokens inside `context_length` (`4096` default).
2. Unconditionally preserves the `system` prompt and the latest `user` message. If those alone exceed the prompt budget, raises `400 CONTEXT_BUDGET_EXCEEDED` instead of silently truncating instructions.
3. Walks historical turns newest-to-oldest, evicting **oldest complete `(user, assistant)` turns together** cleanly when budget runs low (`truncated=True`, `dropped_message_count` logged in `ContextBudgetReport`).

## 3. Grouped-Query Attention (GQA) KV Cache Memory
Thanks to `qwen2.5:3b` using **Grouped-Query Attention** (`16` query heads sharing **`2` KV heads**), KV cache memory at FP16 scales cleanly:
$$\text{KV Cache (MiB)} = \frac{2 \times 36 \text{ layers} \times 2 \text{ KV heads} \times 128 \text{ head\_dim} \times C \times 2 \text{ B}}{1024^2}$$
- `ctx = 2048`: **`72.00 MiB`**
- `ctx = 4096`: **`144.00 MiB`**
- `ctx = 8192`: **`288.00 MiB`**

