# Context Assembly & Token Budgeting Guide

## 1. Qwen2.5 BPE Accounting vs. MiniLM Tokens (`ai/rag/token_budget.py`)

Phase 3's MiniLM WordPiece tokenizer (`30,522` vocab) tokenizes text differently from `qwen2.5:3b`'s byte-level BPE tokenizer (`151,643` cached vocab in `storage/tokenizer_cache/`). **MiniLM token counts are never used for LLM context budgeting.**

- When `Qwen/Qwen2.5-3B-Instruct` tokenizer files exist offline in `storage/tokenizer_cache/`, exact token counts are labeled `exact_qwen_tokenizer`.
- If offline tokenizer files are unavailable (e.g., isolated test environments), `token_budget.py` falls back explicitly to `estimated_bpe` (`ai/llm/token_accounting.py`).
- Actual Ollama `prompt_eval_count` and `eval_count` from `/api/chat` are recorded onto `ContextBudgetReport` after inference.

---

## 2. Greedy Priority Packing (`ai/rag/context_builder.py`)

Operating inside `num_ctx = 4096` tokens (safe on RTX 4050 6GB VRAM alongside MiniLM CUDA):

1. Reserves `max_output_tokens` (`512`) + `safety_margin_tokens` (`96`) + `system_prompt` + `user_question`.
2. Caps recent conversation history at `max_history_turns = 4` and at most `25%` of remaining dynamic budget whenever retrieved evidence is present, prioritizing authoritative policy chunks over stale chat turns.
3. Packs ranked `[EVIDENCE E#]` blocks greedily; any chunk exceeding remaining capacity is explicitly logged under `dropped_reasons` (`context_budget_exceeded`), never silently mid-sentence truncated.

