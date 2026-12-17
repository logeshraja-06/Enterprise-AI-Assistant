# Phase 6 LLM Behavioral & Prompt Engineering Evaluation Report

> [!IMPORTANT]
> This benchmark evaluates generative capabilities (**instruction adherence, classification, JSON syntax compliance, multi-turn context retention, and manual-context handling**) across `30` controlled prompts ([llm_eval_prompts.json](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/datasets/evaluation/llm_eval_prompts.json)). It is strictly independent of the `36`-question Phase 5 policy retrieval set reserved for Phase 7 RAG evaluation, and does **not** use unvalidated LLM judges.

---

## 1. Overall Results (`qwen2.5:3b`, `Q4_K_M`, GPU)

| Metric | Measured Result |
|---|---|
| Prompts Evaluated | `30 / 30` |
| Strict JSON Schema Compliance (`json.loads` + all required keys) | **`4 / 4` (`100.0%`)** (`LLM-015`..`LLM-018`) |
| Median Generation Speed | **`68.54 tok/s`** |
| Unsupported-Context Abstention (`LLM-025`, `LLM-026`) | `2 / 2` abstained cleanly (`"Insufficient information"`) |
| Notable Observed Weaknesses (No Cherry-Picking) | `LLM-012` zero-shot domain classification (`Security` instead of `HR` on caregiver leave excerpt); `LLM-028` paraphrased `"prohibited"` as `"not allowed"` missing literal substring match |

## 2. Six-Strategy Prompt Engineering Comparison (`POST /api/llm/evaluation/run`)

Identical input text (`"Expense submissions must be submitted within 30 calendar days via Nexora SpendFlow; meal limit is $50/day."`, `temperature = 0.1`, `context_length = 4096`):

| Prompt Strategy | Prompt Tok | Eval Tok | Gen Speed (tok/s) | Duration (ms) | Observed Behavior |
|---|---|---|---|---|---|
| `zero_shot` | 62 | 119 | 69.24 | 1796.83 | Verbose numbered list with filler wrap-up |
| `few_shot` | 106 | **15** | **70.78** | 297.91 | Matched exact `30 calendar days \| Nexora SpendFlow \| $50/day` format cleanly |
| `structured_instructions` | 62 | 26 | 67.65 | 470.08 | Clean 3-bullet extraction (`- Deadline / - System / - Monetary Cap`) |
| `role_based` | 59 | 49 | 70.03 | 781.48 | Auditor tone prose mentioning internal controls |
| `explicit_json_schema` | 67 | 35 | 69.41 | 592.71 | Exact valid JSON (`{"deadline_days": 30, "platform": "Nexora SpendFlow", "daily_meal_usd": 50}`) |
| `manual_supplied_context` | 66 | 5 | 68.32 | **164.48** | Correctly refused unmentioned flight rule: `"Insufficient information."` |

**Takeaway:** Prompt engineering governs structure, conciseness (`15` vs `119` tokens), and refusal formatting cleanly, but **cannot inject private company facts** without Phase 7 RAG retrieval.

