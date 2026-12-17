# Prompt Engineering & Template Design Guide

Implemented in [chat_templates.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/chat_templates.py) and [prompt_builder.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/prompt_builder.py).

## 1. Message Roles vs. Raw String Concatenation
Structured APIs (`/api/chat`) separate **`system`**, **`user`**, and **`assistant`** messages so Ollama applies `qwen2.5:3b`'s native ChatML delimiters (`<|im_start|>role\n...\n<|im_end|>`) automatically. We never inject raw `<|im_start|>` tokens into user prompts.

## 2. Seven Built-in Phase 6 Templates
1. **`general_assistant`:** Default assistant explicitly instructed that internal Nexora company documents are **not** connected yet (Phase 7 RAG).
2. **`technical_explanation`:** Concise engineering breakdowns with concrete examples.
3. **`summarization`:** Strict 3–5 bullet extractive summary bounded to user-supplied text.
4. **`structured_extraction`:** Rule/date/dollar key-value extraction marking absent details as `'Not specified'`.
5. **`classification`:** Single-label classification + 1-sentence rationale.
6. **`json_generation`:** Strict schema-only JSON output without prose/code fences.
7. **`manual_context_qa`:** Manual paste-context Q&A experiment refusing with `'Insufficient information in the supplied context.'` when missing—never queries ChromaDB automatically!

