# Phase 7 RAG System Architecture (`ai/rag/`)

## 1. End-to-End Pipeline Flow

```text
Employee Question
    ↓
Input Validation & NFC Normalization (ai/rag/query_processor.py)
    ↓
Conversation-Aware Follow-Up Resolution (ai/rag/conversation_context.py)
    ↓
MiniLM 384-d Query Embedding + ChromaDB Search + Active SQLite Verification (ai/rag/retriever.py)
    ↓
Transparent Evidence Filtering, Dedup, Ambiguity & Conflict Checks (ai/rag/evidence_selector.py)
    ↓
Qwen2.5 BPE Token Budgeting & Evidence Packing (ai/rag/token_budget.py + context_builder.py)
    ↓
Grounded Untrusted-Data Prompt Construction (ai/rag/prompt_builder.py)
    ↓
Guarded Local Ollama Qwen2.5 Generation / SSE Streaming (ai/rag/pipeline.py + streaming.py)
    ↓
Citation Snapshot & Numeric/Policy-ID Consistency Audit (ai/rag/citation_manager.py + answer_validator.py)
    ↓
Explicit Status Resolution: answered / insufficient_evidence / clarification_required / conflicting / validation_failed (ai/rag/abstention.py)
    ↓
Transactional SQLite Conversation & RAG Trace Persistence (ai/rag/storage.py)
```

---

## 2. Module Responsibilities (`ai/rag/` — 18 Modules)

- `config.py`, `models.py`: Validated Phase 7 defaults (`top_k=5`, `temperature=0.1`, `top_p=0.9`, `top_k_sampling=20`, `max_output_tokens=512`, `context_length=4096`) and strongly typed trace dataclasses.
- `query_processor.py`, `conversation_context.py`: Preserves negations, currency/numbers, and `POL-XXX-NNN` IDs while rewriting short conversational follow-ups safely.
- `retriever.py`: Reuses Phase 5 `SemanticSearchPipeline` (`heading_plus_text`) and `AuthoritativeSQLiteStore` without duplicating embedding or Chroma indexing code.
- `evidence_selector.py`, `abstention.py`: Multi-signal answerability, cross-document divergence detection, conditional clarification cues, and explicit employee abstention messaging.
- `token_budget.py`, `context_builder.py`, `prompt_builder.py`: Loads `Qwen/Qwen2.5-3B-Instruct` BPE tokenizer from `storage/tokenizer_cache/` cleanly (with labeled `estimated_bpe` fallback) and packs `[EVIDENCE E#]` reference blocks.
- `citation_manager.py`, `answer_validator.py`: Resolves `[E#]` tags against active SQLite hashes and checks numbers, policy IDs, and prompt-injection leaks with at most 1 bounded corrective retry.
- `pipeline.py`, `streaming.py`, `storage.py`, `evaluation.py`, `diagnostics.py`: Synchronous/SSE execution, SQLite trace storage (`rag_runs`, `rag_retrieved_evidence`, `rag_citations`, `rag_evaluation_*`), 46-query evaluator, and latency/VRAM benchmark runner.

