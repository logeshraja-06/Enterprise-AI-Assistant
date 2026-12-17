# Phase 7 Implementation Plan — Enterprise RAG, Citations & Conversational Knowledge Retrieval

> **Scope:** Build a local, privacy-preserving, source-grounded Retrieval-Augmented Generation (RAG) system connecting Phase 2–5 document ingestion/chunking/embeddings/ChromaDB retrieval with Phase 6 `qwen2.5:3b` (`Ollama`), SQLite trace persistence, citation resolution, conservative answerability/abstention, streaming validation, automated evaluation, 23 educational experiments, and upgraded Nexora frontend workspaces.
> **Strict Exclusion:** No BM25/hybrid search, cross-encoder reranking, HNSW tuning (Phase 8), fine-tuning/LoRA, LangChain/LangGraph, paid cloud APIs, or full RBAC/security hardening (Phase 9).

---

## 1. Phase 0 Repository & Runtime Audit Findings (Verified)

| Layer / Check | Measured Baseline State |
| :--- | :--- |
| **GPU & System Hardware** | NVIDIA GeForce RTX 4050 Laptop GPU (`driver 610.91`, `6141 MiB` total / `5637 MiB` free VRAM idle), `15.65 GiB` RAM, `C:` `15.29 GB` free, `E:` `21.50 GB` free |
| **SQLite Corpus State** | `storage/database/enterprise_ai.db` — `8` Nexora policy PDFs, `54` active non-stale structure-aware chunks, `54` active MiniLM embeddings (`384`-d float32 BLOB + `.npy`) |
| **ChromaDB Index Integrity** | Collection `nexora_policies_structure__2a66614e5ed1` (`54` vectors, cosine distance space, `input_mode=heading_plus_text`, `model_revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| **Ollama Local Runtime** | `v0.40.22` running on `http://127.0.0.1:11434`, `qwen2.5:3b` (`digest 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, `1.797 GiB` GGUF, `Q4_K_M`, `3.1B`, `32768` max ctx, active `num_ctx=4096`) |
| **Regression Baselines** | `pytest -v -W default`: **`63 passed, 3 warnings in 60.95s`**; `vite build`: **`exit 0` in `3.35s`** (`1,605` modules); `pip check`: `No broken requirements found.` |
| **3 Pytest Warnings Audit** | All 3 warnings originate in third-party dependencies inside `backend/.venv`: (1) `fastapi/telemetry/_api.py:10` deprecated `opentelemetry._logs`, (2) `fastapi/testclient.py:1` Starlette `httpx` deprecation, (3) `starlette/_exception_handler.py:59` deprecated `HTTP_422_UNPROCESSABLE_ENTITY` |
| **Dataset & Label Audit** | `eval_questions.json` (`36` questions: `24` answerable, `6` unanswerable, `6` ambiguous); `retrieval_relevance_labels.json` has `36` annotations explicitly flagged `provisional_human_review_required` |

---

## 2. Architecture & Component Roadmap

### Stage A — `ai/rag/` Modular Package (`18` Core Files + Prompt/Evidence Layer)
- `config.py` & `models.py`: Conservative Phase 7 defaults (`top_k=5`, `model="qwen2.5:3b"`, `temperature=0.1`, `top_p=0.9`, `top_k_sampling=20`, `max_output_tokens=512`, `context_length=4096`), `RAGResponseStatus` (`answered`, `insufficient_evidence`, `clarification_required`, `conflicting_evidence`, `validation_failed`, `runtime_unavailable`, `cancelled`).
- `query_processor.py` & `conversation_context.py`: Unicode NFC + whitespace cleanup, numeric/negation/policy-ID preservation, injection-pattern flagging, and entity-preserving follow-up query reformulation using recent SQLite user/assistant turns without ever treating assistant history as policy authority.
- `retriever.py`: Thin adapter calling Phase 5 `SemanticSearchPipeline` + `AuthoritativeSQLiteStore`, enforcing active/non-stale chunks, `heading_plus_text` consistency, and metadata filters (`policy_id`, `document_id`, `category`, `policy_version`).
- `evidence_selector.py` & `abstention.py`: Multi-signal answerability & conflict inspection (NOT a naive fixed cosine cutoff): lexical/entity coverage against query terms, conflict detection across differing numeric limits/dates/negations, clarification detection for ambiguous queries (`EVAL-031`..`036` style), and explicit abstention when evidence lacks entity/topic support (even if raw cosine similarity is `~0.57` like pet bereavement `EVAL-025`).
- `token_budget.py` & `context_builder.py`: Exact Qwen2.5 BPE tokenizer counting (cached offline in `storage/tokenizer_cache/`) with transparent fallback to `estimated_bpe_pre_flight_heuristic` if offline cache is absent (never MiniLM token counts), greedy rank-ordered deduplicated evidence packing, and explicit dropped-chunk reason logging.
- `prompt_builder.py`: Versioned Nexora system prompt treating `[EVIDENCE E#]...[/EVIDENCE]` as untrusted reference text, banning fabricated rules/dates/IDs, enforcing conflict/clarification/insufficiency rules, and defending against embedded document instructions.
- `citation_manager.py` & `answer_validator.py`: Resolves `[E1]`, `E1`, `(E1)` tags strictly against supplied evidence snapshot; checks numeric values, percentages, currency amounts, policy IDs, and negations against supplied evidence text; allows at most 1 bounded corrective retry before falling back cleanly to `insufficient_evidence` or `validation_failed`.
- `storage.py`: SQLite schema migration + repository for `rag_runs`, `rag_retrieved_evidence`, `rag_citations`, `rag_evaluation_runs`, `rag_evaluation_results`, keeping payload compact (referencing `chunk_id` + snapshots) with retention cleanup support.
- `pipeline.py` & `streaming.py`: End-to-end synchronous (`ask_rag`) and streaming (`stream_rag`) orchestrators emitting `query_processing`, `retrieving`, `selecting_evidence`, `building_context`, `generating`, `validating`, `completed`, `cancelled`, and `error` events—explicitly treating streamed tokens as **provisional** until post-generation citation/claim validation passes.
- `evaluation.py` & `diagnostics.py`: 3-way evaluation runner (`Ungrounded Qwen` vs. `Manual Context` vs. `Automatic RAG`) across `36` policy questions + standalone challenge set (`conflicts`, `negation`, `exceptions`, `multi-doc`, `followups`, `unsupported`, `ambiguous`, `prompt_injection`), plus stage-by-stage GPU latency benchmarking.

### Stage B — Datasets, FastAPI API & Feature Flag
- Create `datasets/evaluation/rag_eval_dataset.json` (auditing the 36 provisional items + adding challenge cases without deriving truth from LLM outputs).
- Implement `/api/rag/*` routes (`status`, `config`, `ask`, `ask/stream`, `preview`, `runs`, `runs/{run_id}`, `runs/{run_id}/cancel`, `evaluation/questions`, `evaluation/run`, `evaluation/results`, `benchmark`), plus RAG metadata support on `/api/conversations/{id}`.
- Preserve `test_api.py` baseline (`63` tests) while exposing verified `"company_policy_assistant_enabled": True` and `"rag_pipeline_enabled": True` after E2E RAG verification.

### Stage C — Frontend Assistant & RAG Studio
- Upgrade `AssistantPage.jsx` with a mode toggle: **Company Policy Assistant (RAG Grounded)** default vs. **Local LLM Chat (Ungrounded Playground)**, plus suggested policy questions, provisional streaming indicator before validation, expandable clickable source citation cards linking directly into `KnowledgeBasePage` inspector, clarification/abstention banners, historical source-change status badges, and fixed mobile `390px` empty-state spacing.
- Add interactive **RAG Studio** workspace inside `RetrievalLabPage.jsx` (or dedicated tab cleanly integrated without bloating bundle) allowing stage-by-stage evidence selection/rejection inspection, grounded prompt preview, and 3-way comparison (`LLM Only` vs `Manual Context` vs `Automatic RAG`), plus Phase 7 tab in `ModelEvaluationPage.jsx`.

### Stage D — Experiments, Benchmarks, Tests & Documentation
- Implement and pass all `23` experiments + `run_all.py` + `README.md` under `ai/experiments/phase_07/`.
- Add comprehensive mocked unit/API tests + live Ollama RAG integration tests (`>= 20` new tests preserving all `63` baseline tests).
- Capture Playwright desktop/mobile screenshots (`docs/phase-07/screenshots/`) and author all `22` required markdown reports under `docs/phase-07/`.

