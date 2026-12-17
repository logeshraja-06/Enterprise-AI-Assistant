# Phase 7 Chronological Implementation Log

1. **Phase 0 Audit (`task-1890`, `audit_env.py`):** Confirmed RTX 4050 (`5,637 MiB` free VRAM), `15.65 GiB` RAM, SQLite (`8` docs, `54` active chunks, `54` embeddings), ChromaDB `nexora_policies_structure__2a66614e5ed1` (`54` vectors), Ollama `v0.40.22` (`qwen2.5:3b` `Q4_K_M`), baseline `63 passed, 3 warnings in 60.95s`, and root-caused all 3 upstream Starlette/OpenTelemetry deprecation warnings.
2. **Offline Qwen Tokenizer (`task-1915`):** Downloaded tokenizer-only JSON (`Qwen/Qwen2.5-3B-Instruct`, `151,643` vocab, zero model weights) into `storage/tokenizer_cache/`.
3. **Modular `ai/rag/` Package (`18` modules):** Implemented query processing, conversational rewrite, retriever adapter, evidence selection, Qwen BPE token budget, context builder, prompt builder, citation manager, answer validator, abstention resolver, SQLite storage (`rag_runs` + 4 tables), sync/SSE streaming pipelines, evaluation suite, and latency diagnostics.
4. **Dataset (`datasets/evaluation/rag_eval_dataset.json`):** Built versioned 36-question primary benchmark + 10-case standalone challenge set from authoritative `eval_questions.json` expected answers.
5. **FastAPI & Smoke Fixes (`task-1994` -> `task-2017`):** Added `/api/rag/*` routes and enriched `/api/conversations/{id}`. Resolved `DocumentStorageRepository` unused arg, `RetrievalCandidate` attribute access, and `provider.chat` dict signature. Enabled `"company_policy_assistant_enabled": True` after verified E2E smoke test.
6. **Live Eval Debugging (`task-2076` -> `task-2106` -> `task-2169`):**
   - Fixed stale `retrieval_relevance_labels.json` chunk IDs via `map_chunks_by_authoritative_spans` -> raised `Hit@5` from `0%` to real **`100.0% (24/24)`**, `Hit@1` **`91.7% (22/24)`**.
   - Removed aggressive `MISSING CONCEPT CHECK` prompt scarecrow & added interrogative words to `BROAD_QUESTION_WORDS` -> raised answerable coverage cleanly while retaining `6/6` abstention.
   - Restricted `_detect_conflicts` to cross-document divergence with negated-permission regex masking -> fixed intra-policy `$75` exception false-conflicts & passing Exp 17.
   - Prioritized `clarification_required` over generic abstention phrasing when pre-selection detects conditional ambiguity -> raised ambiguous clarification to **`6/6 (100%)`**.
   - Increased conversational follow-up length cap from `11` to `18` words so `13`-word follow-ups like `"How many of those unused days can I carry forward to next year?"` rewrite properly.
7. **Frontend Upgrades & UI Fixes (`task-2226`, `task-2233`):** Added RAG mode + citations to `AssistantPage.jsx`, **RAG Studio Inspector** to `RetrievalLabPage.jsx`, **Phase 7 Eval** tab to `ModelEvaluationPage.jsx`, fixed `OverviewPage.jsx` roadmap header, and fixed mobile `390x844` mode-banner stacking & empty-state alignment.
8. **Experiments & Full Suite (`task-2164`, `task-2187`):** Passed all `23/23` educational experiments and all `70/70` backend automated tests cleanly.

