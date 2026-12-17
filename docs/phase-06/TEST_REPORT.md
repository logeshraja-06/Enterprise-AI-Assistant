# Phase 6 Test & Verification Report

> **Strict Reporting Standard:** Every command result, timing, pass count, warning, and failure mode recorded below is verbatim from executed Phase 6 runs on the local workstation (`backend/.venv`, Vite 5, Ollama `v0.40.22`, RTX 4050 6GB GPU).

---

## 1. Automated Verification Summary

| Verification Suite | Command | Outcome | Notes |
| :--- | :--- | :--- | :--- |
| **Dependency Integrity** | `.\.venv\Scripts\python.exe -m pip check` | `exit 0` | `No broken requirements found.` |
| **Complete Backend Test Suite (Phases 1–6)** | `.\.venv\Scripts\python.exe -m pytest -v` | **`63 passed, 3 warnings in 130.83s`** | 54 Phase 1–5 tests preserved + 9 Phase 6 LLM unit/API/integration tests passing against live Ollama & RTX 4050 GPU |
| **Frontend Production Build** | `npm run build` (`vite build`) | **`exit 0` in `41.81s`** | `1,605` modules transformed; re-run cleanly after the `step={16}` fix on `LLMStudioPage.jsx` |
| **21 Educational Experiments** | `.\.venv\Scripts\python.exe ..\ai\experiments\phase_06\run_all.py` | **`exit 0`** | `ALL 21 PHASE 6 EXPERIMENTS PASSED.` |
| **Live Evaluation & Hardware Bench** | `run_phase6_eval_bench.py` | **`exit 0`** | `PHASE6_LIVE_EVAL_AND_BENCH_OK` (30 prompts, 6 strategies, 4 hallucination cases, RTX 4050 + MiniLM coexistence) |
| **Playwright Chrome Walkthrough** | `verify_phase6_ui.py` | **`exit 0`** | `PHASE6_UI_WALKTHROUGH_PASSED_ZERO_ERRORS` (`0` console errors, `0` page errors, `0` HTTP 4xx/5xx, 6 screenshots) |

---

## 2. Full Backend Pytest Breakdown (`63 passed, 3 warnings in 130.83s`)

- `tests/test_api.py`: `7 passed` (including `feature_flags["ai_assistant_enabled"] is False` Phase 1/7 RAG contract)
- `tests/test_chunking_api.py` & `test_chunking_unit.py`: `8 passed`
- `tests/test_dataset_consistency.py`: `3 passed`
- `tests/test_embeddings_api.py`, `test_embeddings_integration.py`, `test_embeddings_unit.py`: `14 passed`
- `tests/test_ingestion_api.py`: `6 passed`
- `tests/test_nlp_preprocessing.py`: `4 passed`
- `tests/test_retrieval_api.py`, `test_retrieval_integration.py`, `test_retrieval_unit.py`: `10 passed`
- `tests/test_tokenizer_integration.py`: `2 passed`
- **Phase 6 LLM Tests (`9 passed`):**
  - `tests/test_llm_unit.py` (`5 passed`): localhost SSRF guardrails, generation parameter bounds, prompt templates & context-window turn truncation, quantization VRAM calculator & token metrics math, SQLite conversation persistence/regeneration/delete, UTF-8 multi-byte streaming chunk assembly & lock release.
  - `tests/test_llm_api.py` (`2 passed`): REST CRUD, validation (`422`), streaming SSE lifecycle, `429 LLM_BUSY` concurrency semaphore guard, explicit cancellation.
  - `tests/test_llm_integration.py` (`2 passed`): Live Ollama `v0.40.22` & `qwen2.5:3b` GPU residency (`CUDA`), non-streaming + SSE streaming + TTFT + reload persistence, and live MiniLM CUDA + Qwen2.5 VRAM coexistence.
- **3 Warnings Recorded (Non-blocking Starlette/FastAPI upstream notices):**
  1. `fastapi/telemetry/_api.py:10`: `DeprecationWarning: opentelemetry._logs module is deprecated`
  2. `fastapi/testclient.py:1`: `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`
  3. `starlette/_exception_handler.py:59`: `StarletteDeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated`

---

## 3. Observed Limitations & Behavioral Test Findings

- **`LLM-012` (Zero-Shot Caregiver Leave Classification):** Classified `"Caregiver leave applications require 14 days notice"` as `Security` rather than `HR` under unguided zero-shot phrasing.
- **`LLM-028` (Exact Substring Paraphrase):** Rewrote literal `"prohibited"` as `"not allowed"` despite explicit keyword preservation prompt constraint.
- **`HALLUC-001` (Ungrounded PTO Fabrication):** Without Phase 7 policy retrieval, `qwen2.5:3b` hallucinated fictional Nexora leave quotas (`"12 paid time off (PTO) days... maximum of 4"` in the eval suite and `"14 / 8"` in Experiment 20), whereas supplying the manual `POL-HR-001` excerpt (`HALLUC-002`) yielded exact `"20 business days... up to 5 days"` fidelity.
- **Mobile `390x844` Hero Spacing:** All Playwright layout/overflow assertions passed (`<= 1px` horizontal overflow); visual inspection of `06_ai_assistant_mobile_390px.png` shows the empty-state heading sits tightly against the top mobile bar until conversation messages appear.

