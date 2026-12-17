# Phase 7 Test & Verification Report

> **Strict Accuracy Guarantee:** Every command count, pass/fail breakdown, warning count, timing, and error reported below reflects actual observed execution after the final code changes.

---

## 1. Execution Summary Matrix

| Suite | Command | Final Outcome | Observed Scope / Timing |
| :--- | :--- | :--- | :--- |
| **Dependency Check** | `.\.venv\Scripts\python.exe -m pip check` | **`exit 0`** | `No broken requirements found.` |
| **Complete Backend Test Suite (Phases 1–7)** | `.\.venv\Scripts\python.exe -m pytest -v` | **`70 passed, 4 warnings`** | `110.38s (0:01:50)`; `0` failed, `0` skipped |
| **Educational Experiments (Phase 7)** | `.\.venv\Scripts\python.exe ..\ai\experiments\phase_07\run_all.py` | **`exit 0`** | **`ALL 23 PHASE 7 EXPERIMENTS PASSED.`** (`4m11s`) |
| **Live Evaluation & Hardware Bench** | `run_phase7_eval_bench.py` | **`exit 0`** | `PHASE7_EVAL_AND_BENCH_COMPLETE` (`2m3s`; `36` primary + `10` challenge + `6` 3-way + cold/warm bench) |
| **Frontend Production Build** | `npm run build` (`vite build`) | **`exit 0`** | `10.24s`; `1,607` modules; `index-uUkO7Y5b.js` `189.78 kB` (`59.58 kB` gzip) |
| **Playwright Chrome Walkthrough** | `verify_phase7_ui.py` (`channel="chrome"`) | **`exit 0`** | `PHASE7_UI_WALKTHROUGH_PASSED_ZERO_ERRORS` (`0` console errors, `0` page errors, `0` HTTP 4xx/5xx, `<= 1px` mobile overflow) |

---

## 2. Backend `pytest -v` Suite Breakdown (`70 passed, 4 warnings`)

- **Phases 1–6 Preserved Baseline (`63 passed`):**
  - `test_api.py` (`7`), `test_chunking_api.py` (`4`), `test_chunking_unit.py` (`4`), `test_dataset_consistency.py` (`3`), `test_embeddings_api.py` (`2`), `test_embeddings_integration.py` (`5`), `test_embeddings_unit.py` (`7`), `test_ingestion_api.py` (`6`), `test_llm_api.py` (`2`), `test_llm_integration.py` (`2`), `test_llm_unit.py` (`5`), `test_nlp_preprocessing.py` (`4`), `test_retrieval_api.py` (`2`), `test_retrieval_integration.py` (`4`), `test_retrieval_unit.py` (`4`), `test_tokenizer_integration.py` (`2`).
- **Phase 7 Automated Tests (`7 passed`):**
  - `tests/test_rag_unit.py` (`5 passed`): query validation/normalization/entity preservation, conversational follow-up rewrite + non-authoritative assistant memory, evidence empty/stale/dedup/ambiguity/conflict logic, 4096-style token budget & `estimated_bpe` fallback + injection isolation, citation snapshot resolution + numeric validation + historical source-change status + cancellation/error semaphore release.
  - `tests/test_rag_api.py` (`1 passed`): `/api/rag/config`, `/api/rag/evaluation/questions`, length bound `422`, mocked `/preview`, `/ask`, `/runs`, `/runs/{id}`, `404` error handling, and `/ask/stream` SSE delivery inside an isolated `tmp_path` storage DB.
  - `tests/test_rag_integration.py` (`1 passed`): live `GET /api/system/info` (`company_policy_assistant_enabled=True`), `GET /api/rag/status` (`54` vectors), real end-to-end PTO question + 13-word follow-up carryover rewrite + SQLite persistence reload check + pet bereavement abstention + clean conversation delete against live `qwen2.5:3b` on RTX 4050.

---

## 3. Warnings Investigation (`4 warnings` — Third-Party Libraries Only)

1. `fastapi/telemetry/_api.py:10`: `DeprecationWarning: The opentelemetry._logs module is deprecated since version 1.46.0...`
2. `fastapi/testclient.py:1`: `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
3. `starlette/_exception_handler.py:59` (triggered `2x`: `test_llm_api.py` & `test_rag_api.py`): `StarletteDeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated. Use 'HTTP_422_UNPROCESSABLE_CONTENT' instead.`

