# Phase 8 Test & Verification Report

## Automated Test Suite (`backend/tests/`)

- **Command**: `backend\.venv\Scripts\python.exe -m pytest backend\tests -v`
- **Result**: **`84 passed, 5 warnings in 150.20s`** (exit code `0`)
  - **70** existing regression tests from Phases 1–7: `70 passed` (zero regressions; Phase 5 `/api/retrieval/compare` and Phase 7 `/api/rag/*` preserved).
  - **14** new Phase 8 tests:
    - `test_phase8_sparse_hybrid_unit.py` (`9 passed`): Policy-aware lexical tokenization, manual Okapi BM25 mathematical parity (`<1e-5`), RRF fusion & edge cases, MMR diversity & multi-doc coverage, conservative entity-preserving decomposition, bounded `<=2`-round multi-hop, extractive compression preserving prohibition/numeric lines, exception polarity inversion detector (`EVAL-023`), and LRU/TTL corpus-fingerprint cache invalidation.
    - `test_phase8_advanced_rag_api.py` (`2 passed`): `/api/retrieval/advanced/status`, `/advanced/config`, `/sparse/search`, `/hybrid/search`, `/rerank`, `/advanced/compare`, preserved Phase 5 `/compare`, `/cache/stats`, `/cache/clear`, `/rag/query/decompose`, `/rag/advanced/preview`, and `/rag/advanced/evaluation/results`.
    - `test_phase8_integration.py` (`3 passed`): Isolated SQLite/Sparse lifecycle ensuring deleted/deactivated chunks invalidate cache and never return, isolated temp ChromaDB HNSW scaling sanity, and mocked E2E `execute_advanced_rag_query`.

## Dependency Compatibility & Environment Checks

- **`pip check`**: `No broken requirements found.` (exit code `0`).
- **27 Educational Experiments (`ai/experiments/phase_08/run_all.py`)**: All `27/27` scripts passed (`exit 0` in `377.1s`, plus re-verification of `16_evidence_redundancy_mmr.py` exit `0`).
- **Frontend Production Build (`npm run build`)**: `✓ built in 3.46s` (exit code `0`).
- **Playwright Live Chrome Walkthrough**: Passed cleanly (`0` console errors, `0` page errors, `0` bad HTTP responses, desktop `1440x900` + dark mode + mobile `390x844` zero horizontal overflow).

