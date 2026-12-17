# Security, Guardrails & Phase 9 Scope Boundaries

1. **Local Development Only (No Auth / RBAC)**: All `/api/*` endpoints, including document uploads, cache clears, and retrieval queries, bind strictly to `127.0.0.1` without user authentication or tenant access control. Role-based access control and authentication belong to Phase 9.
2. **Retrieval Cache Scope**: `RetrievalCacheManager` explicitly avoids caching final generated LLM answers and tags retrieval entries by corpus fingerprint only. In a future Phase 9 multi-tenant deployment, user/role permissions must participate in every cache key and vector metadata filter.
3. **Polarity & Exception Validation**: `ai/rag/answer_validator.py` deterministically blocks gift-card / cash-equivalent and mandatory-90-day-rotation polarity flips via `_detect_exception_inversion`, preventing unsafe model hallucinations (`EVAL-023`) from passing silently (`status = validation_failed`).
4. **Prompt Injection Defense Preserved**: Untrusted document framing and `INJECTION_LEAK_INDICATORS` remain active across both Phase 7 and Phase 8 pipelines.
5. **Deterministic Bounds (Zero Unconstrained Loops)**: Query decomposition is capped at `<= 3` subqueries and multi-hop at `<= 2` rounds with explicit `15s` wall-clock cap.

