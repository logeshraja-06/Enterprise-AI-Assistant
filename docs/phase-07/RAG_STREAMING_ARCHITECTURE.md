# RAG Streaming Architecture (`ai/rag/streaming.py` & `frontend/src/api/client.js`)

## 1. Stage-by-Stage SSE Event Contract (`POST /api/rag/ask/stream`)

| Event | Timing | Purpose |
| :--- | :--- | :--- |
| `stage` | Throughout execution | Exposes operational stages: `query_processing`, `retrieving`, `selecting_evidence`, `building_context`, `generating`, `validating` |
| `evidence` | Prior to LLM stream | Delivers `query_analysis`, `selection_report`, and `context_budget` |
| `delta` | Live token generation | Delivers incremental UTF-8 tokens marked **`provisional: true`** |
| `completed` | Post-validation EOF | Delivers validated `RAGResult` (`status`, `verified`, `citations`, `validation`) |
| `cancelled` | Upon abort signal | Persists partial response with explicit `cancelled` status & releases GPU lock |
| `error` | On runtime failure | Structured error notice + releases `ActiveGenerationRegistry` lock |

---

## 2. Provisional Streaming Safety Rule

The frontend (`AssistantPage.jsx`) renders streaming tokens immediately for crisp latency, displaying an amber **`Streaming provisional response (verifying upon completion)`** label. The **`Verified Grounded`** badge and clickable citation cards appear *only* after `event: completed` confirms `validation.passed`; if post-stream validation fails, the provisional text is replaced immediately with `STANDARD_VALIDATION_FAILED_MESSAGE`. Canceling via **Stop** invokes `AbortController.abort()` + `POST /api/rag/runs/{run_id}/cancel` cleanly, releasing `BoundedSemaphore(1)`.

