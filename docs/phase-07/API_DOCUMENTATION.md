# Phase 7 FastAPI Endpoint Reference (`/api/rag/*`)

All Phase 1–6 endpoints remain preserved. Phase 7 mounts `backend/app/api/routes/rag.py` under `/api/rag`:

| Method & Path | Purpose | Key Status / Notes |
| :--- | :--- | :--- |
| `GET /api/rag/status` | Combined readiness across ChromaDB (`54` vectors, in-sync) & Ollama (`qwen2.5:3b`) | `rag_ready: true`, `prompt_version: nexora-rag-v1.0.0` |
| `GET /api/rag/config` | Active Phase 7 defaults and parameter bounds | `top_k=5`, `temperature=0.1`, `context_length=4096` |
| `POST /api/rag/preview` | Runs Stages 1–4 (query processing, retrieval, selection, prompt/token budget) without LLM inference | Used by RAG Studio Inspect mode |
| `POST /api/rag/ask` | Synchronous end-to-end RAG execution + SQLite persistence | `200`, `400` validation, `422` length bound, `429 LLM_BUSY`, `503` offline |
| `POST /api/rag/ask/stream` | `text/event-stream` SSE pipeline emitting `stage`, `evidence`, `delta` (`provisional`), `completed`, `cancelled`, `error` | Supports client `AbortController` cancellation |
| `GET /api/rag/runs` | Paginated history of persisted `rag_runs` | `page`, `page_size` |
| `GET /api/rag/runs/{run_id}` | Complete trace + retrieved/rejected evidence + live historical citation hash audit | Returns `404` if unknown |
| `POST /api/rag/runs/{run_id}/cancel` | Signals immediate cancellation for active RAG run & releases semaphore | Proxies `ActiveGenerationRegistry` |
| `GET /api/rag/evaluation/questions` | Returns `36` policy benchmark questions + `10` standalone challenge items | Preserves authoritative references |
| `POST /api/rag/evaluation/run` | Executes live RAG evaluation + 3-way groundedness ablation | Persists to SQLite + `latest_rag_evaluation.json` |
| `GET /api/rag/evaluation/results` | Fetches latest persisted Phase 7 evaluation metrics | Avoids fabricated placeholders |
| `POST /api/rag/benchmark` | Measures cold/warm stage latencies, VRAM & context-window impact | Uses RTX 4050 + `nvidia-smi` |

Additionally:
- `GET /api/conversations/{conversation_id}` enriches assistant messages with `msg["rag"]` metadata (`rag_status`, `rag_verified`, `retrieval_query`, `citations` with live `source_status`).
- `GET /api/system/info` exposes `"company_policy_assistant_enabled": true`, `"rag_pipeline_enabled": true`, and `"rag_streaming_enabled": true` alongside preserved Phase 1 baseline schema keys.

