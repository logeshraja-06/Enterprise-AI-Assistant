# Phase 6 Backend API Documentation

All routes are served on `http://127.0.0.1:8000` (local development only until authentication & RBAC are added). Phase 1–5 APIs remain intact.

## 1. Model Management Routes (`/api/llm/models*`)
- `GET /api/llm/status` — Ollama reachability, installed IDs, `/api/ps` running VRAM/RAM placement, concurrency lock state.
- `GET /api/llm/models` — Installed local GGUF models + RTX 4050 candidate catalog.
- `GET /api/llm/models/{model_id}` — Detailed model inspection (digest, layers, GQA heads, license, effective ctx, theoretical quantization table).
- `POST /api/llm/models/load` — Explicitly warms model weights into VRAM/RAM (`keep_alive`, `context_length`).
- `POST /api/llm/models/unload` — Unloads model weights (`keep_alive=0`) to reclaim GPU VRAM.

## 2. Generation, Streaming & Educational Routes
- `GET /api/llm/templates` — Built-in prompt engineering templates & ChatML preview.
- `POST /api/llm/quantization/calculate` — Theoretical weight + KV-cache calculator across FP32/FP16/Q8_0/Q4_K_M/Q4_0.
- `POST /api/llm/generate` — Non-streaming single-prompt completion returning content + runtime usage metrics.
- `POST /api/llm/chat` — Non-streaming multi-turn completion (supports `conversation_id`, `regenerate_message_id`, `manual_context`).
- `POST /api/llm/chat/stream` — Real token-by-token Server-Sent Events (`started`, `delta`, `metrics`, `done`, `cancelled`, `error`).
- `POST /api/llm/generation/{run_id}/cancel` — Signals active `threading.Event` to cancel generation immediately.

## 3. Conversations, Diagnostics & Evaluation Routes
- `GET /api/conversations`, `POST /api/conversations`, `DELETE /api/conversations`
- `GET /api/conversations/{conversation_id}`, `PATCH /api/conversations/{conversation_id}`, `DELETE /api/conversations/{conversation_id}`
- `GET /api/llm/diagnostics`, `POST /api/llm/benchmark`
- `POST /api/llm/evaluation/run`, `GET /api/llm/evaluation/results`

