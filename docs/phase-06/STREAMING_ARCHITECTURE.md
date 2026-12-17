# Token Streaming Architecture & Cancellation Lifecycle

## 1. End-to-End Streaming Protocol (Ollama NDJSON → FastAPI SSE → React ReadableStream)

```text
Ollama POST /api/chat (stream: true)
   │  Raw byte chunks (TCP frames; multi-byte UTF-8 or JSON lines may split)
   ▼  [ollama_provider.py: codecs.getincrementaldecoder("utf-8") + "\n" buffer]
Complete NDJSON Objects (`{"message":{"content":"..."}, "done":false}`)
   │
   ▼  [streaming.py: stream_chat_events() wrapped by Starlette StreamingResponse]
POST /api/llm/chat/stream (`text/event-stream`)
   ├── event: started   (run_id, model_id, conversation_id, context_report)
   ├── event: delta     (run_id, text token delta — emitted immediately upon receipt)
   ├── event: metrics   (TTFT ms, tok/s, prompt_eval_count, eval_count)
   ├── event: done      (run_id, conversation_id, message_id, finish_status)
   ├── event: cancelled (if Stop clicked or AbortController disconnects client)
   └── event: error     (structured error code & message)
   │
   ▼  [client.js: fetch() + response.body.getReader() + TextDecoder({ stream: true })]
React AssistantPage / LLMStudioPage Live Token Rendering
```

## 2. Cancellation, Lock Release & Persistence Guarantees
- **Frontend Stop (`AbortController` + `/cancel`):** Clicking **Stop** aborts the `fetch` stream (`abortCtrl.abort()`) AND posts `POST /api/llm/generation/{run_id}/cancel` to set the backend `threading.Event` (`ActiveGenerationRegistry.cancel_run`).
- **Mid-Stream Disconnect (`GeneratorExit`):** If a user closes the browser tab mid-generation, Python raises `GeneratorExit`, flipping `cancel_event`, persisting any partially generated assistant text with `completion_status = "cancelled"`, and releasing the `BoundedSemaphore(1)` lock in `finally:` so subsequent requests never hang with `429 LLM_BUSY`.
- **No Auto-Retry on Partial Streams:** Interrupted responses remain visibly badged `Stopped` so text is never duplicated.

