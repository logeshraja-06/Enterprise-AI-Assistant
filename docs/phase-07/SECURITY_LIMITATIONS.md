# Phase 7 Security Posture & Honest Limitations

## 1. Local-Development Security Boundaries

- **Unauthenticated Localhost APIs:** FastAPI (`127.0.0.1:8000`) and Ollama (`127.0.0.1:11434`) remain single-user localhost services with **no user authentication, session cookies, or Role-Based Access Control (RBAC)**. Metadata filters (`policy_id`) are retrieval convenience helpers, not access enforcement. Full RBAC and enterprise guardrails belong to **Phase 8–9**.
- **Prompt Injection Defense (Basic Precautions Implemented):**
  - Retrieved evidence sits strictly inside `[EVIDENCE E#]...[/EVIDENCE]` blocks labeled as untrusted data (`prompt_builder.py`).
  - `query_processor.py` detects override phrases (`ignore previous instructions`, `override company policies`, etc.), triggering `SECURITY NOTICE`, and `answer_validator.py` rejects leaked instruction markers.
  - Verified cleanly in `19_document_prompt_injection.py` and `CHAL-010`.
- **XSS / HTML Safety:** `MarkdownMessage.jsx` renders sanitized pure React JSX without `dangerouslySetInnerHTML` or arbitrary HTML execution.

---

## 2. Known Model, Retrieval & Heuristic Limitations

1. **RAG Does Not Eliminate Hallucinations Completely:** Small `3B` quantized models (`Q4_K_M`) can miss secondary figures across multi-document queries (`EVAL-024`) or paraphrase restricted terms (`EVAL-023`).
2. **Deterministic Validation Is Necessary But Insufficient:** Regex numeric and `[E#]` checks confirm grounded numbers exist in the text; they cannot verify logical relationships inside complex prose.
3. **Provisional Chunk Labels:** Chunk IDs in `retrieval_relevance_labels.json` remain marked `provisional_human_review_required` (resolved dynamically against live SQLite spans during evaluation).
4. **HNSW Scaling Deferred:** Synthetic `1k / 10k` HNSW recall optimization remains a planned Phase 8 task.

