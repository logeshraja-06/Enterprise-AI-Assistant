# Manual Implementation Guide — How to Build Every Phase 7 RAG Step From Scratch

For engineers learning RAG internals without heavy orchestration frameworks:

1. **Normalize Query Without Destroying Meaning (`ai/rag/query_processor.py`):**
   Use Python `unicodedata.normalize("NFC", q)` and collapse whitespace only. Never strip `"not"`, `"never"`, `"$50"`, `"90-day"`, or `"POL-SEC-001"`.
2. **Retrieve Evidence With Active SQLite Verification (`ai/rag/retriever.py`):**
   Embed the query using `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", normalize_embeddings=True)`, query ChromaDB `collection.query(...)`, and confirm every returned `chunk_id` still matches an active, non-stale row in SQLite `document_chunks`.
3. **Deduplicate & Inspect Answerability (`ai/rag/evidence_selector.py`):**
   Remove duplicate `chunk_content_hash` entries, compute query-keyword overlap, check for conditional qualifiers (domestic vs. international), and flag cross-document contradictions.
4. **Budget Qwen2.5 Tokens Explicitly (`ai/rag/token_budget.py`, `context_builder.py`):**
   Load `Qwen/Qwen2.5-3B-Instruct` tokenizer locally (never MiniLM token counts), subtract system prompt + question + `max_output_tokens=512` + `safety_margin=96` from `4096`, and append `[EVIDENCE E1]...[/EVIDENCE]` blocks greedily until full.
5. **Call Local Ollama `/api/chat` With Delimiters (`ai/rag/prompt_builder.py`, `pipeline.py`):**
   Supply `temperature=0.1, top_p=0.9, top_k=20`, separate instructions in `role="system"` from untrusted `[EVIDENCE E#]` chunks in `role="user"`, and verify cited `E#` tags & numbers against the exact retrieval snapshot before trusting the answer.
6. **Test Independently Using Isolated Fixtures (`backend/tests/test_rag_unit.py`):**
   Mock `provider.chat` and `semantic_pipeline.search` with temporary SQLite DBs before running live Ollama integration tests (`test_rag_integration.py`).

