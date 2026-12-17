# Conversational RAG Guide

## 1. Multi-Turn Flow Without Assistant Contamination

Consider:
- **Turn 1:** *"What is Nexora's Paid Time Off policy in POL-HR-001?"* -> Retrieves Leave Policy `[E1]` -> Persists user + assistant turns and `rag_runs` provenance.
- **Turn 2:** *"How many of those unused days can I carry forward to next year?"*

In Phase 7 (`ai/rag/conversation_context.py`), Turn 2 triggers conservative topic expansion (`13 <= 18` words with anaphoric cue `those` and `carry forward`), appending `POL-HR-001` and prior user topic nouns cleanly (`retrieval_query` stored separately from `original_query`), **never treating Turn 1 assistant wording as authoritative evidence**. MiniLM + ChromaDB retrieve fresh SQLite evidence (`5 unused PTO days ... March 31`).

---

## 2. Conversation & Historical Integrity (`llm_service.get_conversation` + `rag_runs`)

When reloading any saved conversation across browser refreshes (`GET /api/conversations/{id}`), assistant messages include their persisted `rag` object (`rag_status`, `rag_verified`, `retrieval_query`, `citations`). Each citation dynamically compares its captured `chunk_content_hash` against active `document_chunks` so renamed/modified/deleted sources are flagged explicitly (`source_modified` / `source_deleted`).

