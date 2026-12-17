# Query Processing & Entity Preservation Guide

## 1. Normalization Rules (`ai/rag/query_processor.py`)

Employee queries undergo **lossless conservative preprocessing**:

1. **Unicode NFC Normalization** and removal of unsafe ASCII control characters (`\x00-\x08`, `\x0b`, `\x0c`, `\x0e-\x1f`, `\x7f`).
2. **Whitespace Collapsing** without modifying capitalization, negation words (`not`, `never`, `cannot`, `prohibited`), numbers, currency amounts (`$50`, `$2,500`), percentages (`4%`, `90%`), dates (`March 31`, `April 1`), or policy identifiers (`POL-HR-001`).
3. **Length Guardrail:** Rejects empty queries (`400 EMPTY_QUERY`) and inputs above `1,500` characters (`400 QUERY_TOO_LONG` / FastAPI `422`), never silently truncating employee rules.
4. **Prompt Injection Flagging:** Detects override/jailbreak patterns (`ignore previous instructions`, `override company policies`, `reveal system prompt`, `developer mode`) and surfaces `SECURITY NOTICE` to `prompt_builder.py`.

---

## 2. Conversational Follow-Up Query Rewriting (`ai/rag/conversation_context.py`)

- **Standalone Queries Untouched:** Questions naming an explicit `POL-XXX-NNN` ID or exceeding the short conversational window remain completely unmodified (`was_rewritten = False`).
- **Follow-Up Expansion:** Short follow-up questions containing anaphoric cues (`those`, `it`, `they`, `carry forward`, `what about`) up to `18` words append up to `6` salient topic keywords from the latest prior user question + recent `POL-XXX-NNN` markers.
- **Non-Authoritative Assistant Memory:** Prior assistant prose answers are **never** treated as policy facts during query expansion—every follow-up retrieves fresh active SQLite/Chroma chunks.
- **Auditability:** Both `original_query` and rewritten `retrieval_query` are stored separately in SQLite `rag_runs` and shown cleanly in the UI.

