# Answer Validation & Bounded Retry Guide (`ai/rag/answer_validator.py`)

## 1. Post-Generation Deterministic Audit

After `qwen2.5:3b` generates a response, `validate_generated_answer` executes four deterministic checks against supplied `[E#]` evidence + user query text:

1. **Citation Snapshot Audit:** Every referenced `E#` must exist inside the retrieval snapshot, and non-abstaining grounded responses must emit at least one citation.
2. **Numeric Consistency Audit:** Strips `[E#]`, list indices (`1.`), and `POL-XXX-NNN` codes, then checks that every currency value, percentage, date number, and quota appears verbatim in the supplied evidence or question.
3. **Policy ID Audit:** Rejects any `POL-XXX-NNN` string not present in supplied evidence.
4. **Prompt-Injection Leak Audit:** Checks output against leaked prompt markers (`validation correction directive`, `pwned`, etc.).

---

## 2. Single Bounded Corrective Retry (`ai/rag/pipeline.py`)

If non-streaming validation fails and `enable_corrective_retry=True`, the pipeline performs **at most one** corrective retry appending exact validation failure notes (e.g., instructing explicit `[E1]` markers). If revalidation still fails, it returns `RAGResponseStatus.VALIDATION_FAILED` alongside the safe fallback message rather than entering an unbounded retry loop.

---

## 3. Honest Validation Limitation

Deterministic regex checks verify **citation presence and numeric/identifier grounding** — they do *not* prove complete semantic entailment if a model paraphrases relationships between two valid numbers inside the same chunk.

