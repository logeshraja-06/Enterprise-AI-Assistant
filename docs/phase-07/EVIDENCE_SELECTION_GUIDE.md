# Evidence Selection & Answerability Guide

## 1. Beyond Fixed Cosine Similarity Thresholds

Cosine similarity ranks vector closeness in MiniLM space, **not** logical entailment or company authorization:
- An unanswerable question (*"Does Nexora Technologies offer paid pet bereavement leave?"*) closely matches POL-HR-001's human bereavement section in embedding space (`cosine ~ 0.58`).
- Conversely, valid multi-document synthesis questions can have secondary chunks with `0.28–0.40` similarity.

---

## 2. Filtering, Deduplication & Assessment Pipeline (`ai/rag/evidence_selector.py`)

Every candidate returned by ChromaDB passes four checks:

1. **Authoritative SQLite Check:** Any hit lacking `validated_against_sqlite=True` is rejected with `stale_or_unverified_sqlite`.
2. **Minimum Floor:** Hits below `0.20` cosine AND `< 0.25` lexical overlap are filtered as `weak_match_below_floor`.
3. **Content Deduplication:** Exact `chunk_content_hash` duplicates and intra-document `SequenceMatcher > 0.88` near-duplicates are rejected with `exact_duplicate_content` / `near_duplicate_chunk`.
4. **Multi-Signal Classification:**
   - **Clarification Needed (`ambiguous`):** Detects underspecified conditional employee queries (e.g., travel meals without specifying domestic vs. international, expense approvals without dollar tier, `"What about it?"` without history).
   - **Cross-Document Conflicts (`conflicting`):** Flags *cross-document* (`document_id != document_id`) opposing permission vs. negation polarity on shared topics (`>= 4` shared keywords), after masking negated permission strings like `"never reimbursed"`, so intra-policy exceptions (e.g., `"$75 nominal gifts allowed; gift cards prohibited"`) are not mislabeled as conflicts.
   - **Insufficient Coverage (`insufficient`):** Zero specific domain terms found or weak similarity + overlap.

