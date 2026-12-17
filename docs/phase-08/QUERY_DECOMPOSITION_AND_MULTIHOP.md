# Conservative Query Decomposition & Bounded Multi-Hop Retrieval

## Why Conservative Decomposition?

Aggressive query splitting hurts simple single-hop accuracy (`Hit@1` dropped from `1.0` to `0.7143` when single-hop dev questions entered multi-hop unnecessarily). `ai/rag/query_decomposition.py` therefore enforces:

1. **Simple Queries Stay Untouched**: Short standalone questions (`was_decomposed=False`), ambiguous questions, and injection-risk inputs bypass splitting.
2. **Compound / Multi-Policy Detection**: Splits ONLY on explicit multi-clause structural cues (`SCENARIO_PREMISE_RE`, `BOTH_PATTERN_RE`, `;`, `and ... work from home`) up to **`max_subqueries = 3`**.
3. **Scenario Context Preservation**: Attaches temporal/eligibility context (`"A new hire starts on March 10 probation eligibility: ..."`) to each sub-clause rather than emitting an empty premise query.
4. **Entity Integrity Guard**: Rejects any split that drops numbers, dates, Policy IDs, or negations present in the original question.

## Deterministic Bounded Multi-Hop (`ai/rag/multi_hop.py`)

- Activates **ONLY** when `enable_multi_hop=True` **AND** `len(subqueries) > 1` (`ai/rag/advanced_pipeline.py`).
- **Round 1**: Executes up to `3` subqueries sequentially (avoiding Hugging Face Rust `PreTrainedTokenizerFast` `RuntimeError: Already borrowed` thread contention).
- **Round 2 (`max_rounds = 2`)**: Scans Round-1 excerpts for explicit cross-references such as `(see POL-HR-004)` and executes up to `2` filtered lookups for missing referenced policies.
- **Balanced Coverage Merge**: Guarantees `1` top candidate per subquery before filling remaining slots up to `final_top_k` by best reranker/RRF/cosine rank.
- **Verified Outcome on `EVAL-024`**: Solved both `POL-HR-001` (PTO) and `POL-HR-003`/`POL-HR-004` (WFH 90-day probation) end-to-end (`Verified: True`).

