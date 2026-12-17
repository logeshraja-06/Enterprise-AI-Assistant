# Phase 8 Evaluation Methodology & Datasets (`rag_eval_v8.json`)

## Revising Phase 7 Evaluation Fairly

Phase 7 (`PHASE7_FAILURE_ANALYSIS.md`) revealed that strict substring checking unfairly penalized accurate grounded answers on `EVAL-001`, `EVAL-016`, `EVAL-019`, and `EVAL-022` when optional bonus trivia (e.g., 3:00 PM calendar invites) wasn't echoed verbatim, while still letting real errors (`EVAL-024`, `EVAL-023` exception polarity inversion, `EVAL-013` false cross-policy conflict) slip or skew metrics.

## `datasets/evaluation/rag_eval_v8.json` Structure

1. **Preserves Phase 7 Primary Set (`36` questions)** deterministically split before tuning into:
   - **`development` (`10` items)**: Used to benchmark configurations A–G, tune selective decomposition/multi-hop, verify exception polarity validation, and freeze our chosen default configuration.
   - **`regression` (`26` items)**: Evaluated as part of the full 36-question primary comparison.
2. **Dual Claim Schema**:
   - `legacy_required_claims` (verbatim Phase 7 benchmark preservation)
   - `mandatory_claims` (core requested policy facts) + `optional_details` (secondary context scored separately without inflating failure counts)
   - `equivalent_negations` (explicit valid polarity paraphrases preserving negative constraint)
3. **Unseen Holdout Set (`12` questions: `HOLD-001`..`HOLD-012`)**:
   - Includes `9` paraphrased answerables across Nexora's 8 policies (plus multi-policy combinations), `1` unanswerable, `1` ambiguous clarification query, and `1` indirect prompt-injection defense check.
   - Evaluated **only once strictly after freezing** our configuration on `development`.
4. **Human-Review Notice**: Provisional chunk relevance mappings and revised claim labels remain explicitly flagged for independent human SME audit.

