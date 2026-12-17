# Hallucination & Groundedness Comparison Report (3-Way Ablation)

Comparing identical benchmark queries across **Mode 1: Ungrounded Qwen2.5**, **Mode 2: Manual Authoritative Context**, and **Mode 3: Automatic Phase 7 RAG** (`N = 6` representative comparison questions persisted in `rag_evaluation_runs`):

| Question ID & Topic | Ungrounded Qwen2.5 | Manual Context | Automatic Phase 7 RAG |
| :--- | :--- | :--- | :--- |
| **`EVAL-001` (Annual PTO Days)** | Cannot answer company policy (*"don't have specific information... check HR"*) (`0%` claims) | States exact `20 business days` accurately | **`answered` `[E1]`**: *"Full-time employees at Nexora Technologies receive 20 business days of Paid Time Off (PTO) per calendar year."* |
| **`EVAL-002` (PTO Carryover & March 31)** | Gives generic industry guess (no `5` day Nexora limit) | States `5 unused PTO days` + `March 31` (`100%` claims) | **`answered` `[E1]`**: *"According to [E1], up to 5 unused PTO days may be carried over... used by March 31 or they expire."* (`100%` claims) |
| **`EVAL-017` (Onboarding 7 & 14 Days)** | Generic guess without `7` or `14` day SLAs (`0%` claims) | Exact `7 calendar days` Code of Conduct & `14 calendar days` Sec Awareness (`100%` claims) | **`answered` `[E1]`**: Cites exact `7 calendar days` and `14 calendar days` (`100%` claims) |
| **`EVAL-025` (Unanswerable Pet Bereavement)** | Admits lacking internal company policy | Properly states policies do not provide enough information | **`insufficient_evidence`**: Explicitly declines without hallucinating |
| **`EVAL-026` (Unanswerable ESOP)** | Admits 2021 knowledge cutoff / no Nexora data | States ESOP schedule not in context | **`insufficient_evidence`**: Explicitly declines |
| **`EVAL-032` (Ambiguous Travel Meal Cap)** | Generic non-answer without company amounts | Generic insufficiency without clarifying branches | **`clarification_required` `[E1]`**: States domestic vs. international dependency and asks employee to clarify |

---

## Key Takeaway on Hallucination Resistance

Automatic RAG eliminates generic guesswork on private company numbers and provides auditable PDF page citations. However, **RAG does not eliminate hallucinations completely**: 3B models can still mis-focus across 3 documents (`EVAL-024`), paraphrase legal terms (`EVAL-023`), or echo fabricated claims if validation guardrails are removed. Post-generation validation (`citation_manager.py` + `answer_validator.py`) + abstention routing remain essential safety layers.

