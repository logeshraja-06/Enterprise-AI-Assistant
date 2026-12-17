# Phase 7 Failure Analysis & Evaluation Methodology Audit

> **Purpose:** Forensic root-cause breakdown of every Phase 7 failure (`16/24` answerable match, `35/36` numeric, `25/26` negation) using the actual preserved `storage/llm_eval/latest_rag_evaluation.json` and SQLite `rag_runs` traces.

---

## 1. Phase 7 Preserved Baseline Verification

- **Retrieval (separated, `N = 24` answerable):** `Hit@1 = 22/24 (91.67%)`, `Hit@3 = 22/24 (91.67%)`, `Hit@5 = 24/24 (100.00%)`, `MRR = 0.9354`.
- **Generation (`primary_36`):** Answerable `16/24 (66.67%)`, Unanswerable `6/6 (100.0%)`, Ambiguous `6/6 (100.0%)`, Citations `44/44 (100.0%)`, Numeric `35/36 (97.22%)`, Negation `25/26 (96.15%)`, Challenge `10/10 (100.0%)`.
- **Challenge Set Leakage Audit:** The 10 challenge cases (`CHAL-001`..`CHAL-010`) were built strictly for Phase 7 validation and evaluated separately from `primary_36`. However, `retrieval_relevance_labels.json` remains labeled `provisional_human_review_required`.

---

## 2. Failure Classification Across All Phase 7 Exceptions

| Case ID | Observed Output / Status | Primary Failure Category | Forensic Root Cause |
| :--- | :--- | :--- | :--- |
| **`EVAL-024`** | `answered` (`missing=['90']`, `[POL-HR-001, POL-HR-003]`) | **Generation & Multi-Policy Context Assembly Failure** | Retrieval succeeded (`hit1=1.0, hit5=1.0`), yet `qwen2.5:3b` conflated `"5 unused PTO carryover days"` with the `"2-day probation PTO limit"` and dropped `"90"` days probation due to un-decomposed 3-policy synthesis across long chunks. |
| **`EVAL-023`** (`rag_02a8f3802fbf` & `rag_b750d5a2deb7`) | `validation_failed` (`missing=['2']`) & earlier `answered` hallucinating *"gift cards under $75 are allowed"* | **Validation Failure & Critical Negation/Exception Generation Failure** | Two distinct failure modes: (a) model referenced section/page `"2"` absent in chunk prose, failing strict numeric check (`35/36`); (b) model inverted `"cash, gift cards... strictly prohibited"` into *"allowed"*, proving regex numeric consistency cannot detect reversed legal exceptions. |
| **`EVAL-013`** (`rag_ddc2abedf005`) | `conflicting_evidence` (false conflict) | **Evidence Selection Failure** | Cross-document overlap check (`len(shared) >= 4`) falsely flagged `POL-FIN-001` (employee travel meals `$75`) vs. `POL-GOV-001` (vendor gifts `$75` / gift cards prohibited) sharing 4 generic tokens (`75`, `business`, `meals`, `usd`). |
| **`EVAL-001`**, **`EVAL-016`**, **`EVAL-019`**, **`EVAL-022`** | `answered` (`20 PTO`, `15 WFA`, `bi-weekly / April 1`, `14 days`) | **Evaluation Annotation Strictness** | All 4 answers gave the exact requested core facts cleanly with citations `[E1]`/`[E4]`, only penalized because strict `required_claims` expected unrequested optional facts (`1.67` accrual, `30` advance notice, `26` pay periods, `5%` equity threshold). |
| **`EVAL-006`** | `answered` (`3 consecutive business days`) | **Evaluation Formatting Strictness** | Model output numeric `"3"` instead of spelled-out `"Three"`, failing strict verbatim substring check. |

---

## 3. Implications for Phase 8 Design

1. **Preserve Phase 7 Scoring & Split Revised Evaluation:** Keep original `rag_eval_dataset.json` scoring intact while introducing a versioned Phase 8 revised dataset (`rag_eval_v8.json`) distinguishing **mandatory requested claims** vs. **optional supporting details**, plus **development / regression / unseen holdout** splits.
2. **Fix False Cross-Doc Conflicts:** Require genuine scope alignment (same section subject or >=6 domain keywords excluding common units like `usd`/`business`) before flagging cross-document conflicts.
3. **Target Multi-Policy & Exception Focus:** Bounded query decomposition (`query_decomposition.py`) + multi-hop retrieval (`multi_hop.py`) + extractive context optimization (`context_compression.py`) directly address `EVAL-024` and `EVAL-023`-style clause inversion.
4. **Upgrade Validation Without Overclaiming:** Detect exception inversions (`gift cards` vs `prohibited`/`never`) explicitly while still labeling deterministic validation limits honestly.

