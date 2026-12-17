# Phase 8 Failure Attribution Report

Every failure across Primary 36 and Unseen Holdout 12 is categorized explicitly by root cause rather than lumped into aggregate accuracy:

| Case & Config | Category | Observed Outcome | Root Cause |
| --- | --- | --- | --- |
| `EVAL-024` (`A_dense_baseline`) | Missing required evidence (`POL-HR-003/004` probation) | Answered missing `90`-day probation detail | Single-shot dense Top-5 didn't balance PTO + WFH probation clauses (`G` resolved via decomposition + multi-hop). |
| `EVAL-023` (`A`, `C`, `G`) | Generation polarity hallucination caught by validator | `validation_failed` (blocked safely) | `qwen2.5:3b` occasionally echoed "under $75 allowed" for gift cards despite "strictly prohibited" clause; Phase 8 `_detect_exception_inversion` blocked unsafe output cleanly instead of returning a false positive! |
| `EVAL-008` (`G`, `F`) | Mixed-answer abstention trigger | `insufficient_evidence` despite partial `14`-char match | Model wrote "does not specify" phrasing inside a multi-part answer -> `detect_abstention_phrasing` conservatively downgraded to `insufficient_evidence`. |
| `EVAL-003` (`G`) | Over-cautious abstention | `insufficient_evidence` missing `3` business days | Extractive/reranker ordering deprioritized short notice chunk relative to accrual rules on that sampling pass. |
| `EVAL-006` (`B_bm25_only`) | Incomplete generation recall | Omitted `11:00 AM` secondary reporting window | Model returned `9:30 AM` without `11:00 AM` clause. |
| `HOLD-007` (`A_dense_baseline`) | Retrieval paraphrase gap | Abstained (`insufficient_evidence`) | Dense Top-5 missed paraphrased stipend retention chunk (`G` solved `9/9` answerables). |
| `HOLD-011` (`A` & `G`) | Ambiguity detection gap | Answered `$220` instead of clarifying standard vs high-cost city | Novel phrasing bypassed conditional ambiguity trigger in `evidence_selector.py`. |

