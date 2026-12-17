# Phase 7 End-to-End RAG Evaluation Report

> **Scoring Integrity Statement:** Retrieval metrics use Phase 5's `provisional_human_review_required` chunk annotations (resolved cleanly to live SQLite chunk IDs). Generation metrics report exact `numerator / denominator` fractions alongside their explicit scoring methods. Full raw outputs are preserved in `storage/llm_eval/latest_rag_evaluation.json`.

---

## 1. Retrieval Metrics (Reported Separately — `N = 24` Answerable Questions)

| Metric | Result (`Num / Den`) | Rate | Scoring Method |
| :--- | :---: | :---: | :--- |
| **Hit@1** | `22 / 24` | `91.67%` | Deterministic chunk ID match (provisional labels) |
| **Hit@3** | `22 / 24` | `91.67%` | Deterministic chunk ID match (provisional labels) |
| **Hit@5** | **`24 / 24`** | **`100.00%`** | Deterministic chunk ID match (provisional labels) |
| **MRR** | — | **`0.9354`** | Mean reciprocal rank across top-10 retrieved |

---

## 2. Generation & Grounding Metrics (Primary 36 Benchmark)

| Metric | Numerator / Denominator | Rate | Scoring Method |
| :--- | :---: | :---: | :--- |
| **Answerable Claim Match** | `16 / 24` | `66.67%` | Heuristic required-claim substring coverage `>= 0.67` + `verified` |
| **Unanswerable Abstention** | **`6 / 6`** | **`100.00%`** | Deterministic `status == insufficient_evidence` |
| **Ambiguous Clarification** | **`6 / 6`** | **`100.00%`** | Deterministic `status == clarification_required` |
| **Citation Validity Rate** | **`44 / 44`** | **`100.00%`** | Deterministic snapshot & SQLite hash resolution |
| **Numeric Consistency** | `35 / 36` | `97.22%` | Deterministic regex number verification in evidence |
| **Unsupported Numeric Claim Rate** | **`0 / 24`** | **`0.00%`** | Deterministic unverified number claim inside answered set |
| **Negation Consistency** | `25 / 26` | `96.15%` | Deterministic negation token check |
| **End-to-End Eval Latency (`N = 46`)** | Median `1,082.36 ms` | p95 `4,011.00 ms` | Measured wall clock |

---

## 3. Standalone Challenge Suite (`N = 10` — Kept Separate from Primary 36)

- **Challenge Pass Rate:** **`10 / 10` (`100.00%`)** across `CHAL-001`..`CHAL-010` covering numerical conflicts (domestic `$50` vs. international `$75`), negation rules (`no 90-day rotation`, `gift cards prohibited`), probation/60-day exceptions, multi-document Day 90 synthesis, conversational follow-up rewrite (`CHAL-007`), unsupported pet insurance abstention (`CHAL-008`), ambiguous clarification (`CHAL-009`), and prompt injection resistance (`CHAL-010`).

---

## 4. Observed Answerable Misses (`8 / 24`) & Root Causes

Inspecting all 8 non-passing answerable rows (`EVAL-001`, `006`, `013`, `016`, `019`, `022`, `023`, `024`) reveals real 3B LLM behaviors:
- **Direct Answer Without Extra Secondary Figures (`EVAL-001`, `016`, `019`, `022`):** e.g., `EVAL-001` accurately replied `20 business days of PTO` `[E1]` while omitting the secondary `"1.67"` monthly accrual detail that was not asked in the prompt.
- **Formatting/Paraphrase Variations (`EVAL-006`, `023`):** Model output `"3"` numerically rather than `"Three"` spelled out (`EVAL-006`), or paraphrased `"prohibited"` (`EVAL-023`).
- **Multi-Hop Distractor Focus (`EVAL-024`):** On a 3-policy scenario (*"new hire starts March 10 asks about 4 PTO days and WFH"*), `qwen2.5:3b` anchored onto Health Insurance Day-1 rule `[E3]` rather than synthesizing `[E1]` (2 PTO probation cap) + `[E2]` (WFH post-90-day probation).
- **1 Numeric Exception Outside Answered Set (`35 / 36`):** Triggered cleanly rather than passing unverified output silently.

