# Retrieval Evaluation Report (36-Question Benchmark)

> [!IMPORTANT]
> Relevance labels in `datasets/evaluation/retrieval_relevance_labels.json` are marked **`provisional_human_review_required`**. They were constructed independently from human-authored authoritative policy IDs and factual source spans (`ANSWERABLE_SPAN_SPECS`) without circular feedback from the embedding or retrieval model. Metrics below measure **retrieval evidence placement**, not LLM answer accuracy.

---

## 1. Corpus & Query Breakdown

- **Collection Evaluated:** `nexora_policies_structure__2a66614e5ed1` (`54` active `structure_aware` chunks across `8` Nexora Technologies policies)
- **Embedding Space:** `sentence-transformers/all-MiniLM-L6-v2` (pinned rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-d L2-normalized `float32`, `heading_plus_text`)
- **Dataset Split:** `24` Answerable (`EVAL-001`..`EVAL-024`), `6` Unanswerable (`EVAL-025`..`EVAL-030`), `6` Ambiguous (`EVAL-031`..`EVAL-036`)

## 2. Answerable Query Metrics (`Q = 24`)

| Top-$K$ | Hit Rate@K | Precision@K | Recall@K | nDCG@K |
|---|---|---|---|---|
| **K = 1** | **0.9167** (22 / 24) | 0.9167 | 0.8958 | 0.9167 |
| **K = 3** | **0.9167** (22 / 24) | 0.3194 | 0.9167 | 0.9167 |
| **K = 5** | **1.0000** (24 / 24) | 0.2083 | **1.0000** | **0.9507** |
| **K = 10** | **1.0000** (24 / 24) | 0.1042 | **1.0000** | **0.9507** |

- **Mean Reciprocal Rank (MRR):** **`0.9354`**
- **ChromaDB HNSW vs. Exact NumPy Top-5 Agreement:** **`1.0000`** (`100%` overlap across all 24 answerable queries)
- **Latency (Answerable Set):**
  - Query Embedding Median: **`29.543 ms`**
  - Chroma Vector Search Median: **`7.338 ms`**
  - End-to-End Retrieval Median: **`40.051 ms`** (`p95 = 64.315 ms`)
- **K=1 Misses Resolved by K=5 (`failed_at_k1_ids`):**
  - `EVAL-005` (`POL-HR-002` standard office/core hours — retrieved within top 5)
  - `EVAL-019` (retrieved within top 5)
  - `failed_at_k5_count`: **`0`**

## 3. Unanswerable Query Telemetry (`EVAL-025`..`EVAL-030`)

Every vector query still returns nearest neighbors even when the corpus contains zero factual support:

| ID | Unanswerable Question | Top-1 Similarity | Nearest Chunk Returned |
|---|---|---|---|
| `EVAL-025` | Paid pet bereavement leave if dog passes away | **0.5764** | `POL-HR-001` — 5. Bereavement and Public Holidays |
| `EVAL-026` | ESOP vesting schedule and cliff period | 0.4341 | `POL-HR-004` — 1. Purpose and Scope |
| `EVAL-027` | Monthly gym membership reimbursement | 0.4563 | `POL-HR-005` — 3. Health, Dental, and Vision Insurance |
| `EVAL-028` | Salary paid in cryptocurrency | 0.4533 | `POL-HR-005` — 2. Payroll Schedule and Annual Reviews |
| `EVAL-029` | Paid sabbatical after 5 years tenure | 0.4914 | `POL-HR-001` — 5. Bereavement and Public Holidays |
| `EVAL-030` | Personal laptop BYOD stipend | 0.3793 | `POL-HR-003` — 4. Home Office Equipment Stipend |

**Key Engineering Finding:** `EVAL-025` (`0.5764`) exceeds several valid answerable queries in cosine similarity—proving cosine score alone cannot determine answerability. Strict source grounding and refusal logic belong to Phase 6 RAG synthesis & guardrails.

## 4. Ambiguous Query Telemetry (`EVAL-031`..`EVAL-036`)

- `EVAL-031` (*"advance notice before taking leave"*): Top-5 spanned `POL-HR-001`, `POL-HR-004`, `POL-HR-005` (`top1 = 0.4481`).
- `EVAL-032` (*"daily meal allowance when traveling"*): Spanned `POL-FIN-001`, `POL-HR-002`, `POL-HR-003`, `POL-HR-005` (`top1 = 0.4331`).
- `EVAL-035` (*"when does health insurance become active"*): Ranked `POL-HR-004` onboarding overview (`0.6056`) ahead of `POL-HR-005` benefit terms, while capturing `POL-HR-005` within top 5.

