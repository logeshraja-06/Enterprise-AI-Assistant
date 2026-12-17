# Retrieval Evaluation Metrics Explained

> [!IMPORTANT]
> **Retrieval metrics measure whether relevant source chunks appear in the top-$K$ evidence returned by the search index.** They do NOT measure end-to-end LLM chatbot answer accuracy, which begins in future RAG generation phases.

---

## 1. Metric Definitions & Denominators (`ai/retrieval/evaluation.py`)

For a set of $Q$ answerable queries ($Q = 24$), let $R_q$ be the set of authoritative relevant chunk IDs for query $q$, and $L_q[:K]$ be the ordered top-$K$ retrieved chunk IDs:

| Metric | Mathematical Formula | What It Measures |
|---|---|---|
| **Hit Rate@K** | $\frac{1}{Q}\sum_{q=1}^Q \mathbb{I}(\|L_q[:K] \cap R_q\| > 0)$ | Fraction of queries with **at least one** relevant chunk in the top-$K$. |
| **Precision@K** | $\frac{1}{Q}\sum_{q=1}^Q \frac{\|L_q[:K] \cap R_q\|}{K}$ | Fraction of returned top-$K$ slots that are relevant (bounded above by $\|R_q\| / K$ when $\|R_q\| < K$). |
| **Recall@K** | $\frac{1}{Q}\sum_{q=1}^Q \frac{\|L_q[:K] \cap R_q\|}{\|R_q\|}$ | Fraction of **all** authoritative relevant chunks captured within top-$K$. |
| **MRR** | $\frac{1}{Q}\sum_{q=1}^Q \frac{1}{\text{rank}_q}$ | Average reciprocal rank of the **first** relevant chunk (`0` if absent in top $K_{\max}=10$). |
| **nDCG@K** | $\frac{\sum_{i=1}^K \frac{\mathbb{I}(L_q[i]\in R_q)}{\log_2(i+1)}}{\sum_{i=1}^{\min(K,\|R_q\|)} \frac{1}{\log_2(i+1)}}$ | Graded ranking quality rewarding relevant hits placed near rank 1 (`IDCG` normalizes multi-chunk answers to `1.0`). |

## 2. Why Precision@5 Looks Low (`0.2083`) Even When Recall@5 = `1.0`

Across our `24` answerable Nexora questions, most questions have only **1** (sometimes 2) truly relevant chunks ($|R_q| \approx 1.04$). Even under a **perfect** oracle ranker that returns the 1 exact chunk at rank 1 and 4 neutral chunks in ranks 2–5, $\text{Precision@5} = 1 / 5 = 0.20$. Therefore, **Hit Rate@K**, **Recall@K**, **MRR**, and **nDCG@K** are far more informative than raw Precision@5 alone when $|R_q| \ll K$.

## 3. Keeping Answerable, Unanswerable & Ambiguous Queries Separate

- **24 Answerable Queries (`EVAL-001`..`EVAL-024`):** Scored using Hit@K, Precision@K, Recall@K, MRR, and nDCG@K against non-circular authoritative spans (`ANSWERABLE_SPAN_SPECS`).
- **6 Unanswerable Queries (`EVAL-025`..`EVAL-030`):** Never treated as having "correct retrieved answers." Instead we monitor nearest-neighbor similarity hazard (e.g., `"paid pet bereavement leave"` scored `0.5764` against `POL-HR-001` Bereavement section!).
- **6 Ambiguous Queries (`EVAL-031`..`EVAL-036`):** Track how many distinct policies appear in top-5 to observe multi-document ambiguity (to be resolved via clarification or answer synthesis in future RAG phases).

