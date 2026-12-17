# Evidence Diversity (MMR) & Multi-Document Coverage

## Maximal Marginal Relevance (`ai/retrieval/optimization/diversity.py`)

MMR balances query relevance against lexical redundancy among already-selected evidence chunks:

$$\text{MMR}(c) = \lambda \cdot \tilde{r}(c) - (1 - \lambda) \cdot \max_{s \in S} \text{Jaccard}(c, s)$$

- Uses normalized relevance scores $\tilde{r}(c)$ over whichever ranking scale is active (`reranker_score`, `rrf_score`, `bm25_score`, or `cosine_similarity`) and lexical Jaccard similarity across tokenized chunk text.
- Records explicit selection/rejection rationales per chunk.

## Why MMR Is Disabled by Default (`enable_mmr = False`)

Empirical evaluation on the `10`-question development split (`phase8_dev_ablation.json`) showed:
- **`E_hybrid_reranked` (`mmr=False`)**: `6/7` mandatory answerable (`1494.8 ms`).
- **`F_hybrid_reranked_mmr_opt` (`mmr=True`)**: dropped to `5/7` (`1565.93 ms`) because MMR pushed out a relevant chunk within the same policy domain on `EVAL-008` and `EVAL-023`!
- In compact corporate policy corpora, multiple chunks from the *same* policy often encode distinct prerequisites (general allowance vs probation restriction). Accordingly, MMR is retained as an **optional educational toggle** rather than forced on by default.

## Multi-Document Coverage (`ai/retrieval/optimization/coverage.py`)

`compute_required_evidence_coverage` separates partial Top-1 hits from true completeness across all required `policy_id` and `chunk_id` targets — directly exposing single-shot dense retrieval's `0/1` miss on `EVAL-024` vs bounded multi-hop's `1/1`.

