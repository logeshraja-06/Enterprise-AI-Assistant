# Strict Unseen Holdout Generalization Report (`HOLD-001`..`HOLD-012`)

## Evaluation Discipline

The `12`-question holdout split (`9` paraphrased answerable, `1` unanswerable, `1` ambiguous clarification, `1` indirect prompt injection) was kept completely unseen during Phase 8 development. Only after freezing **`G_full_advanced_multihop`** (`hybrid_reranked`, `rerank_device=cuda`, `enable_mmr=False`, `enable_decomposition=True`, `enable_multi_hop=True`, `enable_compression=True`) on the `10`-question development split was the unseen holdout evaluated once against `A_dense_baseline`.

## Observed Holdout Results (`phase8_full_eval_and_ablation.json`)

| Metric | Baseline `A_dense_baseline` | Frozen Phase 8 `G_full_advanced_multihop` | Delta |
| --- | --- | --- | --- |
| Mandatory Answerable Correctness | `8/9` (`88.9%`) | **`9/9` (`100.0%`)** | **`+11.1%` (`+1/9`)** |
| Unanswerable Abstention | `1/1` (`100%`) | `1/1` (`100%`) | `0` |
| Ambiguous Clarification | `0/1` (`0%`) | `0/1` (`0%`) | Shared gap (`HOLD-011`) |
| Citation Validity | `19/19` (`100%`) | `16/16` (`100%`) | Both 100% |
| Numeric & Negation Safety | Passed | Passed | Verified |
| Median End-to-End Latency | `1747.05 ms` | **`1488.41 ms`** | **`-258.64 ms` faster** |

## Notable Holdout Cases

- **`HOLD-007` (Resolved by Frozen Phase 8)**: Dense baseline abstained (`insufficient_evidence`), missing the `$1,250` stipend retention rule under novel phrasing; Frozen Phase 8 `G` retrieved the exact clause and answered accurately with `[E#]` citations.
- **`HOLD-011` (Shared Ambiguity Failure)**: Both `A` and `G` answered `$220 USD per night for standard cities` instead of asking whether the employee is traveling to a standard or high-cost city. This cleanly documents remaining heuristic limits in `evidence_selector.py` on novel ambiguous travel wording without overfitting the holdout set.

