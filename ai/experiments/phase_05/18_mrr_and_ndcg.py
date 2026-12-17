"""
Experiment 18: Mean Reciprocal Rank (MRR) and nDCG@K Calculation

Concept:
- Reciprocal Rank (RR) = 1 / rank_of_first_relevant_chunk.
- nDCG@K rewards placing ALL relevant items near the top using logarithmic rank discounts.
"""

import math


def rr(retrieved: list[str], relevant: set[str]) -> float:
    for idx, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(idx + 1) for idx, cid in enumerate(retrieved[:k], start=1) if cid in relevant)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 6) if idcg > 0 else 0.0


def main() -> None:
    print("=== Experiment 18: MRR & nDCG@K ===")
    q1_ret, q1_rel = ["c1", "c2", "c3"], {"c1"}
    q2_ret, q2_rel = ["x1", "c4", "c5"], {"c4", "c5"}
    mrr = (rr(q1_ret, q1_rel) + rr(q2_ret, q2_rel)) / 2
    print(f"Q1 RR={rr(q1_ret, q1_rel):.3f} | Q2 RR={rr(q2_ret, q2_rel):.3f} | MRR={mrr:.4f}")
    print(f"Q2 nDCG@3={ndcg_at_k(q2_ret, q2_rel, 3):.6f}")


if __name__ == "__main__":
    main()

