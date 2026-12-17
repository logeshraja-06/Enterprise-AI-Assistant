"""
Experiment 12: Top-K Sampling Filter

Concept:
LLM Top-K sampling zeroes out all tokens outside the K highest-probability candidates before
sampling (distinguished cleanly from Phase 5 Retrieval Top-K chunk count).
"""

import numpy as np


def apply_top_k(probs: np.ndarray, k: int) -> np.ndarray:
    idx = np.argsort(-probs)
    filtered = np.zeros_like(probs)
    keep = idx[:k]
    filtered[keep] = probs[keep]
    return filtered / np.sum(filtered)


def main() -> None:
    print("=== Experiment 12: Top-K Sampling ===")
    vocab = ["annual", "sick", "parental", "holiday", "sabbatical", "pizza"]
    probs = np.array([0.40, 0.25, 0.15, 0.10, 0.08, 0.02])
    for k in (1, 3, 5):
        res = [round(float(x), 4) for x in apply_top_k(probs, k)]
        print(f"Top-K={k} -> {dict(zip(vocab, res))}")


if __name__ == "__main__":
    main()

