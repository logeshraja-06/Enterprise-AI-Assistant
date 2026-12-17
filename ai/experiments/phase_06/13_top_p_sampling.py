"""
Experiment 13: Nucleus (Top-P) Sampling

Concept:
Top-P selects the smallest set of top-ranked tokens whose cumulative probability reaches >= P,
adapting dynamically to confident distributions vs. uncertain flat distributions.
"""

import numpy as np


def apply_top_p(probs: np.ndarray, p: float) -> list[tuple[int, float]]:
    order = np.argsort(-probs)
    cum = 0.0
    kept = []
    for idx in order:
        kept.append((int(idx), float(probs[idx])))
        cum += float(probs[idx])
        if cum >= p:
            break
    tot = sum(val for _, val in kept)
    return [(i, round(val / tot, 4)) for i, val in kept]


def main() -> None:
    print("=== Experiment 13: Top-P Sampling ===")
    vocab = ["days", "weeks", "hours", "months", "years"]
    sharp = np.array([0.88, 0.07, 0.03, 0.01, 0.01])
    flat = np.array([0.28, 0.25, 0.22, 0.15, 0.10])
    print("Sharp dist Top-P=0.90:", [(vocab[i], v) for i, v in apply_top_p(sharp, 0.90)])
    print("Flat  dist Top-P=0.90:", [(vocab[i], v) for i, v in apply_top_p(flat, 0.90)])


if __name__ == "__main__":
    main()

