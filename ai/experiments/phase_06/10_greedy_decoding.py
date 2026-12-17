"""
Experiment 10: Greedy Decoding (`argmax`) vs. Stochastic Sampling

Concept:
Greedy decoding always picks the single highest-probability token (`argmax`). While deterministic on
identical hardware/precision, it can produce repetitive phrasing compared to controlled sampling.
"""

import numpy as np


def main() -> None:
    print("=== Experiment 10: Greedy Decoding ===")
    vocab = ["policy", "guideline", "handbook", "rule"]
    probs = np.array([0.52, 0.31, 0.12, 0.05])
    greedy_choice = vocab[int(np.argmax(probs))]
    rng = np.random.default_rng(42)
    samples = [vocab[int(rng.choice(len(vocab), p=probs))] for _ in range(5)]
    print("Greedy argmax:", greedy_choice)
    print("5 Stochastic samples:", samples)


if __name__ == "__main__":
    main()

