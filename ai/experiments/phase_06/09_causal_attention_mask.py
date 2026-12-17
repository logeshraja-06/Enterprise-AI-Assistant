"""
Experiment 09: Causal Attention Mask Matrix

Concept:
During parallel training or prompt prefill, an upper-triangular `-inf` mask prevents position `i`
from attending to future tokens `j > i`, ensuring `softmax(-inf) = 0`.
"""

import numpy as np


def main() -> None:
    print("=== Experiment 09: Causal Attention Mask ===")
    tokens = ["Nexora", "runs", "local", "LLMs"]
    n = len(tokens)
    scores = np.ones((n, n))
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    masked_scores = scores + mask
    probs = np.exp(masked_scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    for i, tok in enumerate(tokens):
        weights = [round(float(w), 3) for w in probs[i]]
        print(f"Query {tok:6s} -> attention weights: {weights}")


if __name__ == "__main__":
    main()

