"""
Experiment 08: Vocabulary Logits and Numerically Stable Softmax

Concept:
The LM Head projects the final hidden vector to vocabulary-sized raw scores (logits). Subtracting
`max(logits)` before `exp()` prevents float overflow while turning logits into probabilities summing to 1.0.
"""

import numpy as np


def stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def main() -> None:
    print("=== Experiment 08: Logits & Softmax ===")
    vocab = ["leave", "vacation", "salary", "cloud", "pizza"]
    logits = np.array([4.8, 4.2, 2.5, 1.0, -0.5], dtype=np.float64)
    probs = stable_softmax(logits, temperature=1.0)
    for tok, l, p in zip(vocab, logits, probs):
        print(f"  token={tok:10s} logit={l:5.2f} -> prob={p:.4f}")
    print("Sum of probabilities:", round(float(np.sum(probs)), 6))


if __name__ == "__main__":
    main()

