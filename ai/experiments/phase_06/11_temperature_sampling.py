"""
Experiment 11: Temperature Scaling (`T = 0.1, 0.7, 1.5`)

Concept:
Temperature divides logits (`z_i / T`) before Softmax. Low temperature concentrates probability mass
on top candidates (focused output); high temperature flattens the curve (diverse, noisier output).
"""

import numpy as np


def softmax_t(logits: np.ndarray, t: float) -> np.ndarray:
    z = logits / max(t, 1e-6)
    z -= np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def main() -> None:
    print("=== Experiment 11: Temperature Sampling ===")
    vocab = ["policy", "guideline", "memo", "note"]
    logits = np.array([4.5, 3.8, 2.2, 0.9])
    for t in (0.1, 0.7, 1.5):
        probs = [round(float(p), 4) for p in softmax_t(logits, t)]
        print(f"T={t:3.1f} -> {dict(zip(vocab, probs))}")


if __name__ == "__main__":
    main()

