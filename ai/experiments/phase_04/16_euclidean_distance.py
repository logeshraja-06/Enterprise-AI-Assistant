"""
Experiment 16: Euclidean (L2) Distance Calculation

Concept:
`euclidean_distance(a, b) = ||a - b||_2 = sqrt(sum((a_i - b_i)^2))` measures straight-line
distance between two vector tips. For unit vectors, `0.0` = identical, `sqrt(2) ~= 1.4142` = orthogonal, `2.0` = opposite.

Why Needed:
Many vector indexes support L2 distance (`||a - b||_2`); understanding its algebraic link to cosine
avoid misinterpreting larger distances vs. higher similarities.

Common Mistakes:
- Expecting larger Euclidean distance to mean more similar (smaller distance = more similar!).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.similarity import cosine_similarity, euclidean_distance


def main() -> None:
    print("=== Experiment 16: Euclidean Distance ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    s_same = "Multi-factor authentication is mandatory for all accounts."
    s_rel = "All corporate logins require 2FA security verification."
    s_diff = "International travel meals are capped at $75 USD per day."
    vecs, _ = encode_texts(mgr, [s_same, s_rel, s_diff], device_preference="cpu")

    print(f"Same vs Rel  -> cosine={cosine_similarity(vecs[0], vecs[1]):.4f}, L2={euclidean_distance(vecs[0], vecs[1]):.4f}")
    print(f"Same vs Diff -> cosine={cosine_similarity(vecs[0], vecs[2]):.4f}, L2={euclidean_distance(vecs[0], vecs[2]):.4f}")


if __name__ == "__main__":
    main()

