"""
Experiment 15: Cosine Similarity Calculation

Concept:
`cosine_similarity(a, b) = (a . b) / (||a|| * ||b||)` measures the cosine of the angle
between two vectors in `[-1, 1]`, independent of magnitude.

Why Needed:
Core geometric measure of semantic similarity in Phase 5 vector search.

Common Mistakes:
- Treating cosine similarity 0.80 as "80% factually accurate" (it measures topic overlap, not truth).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.similarity import cosine_similarity, dot_product


def main() -> None:
    print("=== Experiment 15: Cosine Similarity ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    pairs = [
        ("Employees can take sick leave.", "Staff can request time off when ill."),
        ("Employees can take sick leave.", "Employees must reset their corporate passwords."),
    ]
    for a, b in pairs:
        va, _ = encode_texts(mgr, [a], device_preference="cpu")
        vb, _ = encode_texts(mgr, [b], device_preference="cpu")
        cos = cosine_similarity(va[0], vb[0])
        dp = dot_product(va[0], vb[0])
        print(f"A: {a}\nB: {b}\n  -> cosine={cos:.6f}, dot={dp:.6f}")


if __name__ == "__main__":
    main()

