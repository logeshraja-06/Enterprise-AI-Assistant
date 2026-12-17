"""
Experiment 05: Manual Cosine Similarity & Chroma Distance Convention

Concept:
Verifies ChromaDB cosine distance identity: `cosine_similarity = 1 - cosine_distance`.
"""

import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.similarity import cosine_distance, cosine_distance_to_similarity, cosine_similarity


def main() -> None:
    print("=== Experiment 05: Manual Cosine Similarity & Distance ===")
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    sim = cosine_similarity(a, b)
    dist = cosine_distance(a, b)
    reconstructed = cosine_distance_to_similarity(dist)
    print(f"Cosine similarity: {sim:.6f}")
    print(f"Cosine distance:   {dist:.6f}")
    print(f"1 - cos_distance:  {reconstructed:.6f}")


if __name__ == "__main__":
    main()

