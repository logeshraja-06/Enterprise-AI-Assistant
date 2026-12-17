"""
Experiment 20: Similarity Limitations (Negation & Conflicting Numbers)

Concept:
Dense sentence embeddings encode topical neighborhood rather than logical truth tables.
Opposites ("allowed" vs "NOT allowed") and conflicting numbers ("10 days" vs "20 days")
share nearly identical context tokens, yielding high cosine similarity!

Why Needed:
Demonstrates why Phase 5/6 RAG MUST pair semantic search with grounded LLM verification,
exact rule checks, or metadata filters instead of blindly trusting high similarity scores.

Common Mistakes:
- Assuming cosine similarity >= 0.85 implies two policy statements agree factually.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.similarity import compute_pairwise_metrics


def main() -> None:
    print("=== Experiment 20: Embedding Similarity Limitations ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    traps = [
        (
            "Negation Polarity Trap",
            "Employees are allowed to accept gift cards from vendors.",
            "Employees are NOT allowed to accept gift cards from vendors.",
        ),
        (
            "Numeric Conflict Trap",
            "Employees receive 10 leave days per year.",
            "Employees receive 20 leave days per year.",
        ),
    ]
    for label, a, b in traps:
        vecs, _ = encode_texts(mgr, [a, b], batch_size=2, device_preference="cpu")
        metrics = compute_pairwise_metrics(vecs[0], vecs[1])
        print(f"[{label}]")
        print(f"  A: {a}")
        print(f"  B: {b}")
        print(f"  Cosine similarity: {metrics['cosine_similarity']} | L2 distance: {metrics['euclidean_distance']}")


if __name__ == "__main__":
    main()

