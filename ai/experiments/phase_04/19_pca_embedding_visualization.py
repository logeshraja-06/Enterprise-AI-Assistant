"""
Experiment 19: PCA 2D Embedding Visualization

Concept:
Principal Component Analysis (PCA) via SVD projects 384-dimensional vectors down onto the
2 orthogonal directions that capture the most variance across the corpus.

Why Needed:
Allows human inspection of how chunks distribute in 2D space, while measuring exact
explained variance lost by dropping 382 dimensions.

Common Mistakes:
- Treating 2D PCA proximity as exact 384-d cosine similarity or proof of RAG retrieval accuracy.
"""

import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 19: PCA Dimensionality Reduction (384D -> 2D) ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    sentences = [
        "Employees get 20 paid vacation days per year.",
        "Sick leave covers up to 10 business days annually.",
        "All laptops require BitLocker or FileVault encryption.",
        "Multi-factor authentication is required on VPN access.",
        "Domestic travel meals are capped at $50 per day.",
        "Receipts must be submitted within 30 days for reimbursement.",
    ]
    vecs, _ = encode_texts(mgr, sentences, batch_size=6, device_preference="cpu")
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(S ** 2))
    evr = (S[:2] ** 2) / total_var
    print(f"Input shape: {vecs.shape}")
    print(f"PC1 explained variance: {evr[0]:.2%}")
    print(f"PC2 explained variance: {evr[1]:.2%}")
    print(f"Cumulative 2D variance preserved: {float(np.sum(evr)):.2%} (remainder is lost!)")


if __name__ == "__main__":
    main()

