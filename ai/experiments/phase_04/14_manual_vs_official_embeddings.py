"""
Experiment 14: Manual AutoModel Mean Pooling vs. Official SentenceTransformer

Concept:
Runs BOTH:
1. Official `SentenceTransformer.encode(...)`
2. Raw Hugging Face `AutoModel(**tokens)` + manual `mean_pool_pytorch(...)` + manual `l2_normalize_pytorch(...)`
and measures exact numerical agreement.

Why Needed:
Proves there is zero hidden magic inside SentenceTransformer — it is literally Transformer -> Mean Pool -> L2 Norm.

Common Mistakes:
- Applying `truncation=True` or forgetting `model.eval()` on the manual model.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import compare_manual_automodel_vs_sentence_transformer
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 14: Manual vs. Official SentenceTransformer ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="auto")
    res = compare_manual_automodel_vs_sentence_transformer(
        mgr, "Full-time employees receive 20 business days of Paid Time Off."
    )
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

