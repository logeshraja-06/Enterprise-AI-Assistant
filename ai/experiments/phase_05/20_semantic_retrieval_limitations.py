"""
Experiment 20: Semantic Retrieval Limitations (Numbers, Negations, and Missing Facts)

Concept:
Dense bi-encoder embeddings map shared vocabulary/topic into neighboring regions. Contradictory
numbers ("10 days" vs "20 days") or negations ("allowed" vs "strictly prohibited") still score high.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.encoder import encode_texts
from ai.retrieval.similarity import cosine_similarity


def main() -> None:
    print("=== Experiment 20: Semantic Retrieval Limitations ===")
    mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    pairs = [
        ("Numerical conflict", "Employees receive 10 annual PTO days.", "Employees receive 20 annual PTO days."),
        ("Negation flip", "Public generative AI tools are permitted for confidential data.", "Public generative AI tools are strictly prohibited for confidential data."),
    ]
    for label, a, b in pairs:
        vecs, _ = encode_texts(mgr, [a, b], batch_size=2, normalize_embeddings=True)
        sim = cosine_similarity(vecs[0], vecs[1])
        print(f"{label:20s}: cosine_similarity={sim:.4f} (high score despite opposite policy meaning!)")


if __name__ == "__main__":
    main()

