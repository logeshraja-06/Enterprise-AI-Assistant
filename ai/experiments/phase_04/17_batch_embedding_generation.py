"""
Experiment 17: Batch Embedding Generation

Concept:
Encoding multiple chunks together in a padded matrix (`batch_size=16` or `32`) amortizes
Python overhead and exploits parallel BLAS/CUDA cores compared to encoding 1 chunk at a time.

Why Needed:
Shows batch shape preservation and verifies identical outputs across batch sizes (due to mask-aware pooling).

Common Mistakes:
- Assuming larger batch sizes always linearly speed up tiny corpora without benchmarking.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 17: Batch Embedding Generation ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="auto")
    samples = [
        "Full-time employees receive 20 PTO days per year.",
        "MFA is mandatory on all corporate systems.",
        "Domestic travel meals are reimbursed up to $50 per day.",
        "Probation lasts 90 calendar days from the start date.",
    ]
    v_bs1, meta1 = encode_texts(mgr, samples, batch_size=1)
    v_bs4, meta4 = encode_texts(mgr, samples, batch_size=4)
    diff = float(np.max(np.abs(v_bs1 - v_bs4)))
    print(f"Batch=1 shape={v_bs1.shape}, latency={meta1['latency_ms']} ms")
    print(f"Batch=4 shape={v_bs4.shape}, latency={meta4['latency_ms']} ms")
    print(f"Max numerical diff (batch=1 vs batch=4): {diff:.2e}")


if __name__ == "__main__":
    main()

