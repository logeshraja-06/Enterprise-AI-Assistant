"""
Experiment 07: Loading the Pretrained MiniLM Model

Concept:
Uses the project's `MiniLMEmbeddingModelManager` with pinned revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `trust_remote_code=False`, and local cache.

Why Needed:
Separates model weights (`all-MiniLM-L6-v2` 90.87 MB safetensors) from per-request runtime inference.

Common Mistakes:
- Re-instantiating `SentenceTransformer()` inside every API request (adds seconds/VRAM spikes).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 07: Pretrained MiniLM Loading ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="auto")
    mgr.get_model()
    info = mgr.get_model_info(load_if_needed=False)
    print(f"Model ID: {info['model_identifier']}")
    print(f"Pinned revision: {info['pinned_revision']}")
    print(f"Resolved revision: {info['resolved_revision']}")
    print(f"Loaded from offline cache: {info['loaded_from_offline_cache']}")
    print(f"Active device: {info['active_device']} (CUDA available: {info['cuda_available']})")
    print(f"Embedding dimension: {info['embedding_dimension']}")
    print(f"Effective max sequence length: {info['effective_max_seq_length']}")
    print(f"Module pipeline: {info['architecture_details']['module_pipeline']}")
    print(f"License: {info['license']}")


if __name__ == "__main__":
    main()

