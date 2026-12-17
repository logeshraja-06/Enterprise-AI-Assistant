"""
Experiment 08: Inspecting Model Parameters

Concept:
Counts actual weights and biases inside `sentence-transformers/all-MiniLM-L6-v2`, broken down
by Embeddings, 6 Transformer Encoder Layers, and Pooler.

Why Needed:
Explains why `all-MiniLM-L6-v2` fits easily inside 6GB RTX 4050 VRAM (only 22.71M FP32 params ~90 MB).

Common Mistakes:
- Assuming vocabulary embeddings are negligible: 30,522 x 384 alone accounts for ~11.7M (>51%) of params!
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 08: Inspecting Model Parameters ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    st_model = mgr.get_model()
    auto_model = st_model[0].auto_model

    emb_params = sum(p.numel() for p in auto_model.embeddings.parameters())
    enc_params = sum(p.numel() for p in auto_model.encoder.parameters())
    pooler_params = sum(p.numel() for p in auto_model.pooler.parameters()) if auto_model.pooler else 0
    total = sum(p.numel() for p in st_model.parameters())

    print(f"Embeddings layer params: {emb_params:,} ({emb_params/total:.1%})")
    print(f"6 Encoder layers params: {enc_params:,} ({enc_params/total:.1%})")
    print(f"BERT Pooler params:      {pooler_params:,} (unused by Mean Pooling!)")
    print(f"Total model params:      {total:,}")
    print(f"Single encoder layer:    {enc_params // 6:,} params")
    print(f"Trainable params (eval): {sum(p.numel() for p in st_model.parameters() if p.requires_grad):,}")


if __name__ == "__main__":
    main()

