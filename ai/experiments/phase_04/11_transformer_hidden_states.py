"""
Experiment 11: Transformer Hidden State Inspection

Concept:
MiniLM passes token tensors through 6 Transformer Encoder layers. Each layer returns a
3D tensor `(batch_size, seq_len, 384)`. Layer 0 has token+position embeddings; layers 1-6
refine contextual token representations.

Why Needed:
Verifies tensor shapes at every internal stage before pooling collapses `seq_len` away.

Common Mistakes:
- Confusing BERT's `pooler_output` (used for Next Sentence Prediction pretraining) with
  `last_hidden_state` mean pooling (what all-MiniLM-L6-v2 actually uses).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.encoder import inspect_transformer_forward
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 11: Transformer Hidden State Inspection ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    res = inspect_transformer_forward(mgr, "Employees receive 20 days of annual paid time off.")
    print(f"Tokens ({res['token_count']}): {res['tokens']}")
    print(f"Input tensor shape:       {res['input_tensor_shape']}")
    print(f"Initial embedding shape:  {res['initial_token_embedding_shape']}")
    print(f"All hidden state shapes ({len(res['hidden_state_shapes'])} entries): {res['hidden_state_shapes'][0]} -> {res['last_hidden_state_shape']}")
    print(f"Pooled embedding shape:   {res['pooled_embedding_shape']}")
    print(f"Final dimension & norm:   {res['final_embedding_dimension']} / norm={res['vector_norm']}")


if __name__ == "__main__":
    main()

