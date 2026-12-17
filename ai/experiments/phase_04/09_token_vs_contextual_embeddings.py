"""
Experiment 09: Static Token Embeddings vs. Contextual Embeddings

Concept:
Before Transformer layers run, identical words look up the exact same static vector from the
embedding table (e.g., "bank" has one static embedding). After 6 Transformer self-attention layers,
each token's hidden state becomes contextualized by surrounding words.

Why Needed:
Explains why "sick leave balance" and "leave the building immediately" produce different representations
even though both share the token `leave`.

Common Mistakes:
- Stopping after `model.embeddings(...)` without passing through Transformer encoder layers.
"""

import pathlib
import sys
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.similarity import cosine_similarity


def main() -> None:
    print("=== Experiment 09: Static vs. Contextual Embeddings ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="cpu")
    st = mgr.get_model()
    tok = st.tokenizer
    auto = st[0].auto_model

    s1 = "Employees accrue paid leave."
    s2 = "Please leave the secure room."

    enc1 = tok(s1, return_tensors="pt")
    enc2 = tok(s2, return_tensors="pt")
    toks1 = tok.convert_ids_to_tokens(enc1["input_ids"][0].tolist())
    toks2 = tok.convert_ids_to_tokens(enc2["input_ids"][0].tolist())
    idx1 = toks1.index("leave")
    idx2 = toks2.index("leave")

    with torch.inference_mode():
        stat1 = auto.embeddings(input_ids=enc1["input_ids"])[0, idx1].numpy()
        stat2 = auto.embeddings(input_ids=enc2["input_ids"])[0, idx2].numpy()
        ctx1 = auto(**enc1).last_hidden_state[0, idx1].numpy()
        ctx2 = auto(**enc2).last_hidden_state[0, idx2].numpy()

    print(f"Static 'leave' similarity  (token + pos): {cosine_similarity(stat1, stat2):.4f}")
    print(f"Contextual 'leave' similarity (layer 6):  {cosine_similarity(ctx1, ctx2):.4f}")
    print("Notice contextual similarity drops because surrounding context differentiates the meaning!")


if __name__ == "__main__":
    main()

