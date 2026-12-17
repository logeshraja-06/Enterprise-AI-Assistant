"""
Experiment 10: Query-Key-Value Scaled Dot-Product Self-Attention

Concept:
Self-attention lets every token attend to relevant context tokens via:
`Attention(Q, K, V) = softmax((Q @ K.T) / sqrt(d_k) + mask_penalty) @ V`

Why Needed:
Shows internally why `sqrt(d_k)` scaling stabilizes gradients and why attention masks
assign `-1e9` penalty so `[PAD]` tokens receive 0.0 attention weight.

Common Mistakes:
- Omitting `/ math.sqrt(d_k)` -> softmax saturates on high dimensions.
- Passing `mask=0` directly without converting to additive `-1e9` before softmax.
"""

import math
import torch
import torch.nn.functional as F


def main() -> None:
    print("=== Experiment 10: QKV Scaled Dot-Product Attention ===")
    torch.manual_seed(0)
    # 1 sentence, 4 tokens (4th is [PAD]), d_k = 8
    d_k = 8
    Q = torch.randn((4, d_k))
    K = torch.randn((4, d_k))
    V = torch.randn((4, d_k))
    mask = torch.tensor([1, 1, 1, 0])  # last token is padding

    raw_scores = (Q @ K.T) / math.sqrt(d_k)
    # Mask columns where key is padding (mask == 0)
    masked_scores = raw_scores.masked_fill(mask.unsqueeze(0) == 0, -1e9)
    weights = F.softmax(masked_scores, dim=-1)
    attended = weights @ V

    print("Scaled attention weights matrix (rows=query tokens, cols=key tokens):")
    print(torch.round(weights, decimals=4))
    print(f"Column 3 ([PAD]) attention weights: {weights[:, 3].tolist()}")
    print(f"Attended output shape: {tuple(attended.shape)}")


if __name__ == "__main__":
    main()

