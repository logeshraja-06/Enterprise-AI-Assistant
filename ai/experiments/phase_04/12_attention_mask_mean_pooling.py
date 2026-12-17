"""
Experiment 12: Attention-Mask-Aware Mean Pooling

Concept:
A Transformer outputs one vector per token `(batch, seq_len, hidden)`. Mean pooling averages
only REAL tokens (`attention_mask == 1`) and ignores `[PAD]` tokens (`attention_mask == 0`).

Why Needed:
If `[PAD]` tokens were averaged in, short sentences inside a padded batch would get
corrupted vectors depending on the longest sentence in the batch!

Common Mistakes:
- Calling `.mean(dim=1)` blindly without multiplying by the expanded attention mask.
- Dividing by `seq_len` instead of `attention_mask.sum(dim=1).clamp(min=1e-9)`.
"""

import torch


def main() -> None:
    print("=== Experiment 12: Attention-Mask-Aware Mean Pooling ===")
    # 1 sentence padded to length 4: first 2 tokens real (value 2.0 and 4.0), last 2 are PAD (999.0 noise)
    hidden = torch.tensor([[[2.0, 2.0], [4.0, 4.0], [999.0, 999.0], [999.0, 999.0]]])
    mask = torch.tensor([[1, 1, 0, 0]])

    naive_mean = hidden.mean(dim=1)
    mask_exp = mask.unsqueeze(-1).float()
    proper_mean = (hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)

    print(f"Naive unmasked mean (CORRUPTED by PAD): {naive_mean.tolist()}")
    print(f"Mask-aware mean (expected [3.0, 3.0]):  {proper_mean.tolist()}")


if __name__ == "__main__":
    main()

