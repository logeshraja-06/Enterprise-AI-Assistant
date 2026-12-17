"""
Experiment 03: PyTorch Tensors and Tensor Shapes

Concept:
A PyTorch `torch.Tensor` is like a NumPy array that can also live on NVIDIA GPU VRAM
and participate in neural network layers. Transformer inputs/outputs are 2D or 3D tensors.

Why Needed:
`all-MiniLM-L6-v2` expects `(batch_size, seq_len)` integer tensors and outputs
`(batch_size, seq_len, 384)` float hidden states.

Common Mistakes:
- Passing float tensors as `input_ids` (token IDs must be `torch.long` / `int64`).
- Forgetting the batch dimension: passing shape `(seq_len,)` instead of `(1, seq_len)`.
"""

import torch


def main() -> None:
    print("=== Experiment 03: PyTorch Tensors & Shapes ===")
    # Simulated batch of 2 sequences, each length 5 tokens: shape (2, 5)
    input_ids = torch.tensor(
        [
            [101, 5126, 4374, 2322, 102],
            [101, 20712, 102, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    print(f"input_ids shape: {tuple(input_ids.shape)}, dtype: {input_ids.dtype}, device: {input_ids.device}")
    print(f"attention_mask shape: {tuple(attention_mask.shape)}, dtype: {attention_mask.dtype}")

    # Simulated hidden state from Transformer: (batch=2, seq_len=5, hidden_size=384)
    hidden = torch.randn((2, 5, 384), dtype=torch.float32)
    print(f"Simulated last_hidden_state shape: {tuple(hidden.shape)}")

    # Unsqueeze adds a broadcasting dimension -> (2, 5, 1)
    mask_expanded = attention_mask.unsqueeze(-1).float()
    print(f"Expanded mask shape: {tuple(mask_expanded.shape)}")
    print(f"Real tokens per sentence: {attention_mask.sum(dim=1).tolist()}")


if __name__ == "__main__":
    main()

