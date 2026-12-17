"""Attention-mask-aware mean pooling implemented explicitly in PyTorch and NumPy."""

import numpy as np


def mean_pool_pytorch(last_hidden_state, attention_mask):
    """
    Compute attention-mask-aware mean pooling over token embeddings.

    last_hidden_state: (batch_size, seq_len, hidden_size)
    attention_mask:    (batch_size, seq_len) with 1 for real tokens, 0 for [PAD]
    """
    import torch

    mask_expanded = (
        attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    )
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def mean_pool_numpy(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """NumPy equivalent of attention-mask-aware mean pooling for educational inspection."""
    mask = np.expand_dims(attention_mask.astype(np.float32), axis=-1)
    sum_emb = np.sum(last_hidden_state.astype(np.float32) * mask, axis=1)
    sum_mask = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return (sum_emb / sum_mask).astype(np.float32)

