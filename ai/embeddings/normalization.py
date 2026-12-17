"""L2 vector normalization and norm calculation utilities."""

import numpy as np


def l2_normalize_pytorch(tensor):
    """Apply L2 normalization along the final embedding dimension in PyTorch."""
    import torch.nn.functional as F

    return F.normalize(tensor, p=2, dim=-1)


def l2_normalize_numpy(vectors: np.ndarray) -> np.ndarray:
    """Normalize a 1D or 2D float32 array to unit L2 norm safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return arr.copy()
        return (arr / norm).astype(np.float32)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = arr / safe_norms
    return normalized.astype(np.float32)


def compute_vector_norms(vectors: np.ndarray) -> np.ndarray:
    """Compute per-row L2 norms for a 2D embedding matrix."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        return np.array([float(np.linalg.norm(arr))], dtype=np.float32)
    return np.linalg.norm(arr, axis=1).astype(np.float32)

