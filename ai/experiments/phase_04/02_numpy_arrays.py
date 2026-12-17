"""
Experiment 02: NumPy Arrays and Vectorized Operations

Concept:
NumPy (`np.ndarray`) stores typed numerical arrays in contiguous C-memory, allowing
fast C/SIMD vector and matrix math instead of slow Python loops.

Why Needed:
MiniLM embeddings are persisted as contiguous little-endian float32 arrays `(N, 384)`.

Common Mistakes:
- Allowing float64 when storage expects float32 (doubles memory size).
- Using `np.load(..., allow_pickle=True)` on untrusted files (security risk; always use False).
"""

import numpy as np


def main() -> None:
    print("=== Experiment 02: NumPy Arrays ===")
    # Explicit FP32 matrix (3 toy chunks x 4 dimensions)
    embeddings = np.array(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.6, 0.8],
        ],
        dtype=np.float32,
    )
    print(f"Array shape: {embeddings.shape}, dtype: {embeddings.dtype}")
    print(f"Byte size: {embeddings.nbytes} bytes (3 * 4 * 4 bytes = 48)")

    # Vectorized L2 norm per row (axis=1)
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"Row L2 norms: {norms}")

    # Vectorized matrix-matrix similarity (since rows are unit norm, M @ M.T gives pairwise cosine)
    sim_matrix = embeddings @ embeddings.T
    print("Pairwise similarity matrix:\n", np.round(sim_matrix, 4))

    # Effect of changing dtype from float32 to float16
    emb_f16 = embeddings.astype(np.float16)
    print(f"FP16 byte size: {emb_f16.nbytes} bytes (half of FP32, slightly lower precision)")


if __name__ == "__main__":
    main()

