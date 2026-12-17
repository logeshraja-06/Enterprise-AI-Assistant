"""
Experiment 13: L2 Normalization

Concept:
L2 normalization divides a vector `v` by its Euclidean norm `||v||_2 = sqrt(sum(v_i^2))`
so its length becomes exactly `1.0`.

Why Needed:
For unit vectors (`||u|| = ||v|| = 1`), dot product `u . v` equals cosine similarity,
and squared Euclidean distance is directly monotonic with cosine similarity: `||u - v||^2 = 2 - 2*(u . v)`.

Common Mistakes:
- Dividing by zero norm on degenerate vectors without `.clamp(min=1e-12)`.
"""

import numpy as np


def main() -> None:
    print("=== Experiment 13: L2 Normalization ===")
    v = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    raw_norm = float(np.linalg.norm(v))
    u = v / max(raw_norm, 1e-12)
    unit_norm = float(np.linalg.norm(u))
    print(f"Original vector: {v.tolist()}, L2 norm = {raw_norm:.6f}")
    print(f"Unit vector:     {u.tolist()}, L2 norm = {unit_norm:.6f}")


if __name__ == "__main__":
    main()

