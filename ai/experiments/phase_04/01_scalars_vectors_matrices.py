"""
Experiment 01: Scalars, Vectors, and Matrices Basics

Concept:
- Scalar: a single number (0D tensor), e.g., token count = 200 or learning rate = 0.001.
- Vector: an ordered 1D list of numbers, e.g., a 384-dimensional MiniLM sentence embedding.
- Matrix: a 2D rectangular grid of numbers (rows x columns), e.g., 54 policy chunks x 384 dims.

Why Needed:
Every embedding, neural layer weight, and similarity score is built out of scalars, vectors,
and matrices. Understanding shapes prevents dimension mismatch bugs.

Common Mistakes:
- Confusing vector length (number of dimensions) with vector magnitude (L2 norm).
- Multiplying matrices with incompatible inner dimensions: (m x k) @ (k x n) requires matching k.
"""

import math


def main() -> None:
    print("=== Experiment 01: Scalars, Vectors, and Matrices ===")
    # 1. Scalar (0D)
    max_pto_days = 20
    norm_target = 1.0
    print(f"Scalar max_pto_days = {max_pto_days}, type = {type(max_pto_days).__name__}")

    # 2. Vectors (1D): Toy 3-dimensional semantic coordinates
    vec_a = [0.6, 0.8, 0.0]
    vec_b = [0.0, 0.8, 0.6]
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(x * x for x in vec_a))
    mag_b = math.sqrt(sum(x * x for x in vec_b))
    print(f"Vector A = {vec_a} (dim={len(vec_a)}, magnitude={mag_a:.4f})")
    print(f"Vector B = {vec_b} (dim={len(vec_b)}, magnitude={mag_b:.4f})")
    print(f"Dot product A . B = {dot:.4f}")

    # 3. Matrix (2D): 2 chunks x 3 features (rows = chunks, cols = dimensions)
    matrix = [vec_a, vec_b]
    rows = len(matrix)
    cols = len(matrix[0])
    print(f"Matrix shape = ({rows}, {cols})")

    # Parameter change demo: scaling a vector scales its magnitude but keeps its direction
    scaled_a = [3.0 * x for x in vec_a]
    mag_scaled = math.sqrt(sum(x * x for x in scaled_a))
    print(f"Scaled A (x3) = {scaled_a}, magnitude = {mag_scaled:.4f}")


if __name__ == "__main__":
    main()

