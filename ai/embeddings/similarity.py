"""Educational pairwise vector similarity calculations (NumPy).

Used strictly for pairwise educational comparison—never corpus-wide search.
"""

from typing import Optional
import numpy as np


def dot_product(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    return float(np.dot(a, b))


def vector_magnitude(vec: np.ndarray) -> float:
    v = np.asarray(vec, dtype=np.float64)
    return float(np.linalg.norm(v))


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def compute_pairwise_metrics(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    raw_vec_a: Optional[np.ndarray] = None,
    raw_vec_b: Optional[np.ndarray] = None,
) -> dict:
    """Compute cosine similarity, dot product, Euclidean distance, and norms."""
    metrics = {
        "norm_a": round(vector_magnitude(vec_a), 6),
        "norm_b": round(vector_magnitude(vec_b), 6),
        "cosine_similarity": round(cosine_similarity(vec_a, vec_b), 6),
        "dot_product": round(dot_product(vec_a, vec_b), 6),
        "euclidean_distance": round(euclidean_distance(vec_a, vec_b), 6),
    }
    if raw_vec_a is not None and raw_vec_b is not None:
        metrics["unnormalized_norm_a"] = round(vector_magnitude(raw_vec_a), 6)
        metrics["unnormalized_norm_b"] = round(vector_magnitude(raw_vec_b), 6)
        metrics["unnormalized_dot_product"] = round(
            dot_product(raw_vec_a, raw_vec_b), 6
        )
        metrics["unnormalized_euclidean_distance"] = round(
            euclidean_distance(raw_vec_a, raw_vec_b), 6
        )
    return metrics

