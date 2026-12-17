"""Similarity, distance conversion, and ChromaDB vs. NumPy math validation."""

from typing import Tuple
import numpy as np


def l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr.copy()
    return (arr / norm).astype(np.float32)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, sim))


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine distance defined as `1 - cosine_similarity`, matching ChromaDB cosine space."""
    return float(1.0 - cosine_similarity(vec_a, vec_b))


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance back to cosine similarity cleanly."""
    sim = 1.0 - float(distance)
    return round(max(-1.0, min(1.0, sim)), 6)


def dot_product(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.dot(np.asarray(vec_a, dtype=np.float64), np.asarray(vec_b, dtype=np.float64)))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)))


def compute_pair_metrics(query_vec: np.ndarray, doc_vec: np.ndarray) -> Tuple[float, float, float, float]:
    """Return `(cosine_similarity, cosine_distance, dot_product, euclidean_distance)`."""
    cos_sim = cosine_similarity(query_vec, doc_vec)
    cos_dist = 1.0 - cos_sim
    dp = dot_product(query_vec, doc_vec)
    l2 = euclidean_distance(query_vec, doc_vec)
    return (
        round(cos_sim, 6),
        round(cos_dist, 6),
        round(dp, 6),
        round(l2, 6),
    )

