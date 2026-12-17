"""Numerical and structural embedding quality validation (Phase 4)."""

from typing import Any, Dict, List
import numpy as np

from ai.embeddings.config import EXPECTED_EMBEDDING_DIM
from ai.embeddings.models import EmbeddingQualityReport
from ai.embeddings.normalization import compute_vector_norms


def validate_embedding_matrix(
    vectors: np.ndarray,
    expected_count: int,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
    normalized: bool = True,
    oversized_input_count: int = 0,
    norm_tolerance: float = 1e-3,
) -> EmbeddingQualityReport:
    """
    Validate generated embeddings for shape, float32 dtype, finiteness,
    non-zero vectors, and L2 normalization tolerance.

    Note: Passing numerical checks verifies vector integrity only;
    it does NOT prove semantic retrieval accuracy.
    """
    arr = np.asarray(vectors)
    warnings: List[str] = []
    checks: List[Dict[str, Any]] = []

    if arr.ndim != 2:
        return EmbeddingQualityReport(
            passed=False,
            total_vectors=0,
            expected_dimension=expected_dim,
            actual_dimension=0,
            dtype=str(arr.dtype),
            nan_count=0,
            inf_count=0,
            zero_vector_count=0,
            min_norm=0.0,
            max_norm=0.0,
            mean_norm=0.0,
            norm_tolerance_violations=0,
            oversized_input_count=oversized_input_count,
            checks=[
                {
                    "name": "matrix_rank",
                    "passed": False,
                    "message": f"Expected 2D matrix, got shape {arr.shape}.",
                }
            ],
            warnings=[f"Expected 2D vector array, got {arr.ndim}D."],
        )

    n_rows, dim = arr.shape
    count_ok = n_rows == expected_count
    dim_ok = dim == expected_dim
    dtype_ok = arr.dtype == np.float32
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    finite_ok = nan_count == 0 and inf_count == 0

    norms = compute_vector_norms(arr.astype(np.float32))
    zero_count = int(np.sum(norms <= 1e-8))
    min_norm = float(np.min(norms)) if n_rows > 0 else 0.0
    max_norm = float(np.max(norms)) if n_rows > 0 else 0.0
    mean_norm = float(np.mean(norms)) if n_rows > 0 else 0.0

    norm_violations = 0
    if normalized and n_rows > 0:
        norm_violations = int(np.sum(np.abs(norms - 1.0) > norm_tolerance))

    checks.extend(
        [
            {
                "name": "vector_count_match",
                "passed": count_ok,
                "message": f"Generated {n_rows}/{expected_count} expected vectors.",
            },
            {
                "name": "embedding_dimension",
                "passed": dim_ok,
                "message": f"Vector dimension is {dim} (expected {expected_dim}).",
            },
            {
                "name": "float32_dtype",
                "passed": dtype_ok,
                "message": f"Array dtype is {arr.dtype} (expected float32).",
            },
            {
                "name": "finite_values",
                "passed": finite_ok,
                "message": f"NaN count={nan_count}, Inf count={inf_count}.",
            },
            {
                "name": "nonzero_vectors",
                "passed": zero_count == 0,
                "message": f"Zero-norm vectors={zero_count}.",
            },
            {
                "name": "l2_normalization",
                "passed": (norm_violations == 0) if normalized else True,
                "message": (
                    f"L2 norm range [{min_norm:.6f}, {max_norm:.6f}], "
                    f"violations (> {norm_tolerance})={norm_violations}."
                ),
            },
            {
                "name": "sequence_limit_compliance",
                "passed": oversized_input_count == 0,
                "message": f"Oversized (>256 token) inputs={oversized_input_count}.",
            },
        ]
    )

    if not count_ok:
        warnings.append(f"Vector count mismatch: {n_rows} != {expected_count}.")
    if not dim_ok:
        warnings.append(f"Dimension mismatch: {dim} != {expected_dim}.")
    if not dtype_ok:
        warnings.append(f"Unexpected dtype {arr.dtype}; expected float32.")
    if not finite_ok:
        warnings.append(f"Non-finite values detected (nan={nan_count}, inf={inf_count}).")
    if zero_count > 0:
        warnings.append(f"{zero_count} zero-norm vector(s) detected.")
    if normalized and norm_violations > 0:
        warnings.append(f"{norm_violations} vector(s) failed L2 unit norm tolerance.")
    if oversized_input_count > 0:
        warnings.append(f"{oversized_input_count} chunk(s) exceeded max sequence limit.")

    passed = all(c["passed"] for c in checks)
    return EmbeddingQualityReport(
        passed=passed,
        total_vectors=n_rows,
        expected_dimension=expected_dim,
        actual_dimension=dim,
        dtype=str(arr.dtype),
        nan_count=nan_count,
        inf_count=inf_count,
        zero_vector_count=zero_count,
        min_norm=round(min_norm, 6),
        max_norm=round(max_norm, 6),
        mean_norm=round(mean_norm, 6),
        norm_tolerance_violations=norm_violations,
        oversized_input_count=oversized_input_count,
        checks=checks,
        warnings=warnings,
    )

