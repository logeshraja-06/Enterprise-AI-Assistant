"""Evidence coverage and multi-policy completeness evaluation helpers."""

from typing import Any, Dict, List


def compute_required_evidence_coverage(
    retrieved_chunk_ids: List[str],
    required_chunk_ids: List[str],
    retrieved_policy_ids: List[str],
    required_policy_ids: List[str],
) -> Dict[str, Any]:
    """
    Measure whether ALL required chunks / policies appear in retrieved candidates
    (strictly distinguishes complete coverage = 1.0 vs partial hit).
    """
    req_c = set(required_chunk_ids)
    ret_c = set(retrieved_chunk_ids)
    req_p = {p.upper() for p in required_policy_ids if p}
    ret_p = {p.upper() for p in retrieved_policy_ids if p}

    chunk_cov = (len(req_c & ret_c) / len(req_c)) if req_c else 1.0
    policy_cov = (len(req_p & ret_p) / len(req_p)) if req_p else 1.0
    return {
        "chunk_coverage_ratio": round(chunk_cov, 4),
        "complete_chunk_coverage": req_c.issubset(ret_c) if req_c else True,
        "policy_coverage_ratio": round(policy_cov, 4),
        "complete_policy_coverage": req_p.issubset(ret_p) if req_p else True,
        "missing_chunk_ids": sorted(list(req_c - ret_c)),
        "missing_policy_ids": sorted(list(req_p - ret_p)),
    }

