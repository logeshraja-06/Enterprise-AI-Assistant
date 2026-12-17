"""Maximal Marginal Relevance (MMR) diversity selection protecting policy exceptions & multi-doc spread."""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from ai.retrieval.sparse.tokenizer import tokenize_lexical

EXCEPTION_CUE_RE = re.compile(r"\b(?:exception|prohibited|unless|however|not\s+permitted|excluded|probation)\b", re.I)


def _normalize_scores(candidates: List[Dict[str, Any]], score_key: str) -> List[float]:
    raw = [float(c.get(score_key) if c.get(score_key) is not None else 0.0) for c in candidates]
    if not raw:
        return []
    lo, hi = min(raw), max(raw)
    if math.isclose(hi, lo, rel_tol=1e-9, abs_tol=1e-9):
        return [1.0 for _ in raw]
    return [(val - lo) / (hi - lo) for val in raw]


def _lexical_jaccard(tokens_a: set, tokens_b: set) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    return len(tokens_a & tokens_b) / union if union else 0.0


def select_with_mmr(
    candidates: List[Dict[str, Any]],
    top_k: int = 5,
    lambda_mult: float = 0.70,
    score_key: str = "reranker_score",
    protect_multi_policy: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Re-order / select `top_k` diverse candidates using Maximal Marginal Relevance:
      MMR(c) = lambda * rel(c) - (1 - lambda) * max_{s in S} similarity(c, s)
    Ensures distinct policies and explicit exception sections are not dropped strictly for high redundancy.
    """
    if not (0.0 <= lambda_mult <= 1.0):
        raise ValueError(f"MMR lambda_mult must be in [0.0, 1.0]; got {lambda_mult}.")
    if not candidates:
        return [], {"mmr_applied": False, "reason": "no_candidates"}

    # Fallback gracefully if primary score_key missing across candidates
    effective_key = score_key
    if all(c.get(effective_key) is None for c in candidates):
        for alt in ("rrf_score", "cosine_similarity", "bm25_score"):
            if any(c.get(alt) is not None for c in candidates):
                effective_key = alt
                break

    norm_rel = _normalize_scores(candidates, effective_key)
    token_sets = [set(tokenize_lexical(c.get("chunk_text", ""))) for c in candidates]
    selected_indices: List[int] = []
    remaining = list(range(len(candidates)))

    target_n = min(top_k, len(candidates))
    selection_trace: List[Dict[str, Any]] = []

    while remaining and len(selected_indices) < target_n:
        selected_policies = {candidates[i].get("policy_id") for i in selected_indices}
        best_idx = remaining[0]
        best_mmr = -1e9
        best_max_redundancy = 0.0

        for idx in remaining:
            rel = norm_rel[idx]
            max_sim = (
                max(_lexical_jaccard(token_sets[idx], token_sets[s]) for s in selected_indices)
                if selected_indices
                else 0.0
            )
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * max_sim

            # Small documented protection bonus for uncovered policy / explicit exception chunk when competitive
            cand_pol = candidates[idx].get("policy_id")
            if protect_multi_policy and cand_pol and cand_pol not in selected_policies:
                mmr_score += 0.05
            if EXCEPTION_CUE_RE.search(candidates[idx].get("chunk_text", "")) and rel >= 0.45:
                mmr_score += 0.03

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
                best_max_redundancy = max_sim

        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        cand = {**candidates[best_idx]}
        cand["mmr_rank"] = len(selected_indices)
        cand["rank"] = len(selected_indices)
        cand["mmr_score"] = round(best_mmr, 6)
        cand["mmr_max_redundancy"] = round(best_max_redundancy, 4)
        cand["selection_reason"] = (
            f"Selected at MMR rank #{len(selected_indices)} (rel={norm_rel[best_idx]:.3f}, max_sim={best_max_redundancy:.3f})"
        )
        selection_trace.append(cand)

    rejected = []
    for idx in remaining:
        cand = {**candidates[idx]}
        cand["rejection_reason"] = "mmr_redundant_or_below_cutoff"
        rejected.append(cand)

    return selection_trace, {
        "mmr_applied": True,
        "lambda_mult": lambda_mult,
        "score_key_used": effective_key,
        "selected_count": len(selection_trace),
        "rejected_count": len(rejected),
        "unique_policies_covered": len({c.get("policy_id") for c in selection_trace if c.get("policy_id")}),
        "rejected_candidates": rejected,
    }

