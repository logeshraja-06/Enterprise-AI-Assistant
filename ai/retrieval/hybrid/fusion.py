"""Reciprocal Rank Fusion (RRF) combining incompatible dense cosine and sparse BM25 rankings cleanly."""

import time
from typing import Any, Dict, List, Optional, Tuple


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    fused_limit: Optional[int] = 15,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Combine ranked dense and sparse candidate lists using 1-based Reciprocal Rank Fusion:
      RRF(d) = dense_weight / (k + dense_rank(d)) + sparse_weight / (k + sparse_rank(d))
    Missing lists contribute 0. Deduplicates strictly by authoritative `chunk_id`.
    Does NOT add raw BM25 and cosine scores directly because their scales are incomparable.
    """
    if k < 1:
        raise ValueError(f"RRF k constant must be >= 1; got {k}.")
    if dense_weight < 0 or sparse_weight < 0 or (dense_weight == 0 and sparse_weight == 0):
        raise ValueError("RRF ranking weights must be non-negative with positive sum.")

    t0 = time.perf_counter()
    merged: Dict[str, Dict[str, Any]] = {}

    for pos, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        rank_1 = int(item.get("rank") or pos)
        if cid not in merged:
            merged[cid] = {**item}
        entry = merged[cid]
        # Keep earliest (best) dense rank if duplicate somehow slipped in
        if entry.get("dense_rank") is None or rank_1 < entry["dense_rank"]:
            entry["dense_rank"] = rank_1
            entry["cosine_similarity"] = item.get("cosine_similarity")

    for pos, item in enumerate(sparse_results, start=1):
        cid = item["chunk_id"]
        rank_1 = int(item.get("rank") or pos)
        if cid not in merged:
            merged[cid] = {**item}
        entry = merged[cid]
        if entry.get("sparse_rank") is None or rank_1 < entry["sparse_rank"]:
            entry["sparse_rank"] = rank_1
            entry["bm25_score"] = item.get("bm25_score")

    scored_entries: List[Dict[str, Any]] = []
    for cid, entry in merged.items():
        d_rank = entry.get("dense_rank")
        s_rank = entry.get("sparse_rank")
        d_contrib = (dense_weight / (k + d_rank)) if d_rank is not None else 0.0
        s_contrib = (sparse_weight / (k + s_rank)) if s_rank is not None else 0.0
        rrf_score = round(d_contrib + s_contrib, 8)
        best_single_rank = min(r for r in (d_rank, s_rank) if r is not None)
        entry["rrf_score"] = rrf_score
        entry["rrf_breakdown"] = {
            "k": k,
            "dense_weight": dense_weight,
            "sparse_weight": sparse_weight,
            "dense_contribution": round(d_contrib, 8),
            "sparse_contribution": round(s_contrib, 8),
        }
        entry["_sort_key"] = (
            -rrf_score,
            best_single_rank,
            -(float(entry.get("cosine_similarity") or -99.0)),
            -(float(entry.get("bm25_score") or -99.0)),
            cid,
        )
        scored_entries.append(entry)

    scored_entries.sort(key=lambda x: x.pop("_sort_key"))
    if fused_limit is not None:
        scored_entries = scored_entries[:fused_limit]

    for fused_rank, entry in enumerate(scored_entries, start=1):
        entry["rank"] = fused_rank
        entry["fused_rank"] = fused_rank

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diagnostics = {
        "rrf_k": k,
        "dense_candidates": len(dense_results),
        "sparse_candidates": len(sparse_results),
        "unique_merged": len(merged),
        "returned_fused": len(scored_entries),
        "fusion_latency_ms": round(elapsed_ms, 3),
    }
    return scored_entries, diagnostics

