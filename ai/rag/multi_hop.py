"""Bounded Multi-Hop Retrieval (max 3 subqueries, max 2 sequential rounds, zero agent loops)."""

import re
import time
from typing import Any, Dict, List, Optional

from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline

CROSS_REF_POLICY_RE = re.compile(r"\((?:see|refer\s+to)?\s*(POL-[A-Z]{2,5}-\d{3})\)", re.IGNORECASE)


def execute_bounded_multi_hop(
    subqueries: List[str],
    retrieval_pipeline: AdvancedRetrievalPipeline,
    mode: str = "hybrid_reranked",
    top_k_per_hop: int = 4,
    final_top_k: int = 5,
    max_subqueries: int = 3,
    max_rounds: int = 2,
    filters: Optional[Dict[str, Any]] = None,
    enable_mmr: bool = False,
    mmr_lambda: float = 0.70,
    rerank_device: Optional[str] = None,
    timeout_seconds: float = 15.0,
) -> Dict[str, Any]:
    """
    Execute controlled multi-stage retrieval:
      Round 1: Retrieve for up to `max_subqueries` decomposed clauses cleanly (parallelizable on local store).
      Round 2 (optional, max 1 sequential hop): Follow explicit cross-referenced Policy IDs
               (e.g. `(see POL-HR-004)`) discovered inside Round 1 evidence that were not yet retrieved.
    Deduplicates by `chunk_id`, preserves per-subquery evidence attribution, and enforces strict bounds.
    """
    t0 = time.perf_counter()
    bounded_subs = [s.strip() for s in subqueries if s.strip()][:max(1, min(max_subqueries, 3))]
    if not bounded_subs:
        return {"candidates": [], "hop_rounds": [], "subquery_coverage": {}, "latency_ms": 0.0}

    merged_by_chunk: Dict[str, Dict[str, Any]] = {}
    hop_rounds: List[Dict[str, Any]] = []
    subquery_hits: Dict[str, List[str]] = {sq: [] for sq in bounded_subs}

    def _run_subquery(sq: str) -> Dict[str, Any]:
        return retrieval_pipeline.search(
            query=sq,
            mode=mode,
            top_k=top_k_per_hop,
            filters=filters,
            enable_mmr=False,  # Dedup & coverage merge first before final diversity/ranking
            rerank_device=rerank_device,
        )

    # Round 1 — Bounded deterministic execution (avoids Rust fast-tokenizer `Already borrowed` thread contention)
    r1_results: List[Dict[str, Any]] = []
    for sq in bounded_subs:
        if (time.perf_counter() - t0) >= timeout_seconds:
            break
        r1_results.append(_run_subquery(sq))

    for sq, res in zip(bounded_subs, r1_results):
        cids_for_sq: List[str] = []
        for cand in res.get("results", []):
            cid = cand["chunk_id"]
            cids_for_sq.append(cid)
            if cid not in merged_by_chunk:
                entry = {**cand}
                entry["matched_subqueries"] = [sq]
                entry["hop_round"] = 1
                merged_by_chunk[cid] = entry
            else:
                if sq not in merged_by_chunk[cid]["matched_subqueries"]:
                    merged_by_chunk[cid]["matched_subqueries"].append(sq)
                # Keep best rank / score seen across subqueries
                if cand.get("reranker_score") is not None and (
                    merged_by_chunk[cid].get("reranker_score") is None
                    or cand["reranker_score"] > merged_by_chunk[cid]["reranker_score"]
                ):
                    merged_by_chunk[cid]["reranker_score"] = cand["reranker_score"]
        subquery_hits[sq] = cids_for_sq

    hop_rounds.append(
        {
            "round": 1,
            "subqueries_executed": bounded_subs,
            "unique_chunks_collected": len(merged_by_chunk),
        }
    )

    # Round 2 — Bounded Sequential Cross-Reference Hop (only if time & max_rounds >= 2 permit)
    if max_rounds >= 2 and (time.perf_counter() - t0) < timeout_seconds and not filters:
        present_policies = {
            (c.get("policy_id") or "").upper() for c in merged_by_chunk.values() if c.get("policy_id")
        }
        discovered_cross_refs: List[str] = []
        for cand in list(merged_by_chunk.values())[:6]:
            for ref_pid in CROSS_REF_POLICY_RE.findall(cand.get("chunk_text", "")):
                up_ref = ref_pid.upper()
                if up_ref not in present_policies and up_ref not in discovered_cross_refs:
                    discovered_cross_refs.append(up_ref)

        if discovered_cross_refs:
            hop2_pids = discovered_cross_refs[:2]
            hop2_queries = [f"{pid} {bounded_subs[0][:120]}" for pid in hop2_pids]
            r2_added = 0
            for pid, hq in zip(hop2_pids, hop2_queries):
                if (time.perf_counter() - t0) >= timeout_seconds:
                    break
                h_res = retrieval_pipeline.search(
                    query=hq,
                    mode=mode,
                    top_k=2,
                    filters={"policy_id": pid},
                    enable_mmr=False,
                    rerank_device=rerank_device,
                )
                for cand in h_res.get("results", []):
                    cid = cand["chunk_id"]
                    if cid not in merged_by_chunk:
                        entry = {**cand}
                        entry["matched_subqueries"] = [f"hop2_crossref:{pid}"]
                        entry["hop_round"] = 2
                        merged_by_chunk[cid] = entry
                        r2_added += 1
            hop_rounds.append(
                {
                    "round": 2,
                    "cross_referenced_policies": hop2_pids,
                    "new_chunks_added": r2_added,
                }
            )

    # Round-robin / score-aware merge guaranteeing each subquery keeps its top evidence before filling up to final_top_k
    final_list: List[Dict[str, Any]] = []
    used_ids = set()

    for sq in bounded_subs:
        for cid in subquery_hits.get(sq, []):
            if cid not in used_ids and len(final_list) < final_top_k:
                final_list.append(merged_by_chunk[cid])
                used_ids.add(cid)
                break  # Guarantee >= 1 top chunk per subquery first!

    # Fill remaining slots cleanly by best reranker -> rrf -> cosine -> bm25 rank
    remaining_cands = [c for cid, c in merged_by_chunk.items() if cid not in used_ids]
    remaining_cands.sort(
        key=lambda c: (
            -(float(c["reranker_score"]) if c.get("reranker_score") is not None else -999.0),
            -(float(c["rrf_score"]) if c.get("rrf_score") is not None else -999.0),
            -(float(c.get("cosine_similarity") or -99.0)),
            -(float(c.get("bm25_score") or -99.0)),
            c["chunk_id"],
        )
    )
    for c in remaining_cands:
        if len(final_list) >= final_top_k:
            break
        final_list.append(c)
        used_ids.add(c["chunk_id"])

    if enable_mmr and len(final_list) > 1 and len(bounded_subs) == 1:
        # Preserve explicit multi-subquery selection untouched; MMR runs seamlessly on single-query multi-doc spread
        from ai.retrieval.optimization.diversity import select_with_mmr
        final_list, _ = select_with_mmr(final_list, top_k=final_top_k, lambda_mult=mmr_lambda)

    for rank, cand in enumerate(final_list, start=1):
        cand["rank"] = rank

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    subquery_coverage = {
        sq: sum(1 for c in final_list if sq in c.get("matched_subqueries", []))
        for sq in bounded_subs
    }
    return {
        "candidates": final_list,
        "total_unique_candidates": len(merged_by_chunk),
        "hop_rounds": hop_rounds,
        "subquery_coverage": subquery_coverage,
        "all_subqueries_covered": all(cnt >= 1 for cnt in subquery_coverage.values()),
        "latency_ms": round(elapsed_ms, 2),
    }

