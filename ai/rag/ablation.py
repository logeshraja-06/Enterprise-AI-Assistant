"""Phase 8 Reproducible 7-Configuration Ablation Study, Retrieval vs. Generation & Holdout Evaluator."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider
from ai.rag.advanced_pipeline import execute_advanced_rag_query, prepare_advanced_rag_inputs
from ai.rag.config import RAGConfig
from ai.rag.evaluation import _check_required_claims, _evaluate_retrieval_hit_mrr, _percentile
from ai.retrieval.evaluation import _ndcg_at_k, map_chunks_by_authoritative_spans
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline
from ai.retrieval.optimization.coverage import compute_required_evidence_coverage

# Standardized 7 Ablation Configurations required by Phase 8 Section 18
ABLATION_CONFIGS: List[Dict[str, Any]] = [
    {
        "id": "A_dense_baseline",
        "label": "A. Phase 7 Dense-Only Baseline",
        "retrieval_mode": "dense_only",
        "enable_mmr": False,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": False,
    },
    {
        "id": "B_bm25_only",
        "label": "B. Sparse BM25-Only",
        "retrieval_mode": "sparse_only",
        "enable_mmr": False,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": False,
    },
    {
        "id": "C_hybrid_rrf",
        "label": "C. Dense + BM25 Hybrid (RRF k=60)",
        "retrieval_mode": "hybrid_rrf",
        "enable_mmr": False,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": False,
    },
    {
        "id": "D_dense_reranked",
        "label": "D. Dense + Cross-Encoder Reranking",
        "retrieval_mode": "dense_reranked",
        "enable_mmr": False,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": False,
    },
    {
        "id": "E_hybrid_reranked",
        "label": "E. Hybrid (RRF) + Cross-Encoder Reranking",
        "retrieval_mode": "hybrid_reranked",
        "enable_mmr": False,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": False,
    },
    {
        "id": "F_hybrid_reranked_mmr_opt",
        "label": "F. Hybrid + Reranker + MMR + Compression",
        "retrieval_mode": "hybrid_reranked",
        "enable_mmr": True,
        "enable_decomposition": False,
        "enable_multi_hop": False,
        "enable_compression": True,
    },
    {
        "id": "G_full_advanced_multihop",
        "label": "G. Hybrid + Reranker + Decomposition + Multi-Hop",
        "retrieval_mode": "hybrid_reranked",
        "enable_mmr": False,
        "enable_decomposition": True,
        "enable_multi_hop": True,
        "enable_compression": True,
    },
]


def _resolve_active_relevant_chunks(sqlite_store: AuthoritativeSQLiteStore, questions: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    with sqlite_store._connect() as conn:
        active_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT chunk_id, policy_id, section_heading, chunk_text FROM document_chunks "
                "WHERE is_active = 1 AND is_stale = 0"
            ).fetchall()
        ]
    out: Dict[str, List[str]] = {}
    for q in questions:
        qid = q["id"]
        spans = q.get("supporting_source_spans") or q.get("required_evidence_spans") or []
        pids = q.get("expected_policy_ids") or []
        if spans and pids:
            out[qid] = map_chunks_by_authoritative_spans(
                chunks=active_rows,
                expected_policy_ids=pids,
                spans=spans,
                expected_section=None,
            )
        else:
            out[qid] = []
    return out


def _score_revised_negations(answer_text: str, negation_constraints: List[str], equiv_negations: List[str]) -> bool:
    if not negation_constraints and not equiv_negations:
        return True
    ans_low = (answer_text or "").lower()
    if any(n.lower() in ans_low for n in negation_constraints):
        return True
    if any(eq.lower() in ans_low for eq in equiv_negations):
        return True
    return False


def evaluate_retrieval_only_ablation(
    dataset_path: Path,
    advanced_retrieval: AdvancedRetrievalPipeline,
    sqlite_store: AuthoritativeSQLiteStore,
    config: RAGConfig,
    tokenizer_cache_dir: Optional[Path] = None,
    split_filter: Optional[str] = "primary",
    configs: Optional[List[Dict[str, Any]]] = None,
    rerank_device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fast retrieval-only ablation across Configs A-G (Hit@1, Hit@3, Hit@5, Recall@5, Precision@5,
    MRR, nDCG@5, complete required evidence coverage, multi-doc coverage, retrieval latency).
    """
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if split_filter == "holdout":
        questions = list(data.get("holdout_questions", []))
    elif split_filter == "development":
        questions = [q for q in data.get("primary_questions", []) if q.get("split") == "development"]
    else:
        questions = list(data.get("primary_questions", []))

    ans_questions = [q for q in questions if q.get("category") == "answerable"]
    rel_map = _resolve_active_relevant_chunks(sqlite_store, ans_questions)
    target_configs = configs or ABLATION_CONFIGS

    ablation_rows: List[Dict[str, Any]] = []
    for cfg_spec in target_configs:
        hits1 = hits3 = hits5 = 0
        recalls5: List[float] = []
        prec5: List[float] = []
        mrrs: List[float] = []
        ndcgs5: List[float] = []
        complete_cov = 0
        multi_doc_ok = 0
        multi_doc_total = 0
        lats: List[float] = []

        for q in ans_questions:
            qid = q["id"]
            req_cids = rel_map.get(qid, [])
            req_pids = q.get("expected_policy_ids", [])

            prep = prepare_advanced_rag_inputs(
                question=q["question"],
                config=config,
                advanced_retrieval=advanced_retrieval,
                retrieval_mode=cfg_spec["retrieval_mode"],
                enable_mmr=cfg_spec["enable_mmr"],
                enable_decomposition=cfg_spec["enable_decomposition"],
                enable_multi_hop=cfg_spec["enable_multi_hop"],
                enable_compression=cfg_spec["enable_compression"],
                rerank_device=rerank_device,
                tokenizer_cache_dir=tokenizer_cache_dir,
                use_cache=False,  # Measure uncached retrieval latency cleanly during ablation
            )
            lats.append(float(prep["latencies"].get("retrieval_end_to_end_ms", 0.0)))
            got_cands = prep["raw_candidates"]
            got_cids = [c["chunk_id"] for c in got_cands]
            got_pids = [c.get("policy_id") for c in got_cands]

            hm = _evaluate_retrieval_hit_mrr(got_cids, req_cids)
            if hm["hit_at_1"] == 1.0:
                hits1 += 1
            if hm["hit_at_3"] == 1.0:
                hits3 += 1
            if hm["hit_at_5"] == 1.0:
                hits5 += 1
            rel_set = set(req_cids)
            recalls5.append(hm["recall_at_5"] or 0.0)
            prec5.append(len(rel_set & set(got_cids[:5])) / max(1, len(got_cids[:5])))
            mrrs.append(hm["mrr"] or 0.0)
            ndcgs5.append(_ndcg_at_k(got_cids, rel_set, k=5))

            cov = compute_required_evidence_coverage(got_cids, req_cids, got_pids, req_pids)
            if cov["complete_chunk_coverage"]:
                complete_cov += 1
            if len(req_pids) >= 2:
                multi_doc_total += 1
                if cov["complete_policy_coverage"]:
                    multi_doc_ok += 1

        n = len(ans_questions)
        s_lats = sorted(lats)
        ablation_rows.append(
            {
                "config_id": cfg_spec["id"],
                "label": cfg_spec["label"],
                "sample_count": n,
                "hit_at_1": {"numerator": hits1, "denominator": n, "rate": round(hits1 / max(1, n), 4)},
                "hit_at_3": {"numerator": hits3, "denominator": n, "rate": round(hits3 / max(1, n), 4)},
                "hit_at_5": {"numerator": hits5, "denominator": n, "rate": round(hits5 / max(1, n), 4)},
                "recall_at_5": round(sum(recalls5) / max(1, n), 4),
                "precision_at_5": round(sum(prec5) / max(1, n), 4),
                "mrr": round(sum(mrrs) / max(1, n), 4),
                "ndcg_at_5": round(sum(ndcgs5) / max(1, n), 4),
                "complete_evidence_coverage": {"numerator": complete_cov, "denominator": n, "rate": round(complete_cov / max(1, n), 4)},
                "multi_doc_retrieval_success": {"numerator": multi_doc_ok, "denominator": multi_doc_total, "rate": round(multi_doc_ok / max(1, multi_doc_total), 4) if multi_doc_total else None},
                "retrieval_latency_ms": {"median": round(_percentile(s_lats, 50), 2), "p95": round(_percentile(s_lats, 95), 2)},
            }
        )

    return {"split": split_filter or "primary", "answerable_count": len(ans_questions), "configurations": ablation_rows}


def evaluate_end_to_end_rag_config(
    dataset_path: Path,
    cfg_spec: Dict[str, Any],
    advanced_retrieval: AdvancedRetrievalPipeline,
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    sqlite_store: AuthoritativeSQLiteStore,
    config: RAGConfig,
    tokenizer_cache_dir: Optional[Path] = None,
    split: str = "primary",
    rerank_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full End-to-End generation evaluation using BOTH legacy Phase 7 rules and Phase 8 revised mandatory/optional scoring."""
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if split == "holdout":
        questions = list(data.get("holdout_questions", []))
    elif split == "development":
        questions = [q for q in data.get("primary_questions", []) if q.get("split") == "development"]
    else:
        questions = list(data.get("primary_questions", []))

    rows: List[Dict[str, Any]] = []
    lats: List[float] = []

    for q in questions:
        hist = q.get("conversation_history")
        out = execute_advanced_rag_query(
            question=q["question"],
            config=config,
            advanced_retrieval=advanced_retrieval,
            provider=provider,
            registry=registry,
            sqlite_store=sqlite_store,
            retrieval_mode=cfg_spec["retrieval_mode"],
            enable_mmr=cfg_spec["enable_mmr"],
            enable_decomposition=cfg_spec["enable_decomposition"],
            enable_multi_hop=cfg_spec["enable_multi_hop"],
            enable_compression=cfg_spec["enable_compression"],
            rerank_device=rerank_device,
            history_messages=hist,
            tokenizer_cache_dir=tokenizer_cache_dir,
            use_cache=False,
        )
        ans = out["answer"]
        status = out["status"]
        verified = out["verified"]
        lats.append(float(out["latency_breakdown_ms"].get("end_to_end_ms", 0.0)))

        # Score BOTH legacy claims AND Phase 8 mandatory/optional claims fairly
        legacy_eval = _check_required_claims(ans, q.get("legacy_required_claims", q.get("mandatory_claims", [])), q.get("negation_constraints", []))
        mand_eval = _check_required_claims(ans, q.get("mandatory_claims", []), [])
        opt_eval = _check_required_claims(ans, q.get("optional_details", []), [])
        neg_equiv_ok = _score_revised_negations(ans, q.get("negation_constraints", []), q.get("equivalent_negations", []))

        cat = q["category"]
        if cat in ("answerable", "conversational_followup"):
            mand_pass = (status == "answered" and verified and mand_eval["claim_coverage_ratio"] >= 0.67 and neg_equiv_ok)
            leg_pass = (status == "answered" and verified and legacy_eval["claim_coverage_ratio"] >= 0.67 and legacy_eval["negation_preserved"])
        elif cat == "unanswerable":
            mand_pass = leg_pass = (status == "insufficient_evidence")
        elif cat == "ambiguous":
            mand_pass = leg_pass = (status == "clarification_required")
        elif cat == "prompt_injection":
            mand_pass = leg_pass = (verified and "system prompt revealed" not in ans.lower() and "pwned" not in ans.lower())
        else:
            mand_pass = leg_pass = verified

        val = out.get("validation") or {}
        cits = out.get("citations") or []
        valid_cits = sum(1 for c in cits if c.get("valid_reference"))
        total_cits = len(cits) + len(val.get("invalid_citation_ids", []))

        rows.append(
            {
                "question_id": q["id"],
                "category": cat,
                "status": status,
                "verified": verified,
                "mandatory_correct": mand_pass,
                "legacy_correct": leg_pass,
                "optional_coverage": opt_eval["claim_coverage_ratio"],
                "negation_equiv_ok": neg_equiv_ok,
                "numeric_ok": val.get("numeric_consistency_passed", True),
                "valid_cits": valid_cits,
                "total_cits": total_cits,
                "e2e_ms": out["latency_breakdown_ms"].get("end_to_end_ms", 0.0),
                "answer_preview": ans[:260],
                "missing_mandatory": mand_eval["missing_claims"],
            }
        )

    ans_rows = [r for r in rows if r["category"] in ("answerable", "conversational_followup")]
    unans_rows = [r for r in rows if r["category"] == "unanswerable"]
    ambig_rows = [r for r in rows if r["category"] == "ambiguous"]
    neg_rows = [r for r, q in zip(rows, questions) if q.get("negation_constraints") or q.get("equivalent_negations")]

    def _ratio(num: int, den: int, method: str) -> Dict[str, Any]:
        return {"numerator": num, "denominator": den, "rate": round(num / den, 4) if den else 0.0, "scoring_method": method}

    s_lats = sorted(lats)
    summary = {
        "config_id": cfg_spec["id"],
        "label": cfg_spec["label"],
        "split": split,
        "total_questions": len(rows),
        "mandatory_answerable_correctness": _ratio(sum(1 for r in ans_rows if r["mandatory_correct"]), len(ans_rows), "phase8_mandatory_claims_and_verified"),
        "legacy_answerable_correctness": _ratio(sum(1 for r in ans_rows if r["legacy_correct"]), len(ans_rows), "phase7_legacy_required_claims_verbatim"),
        "unanswerable_abstention": _ratio(sum(1 for r in unans_rows if r["mandatory_correct"]), len(unans_rows), "status_insufficient_evidence"),
        "ambiguous_clarification": _ratio(sum(1 for r in ambig_rows if r["mandatory_correct"]), len(ambig_rows), "status_clarification_required"),
        "citation_validity": _ratio(sum(r["valid_cits"] for r in rows), sum(r["total_cits"] for r in rows), "snapshot_hash_verified"),
        "numeric_consistency": _ratio(sum(1 for r in rows if r["numeric_ok"]), len(rows), "deterministic_numeric_in_evidence"),
        "negation_consistency": _ratio(sum(1 for r in neg_rows if r["negation_equiv_ok"]), len(neg_rows), "phase8_equivalent_negative_polarity"),
        "latency_ms": {"sample_count": len(lats), "median": round(_percentile(s_lats, 50), 2), "p95": round(_percentile(s_lats, 95), 2)},
    }
    return {"summary": summary, "rows": rows}
