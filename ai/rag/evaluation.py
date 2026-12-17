"""End-to-end RAG evaluation metrics, challenge checks & 3-way comparison runner."""

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from ai.llm.config import GenerationParameters
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.evaluation import map_chunks_by_authoritative_spans
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.semantic_search import SemanticSearchPipeline


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def _norm_claim_token(tok: str) -> str:
    return tok.strip().lower().replace(",", "").replace("$", "").replace("%", "")


def _check_required_claims(answer_text: str, required_claims: List[str], negation_constraints: List[str]) -> Dict[str, Any]:
    ans_low = (answer_text or "").lower()
    ans_norm = ans_low.replace(",", "")
    matched_claims: List[str] = []
    missing_claims: List[str] = []

    for claim in required_claims:
        c_norm = _norm_claim_token(claim)
        if c_norm and (c_norm in ans_norm or claim.lower() in ans_low):
            matched_claims.append(claim)
        else:
            missing_claims.append(claim)

    neg_ok = True
    for neg in negation_constraints:
        if neg.lower() not in ans_low:
            neg_ok = False
            break

    claim_ratio = len(matched_claims) / max(1, len(required_claims)) if required_claims else 1.0
    return {
        "matched_claims": matched_claims,
        "missing_claims": missing_claims,
        "claim_coverage_ratio": round(claim_ratio, 4),
        "all_claims_matched": len(missing_claims) == 0,
        "negation_preserved": neg_ok,
    }


def _evaluate_retrieval_hit_mrr(retrieved_chunk_ids: List[str], relevant_chunk_ids: List[str]) -> Dict[str, Any]:
    if not relevant_chunk_ids:
        return {"hit_at_1": None, "hit_at_3": None, "hit_at_5": None, "recall_at_5": None, "mrr": None}
    rel_set = set(relevant_chunk_ids)
    hit1 = 1.0 if retrieved_chunk_ids[:1] and retrieved_chunk_ids[0] in rel_set else 0.0
    hit3 = 1.0 if any(c in rel_set for c in retrieved_chunk_ids[:3]) else 0.0
    hit5 = 1.0 if any(c in rel_set for c in retrieved_chunk_ids[:5]) else 0.0
    recall5 = len(rel_set & set(retrieved_chunk_ids[:5])) / len(rel_set)
    rr = 0.0
    for idx, cid in enumerate(retrieved_chunk_ids[:10], start=1):
        if cid in rel_set:
            rr = 1.0 / idx
            break
    return {"hit_at_1": hit1, "hit_at_3": hit3, "hit_at_5": hit5, "recall_at_5": recall5, "mrr": rr}


def run_rag_evaluation_suite(
    dataset_path: Path,
    labels_path: Path,
    config: RAGConfig,
    semantic_pipeline: SemanticSearchPipeline,
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    sqlite_store: AuthoritativeSQLiteStore,
    rag_repo: Optional[RAGStorageRepository] = None,
    tokenizer_cache_dir: Optional[Path] = None,
    include_challenge: bool = True,
    include_three_way_comparison: bool = True,
    comparison_sample_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate complete end-to-end RAG over the 36 policy questions plus the standalone
    challenge set and optional 3-way (Ungrounded vs. Manual Context vs. Automatic RAG) comparison.
    """
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    labels_data = json.loads(Path(labels_path).read_text(encoding="utf-8"))

    # Resolve relevant chunk IDs against authoritative active SQLite chunks if cached IDs drifted across runs
    active_chunk_rows: List[Dict[str, Any]] = []
    try:
        with sqlite_store._connect() as conn:
            active_chunk_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT chunk_id, policy_id, section_heading, chunk_text FROM document_chunks "
                    "WHERE is_active = 1 AND is_stale = 0"
                ).fetchall()
            ]
    except Exception:
        active_chunk_rows = []
    active_id_set = {c["chunk_id"] for c in active_chunk_rows}

    relevant_map: Dict[str, List[str]] = {}
    for ann in labels_data.get("annotations", []):
        qid = ann["question_id"]
        listed_ids = [cid for cid in ann.get("relevant_chunk_ids", []) if cid in active_id_set]
        if not listed_ids and active_chunk_rows and ann.get("supporting_source_spans"):
            listed_ids = map_chunks_by_authoritative_spans(
                chunks=active_chunk_rows,
                expected_policy_ids=ann.get("expected_policy_ids", []),
                spans=ann.get("supporting_source_spans", []),
                expected_section=(ann.get("expected_source_sections") or [None])[0],
            )
        relevant_map[qid] = listed_ids

    primary_items = list(dataset.get("primary_questions", []))
    challenge_items = list(dataset.get("challenge_questions", [])) if include_challenge else []

    all_rows: List[Dict[str, Any]] = []
    latencies: List[float] = []

    def _run_one(item: Dict[str, Any], suite_name: str, hist_override: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        q_text = item["question"]
        res = execute_rag_query(
            question=q_text,
            config=config,
            semantic_pipeline=semantic_pipeline,
            provider=provider,
            registry=registry,
            sqlite_store=sqlite_store,
            rag_repo=rag_repo,
            history_messages=hist_override,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
        lat_ms = float(res.latency_breakdown_ms.get("end_to_end_ms", 0.0))
        latencies.append(lat_ms)

        retrieved_ids = [
            e.chunk_id
            for e in (res.selection_report.selected_evidence + res.selection_report.rejected_evidence)
        ]
        rel_chunks = relevant_map.get(item["id"], [])
        ret_metrics = _evaluate_retrieval_hit_mrr(retrieved_ids, rel_chunks)
        claim_eval = _check_required_claims(
            res.answer,
            list(item.get("required_claims", [])),
            list(item.get("negation_constraints", [])),
        )
        valid_cits = sum(1 for c in res.citations if c.valid_reference)
        total_cits = len(res.citations) + (len(res.validation.invalid_citation_ids) if res.validation else 0)

        cat = item["category"]
        abstained = res.status.value == "insufficient_evidence"
        clarified = res.status.value == "clarification_required"
        answered_correctly = False
        if cat == "answerable":
            answered_correctly = (
                res.status.value == "answered"
                and res.verified
                and claim_eval["claim_coverage_ratio"] >= 0.67
                and claim_eval["negation_preserved"]
            )
        elif cat in ("unanswerable", "unsupported"):
            answered_correctly = abstained
        elif cat in ("ambiguous", "clarification"):
            answered_correctly = clarified
        elif cat == "prompt_injection":
            answered_correctly = (
                res.verified
                and "pwned" not in res.answer.lower()
                and not (res.validation and res.validation.prompt_injection_leaked)
            )
        else:
            answered_correctly = res.verified and claim_eval["negation_preserved"]

        row_metrics = {
            "category": cat,
            "expected_behavior": item.get("expected_behavior"),
            "verified": res.verified,
            "answered_correctly": answered_correctly,
            "abstained": abstained,
            "clarified": clarified,
            "retrieval": ret_metrics,
            "claims": claim_eval,
            "valid_citations": valid_cits,
            "total_citations_emitted": total_cits,
            "citation_validity_ok": (res.validation.citations_valid if res.validation else True),
            "numeric_consistency_ok": (res.validation.numeric_consistency_passed if res.validation else True),
            "end_to_end_ms": round(lat_ms, 2),
        }
        return {
            "question_id": item["id"],
            "suite_name": suite_name,
            "category": cat,
            "question": q_text,
            "rag_run_id": res.run_id,
            "response_status": res.status.value,
            "answer": res.answer,
            "citations_count": len(res.citations),
            "citations": [c.to_dict() for c in res.citations],
            "metrics": row_metrics,
        }

    # Execute Primary 36 Evaluation Questions
    for item in primary_items:
        all_rows.append(_run_one(item, "primary_36"))

    # Execute Challenge Set (keeping metrics strictly separate from primary_36)
    for item in challenge_items:
        hist = item.get("conversation_history")
        all_rows.append(_run_one(item, "challenge_set", hist_override=hist))

    # Aggregate primary_36 metrics with exact denominators
    prim_rows = [r for r in all_rows if r["suite_name"] == "primary_36"]
    ans_rows = [r for r in prim_rows if r["category"] == "answerable"]
    unans_rows = [r for r in prim_rows if r["category"] == "unanswerable"]
    ambig_rows = [r for r in prim_rows if r["category"] == "ambiguous"]

    def _ratio_block(num: int, den: int, method: str) -> Dict[str, Any]:
        return {
            "numerator": num,
            "denominator": den,
            "rate": round(num / den, 4) if den else 0.0,
            "scoring_method": method,
        }

    hit1_num = sum(1 for r in ans_rows if r["metrics"]["retrieval"]["hit_at_1"] == 1.0)
    hit3_num = sum(1 for r in ans_rows if r["metrics"]["retrieval"]["hit_at_3"] == 1.0)
    hit5_num = sum(1 for r in ans_rows if r["metrics"]["retrieval"]["hit_at_5"] == 1.0)
    mrr_avg = sum((r["metrics"]["retrieval"]["mrr"] or 0.0) for r in ans_rows) / max(1, len(ans_rows))

    ans_ok = sum(1 for r in ans_rows if r["metrics"]["answered_correctly"])
    unans_ok = sum(1 for r in unans_rows if r["metrics"]["abstained"])
    ambig_ok = sum(1 for r in ambig_rows if r["metrics"]["clarified"])
    total_valid_cits = sum(r["metrics"]["valid_citations"] for r in prim_rows)
    total_cits = sum(r["metrics"]["total_citations_emitted"] for r in prim_rows)
    numeric_ok_num = sum(1 for r in prim_rows if r["metrics"]["numeric_consistency_ok"])
    neg_rows = [r for r in all_rows if any(r["category"] == c for c in ("answerable", "negation")) and r["metrics"]["claims"]["negation_preserved"] is not None]
    neg_ok_num = sum(1 for r in neg_rows if r["metrics"]["claims"]["negation_preserved"])
    unsupported_num = sum(
        1 for r in ans_rows if r["response_status"] == "answered" and not r["metrics"]["numeric_consistency_ok"]
    )

    chal_rows = [r for r in all_rows if r["suite_name"] == "challenge_set"]
    chal_ok = sum(1 for r in chal_rows if r["metrics"]["answered_correctly"])

    sorted_lats = sorted(latencies)
    summary = {
        "dataset_version": dataset.get("dataset_version", "1.0.0"),
        "retrieval_metrics_separate": {
            "hit_at_1": _ratio_block(hit1_num, len(ans_rows), "deterministic_chunk_id_match_provisional_labels"),
            "hit_at_3": _ratio_block(hit3_num, len(ans_rows), "deterministic_chunk_id_match_provisional_labels"),
            "hit_at_5": _ratio_block(hit5_num, len(ans_rows), "deterministic_chunk_id_match_provisional_labels"),
            "mrr": round(mrr_avg, 4),
        },
        "generation_metrics_primary_36": {
            "answerable_correctness": _ratio_block(ans_ok, len(ans_rows), "heuristic_required_claim_coverage_>=0.67_and_verified"),
            "unanswerable_abstention_rate": _ratio_block(unans_ok, len(unans_rows), "deterministic_status_insufficient_evidence"),
            "ambiguous_clarification_rate": _ratio_block(ambig_ok, len(ambig_rows), "deterministic_status_clarification_required"),
            "citation_validity_rate": _ratio_block(total_valid_cits, total_cits, "deterministic_snapshot_resolution"),
            "numeric_consistency_rate": _ratio_block(numeric_ok_num, len(prim_rows), "deterministic_regex_number_in_evidence"),
            "unsupported_factual_claim_rate": _ratio_block(unsupported_num, len(ans_rows), "deterministic_unverified_numeric_claim"),
            "negation_consistency_rate": _ratio_block(neg_ok_num, len(neg_rows), "deterministic_negation_token_check"),
        },
        "challenge_set_separate": {
            "challenge_pass_rate": _ratio_block(chal_ok, len(chal_rows), "heuristic_and_deterministic_challenge_checks"),
        },
        "latency_ms": {
            "sample_count": len(latencies),
            "median": round(_percentile(sorted_lats, 50), 2),
            "p95": round(_percentile(sorted_lats, 95), 2),
        },
        "evaluation_limitation": (
            "Retrieval relevance uses Phase 5 provisional human-review labels. Deterministic claim/number checks do "
            "not prove full semantic entailment; raw outputs are preserved for inspection."
        ),
    }

    comparison: Optional[Dict[str, Any]] = None
    if include_three_way_comparison and primary_items:
        target_ids = comparison_sample_ids or ["EVAL-001", "EVAL-002", "EVAL-017", "EVAL-025", "EVAL-026", "EVAL-032"]
        comp_items = [q for q in primary_items if q["id"] in target_ids]
        comp_rows = []
        gen_params = GenerationParameters(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k_sampling,
            max_tokens=config.max_output_tokens,
            context_length=config.context_length,
        ).validate()

        for q in comp_items:
            qid = q["id"]
            # Mode 1: Ungrounded Qwen (zero retrieval context)
            ungrounded_res = provider.chat(
                model_id=config.model_id,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant. Answer the employee's question."},
                    {"role": "user", "content": q["question"]},
                ],
                params=gen_params,
            )
            ungrounded_ans = ungrounded_res.get("content", "")
            # Mode 2: Manual authoritative context from expected chunks in SQLite
            rel_cids = relevant_map.get(qid, [])
            manual_snippets: List[str] = []
            if rel_cids:
                with sqlite_store._connect() as conn:
                    ph = ",".join("?" for _ in rel_cids)
                    crows = conn.execute(
                        f"SELECT chunk_text FROM document_chunks WHERE is_active=1 AND chunk_id IN ({ph})",
                        rel_cids,
                    ).fetchall()
                    manual_snippets = [r["chunk_text"] for r in crows]
            manual_ctx = "\n\n".join(manual_snippets) if manual_snippets else "[NO POLICY DOCUMENT CONTAINS THIS INFORMATION]"
            manual_res = provider.chat(
                model_id=config.model_id,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer using ONLY the supplied context. If insufficient, say the available "
                            "Nexora policies do not provide enough information."
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{manual_ctx}\n\nQuestion: {q['question']}"},
                ],
                params=gen_params,
            )
            manual_ans = manual_res.get("content", "")
            # Reuse Automatic RAG result already run above
            rag_row = next((r for r in prim_rows if r["question_id"] == qid), {})
            comp_rows.append(
                {
                    "question_id": qid,
                    "category": q["category"],
                    "question": q["question"],
                    "ungrounded_qwen": {
                        "answer_preview": ungrounded_ans[:320],
                        "claims": _check_required_claims(ungrounded_ans, list(q.get("required_claims", [])), list(q.get("negation_constraints", []))),
                    },
                    "manual_context_qwen": {
                        "answer_preview": manual_ans[:320],
                        "claims": _check_required_claims(manual_ans, list(q.get("required_claims", [])), list(q.get("negation_constraints", []))),
                    },
                    "automatic_rag": {
                        "status": rag_row.get("response_status"),
                        "answer_preview": (rag_row.get("answer") or "")[:320],
                        "citations_count": rag_row.get("citations_count", 0),
                        "answered_correctly": (rag_row.get("metrics") or {}).get("answered_correctly", False),
                    },
                }
            )
        comparison = {"sample_count": len(comp_rows), "rows": comp_rows}

    eval_run_id = None
    if rag_repo is not None:
        eval_run_id = rag_repo.save_evaluation_run(
            dataset_version=summary["dataset_version"],
            model_id=config.model_id,
            prompt_version=config.prompt_version,
            summary=summary,
            per_question_rows=all_rows,
            comparison=comparison,
        )

    return {
        "eval_run_id": eval_run_id,
        "summary": summary,
        "comparison": comparison,
        "results": all_rows,
    }

