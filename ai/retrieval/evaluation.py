"""Retrieval evaluation dataset annotation, IR metrics (Hit/P/R/MRR/nDCG), and chunking ablation."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any, Dict, List, Optional

from ai.chunking.models import ChunkConfig
from ai.chunking.pipeline import DocumentChunkingPipeline, _dispatch_strategy
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.tokenizer import MiniLMTokenizerManager
from ai.embeddings.config import EmbeddingConfig
from ai.embeddings.encoder import build_embedding_input, encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.ingestion.storage import DocumentStorageRepository
from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import ExactNumpySearcher
from ai.retrieval.filters import serialize_page_numbers
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.semantic_search import SemanticSearchPipeline

# Human-authored authoritative factual spans (never circularly derived from vector similarity)
ANSWERABLE_SPAN_SPECS: Dict[str, Dict[str, Any]] = {
    "EVAL-001": {
        "expected_policy_ids": ["POL-HR-001"],
        "supporting_source_spans": ["20 business days of Paid Time Off", "1.67 days per completed month"],
        "rationale": "Annual PTO allowance and monthly accrual rule in POL-HR-001 Section 2.",
    },
    "EVAL-002": {
        "expected_policy_ids": ["POL-HR-001"],
        "supporting_source_spans": ["5 unused PTO days", "March 31"],
        "rationale": "PTO carryover limit (5 days) and expiration deadline (March 31) in POL-HR-001 Section 2.",
    },
    "EVAL-003": {
        "expected_policy_ids": ["POL-HR-001"],
        "supporting_source_spans": ["3 consecutive business days"],
        "rationale": "Medical documentation rule for sick leave in POL-HR-001 Section 3.",
    },
    "EVAL-004": {
        "expected_policy_ids": ["POL-HR-001"],
        "supporting_source_spans": ["16 weeks", "6 weeks"],
        "rationale": "Primary and secondary caregiver parental leave durations in POL-HR-001 Section 4.",
    },
    "EVAL-005": {
        "expected_policy_ids": ["POL-HR-002"],
        "supporting_source_spans": ["9:00 AM to 6:00 PM", "10:00 AM to 4:00 PM"],
        "rationale": "Standard office and core collaboration hours in POL-HR-002 Section 2.",
    },
    "EVAL-006": {
        "expected_policy_ids": ["POL-HR-002"],
        "supporting_source_spans": ["9:30 AM", "job abandonment"],
        "rationale": "Unplanned absence notification SLA and no-call/no-show rule in POL-HR-002 Section 4.",
    },
    "EVAL-007": {
        "expected_policy_ids": ["POL-HR-002"],
        "supporting_source_spans": ["Nexora TimePortal"],
        "rationale": "Non-exempt weekly timesheet deadline in POL-HR-002 Section 5.",
    },
    "EVAL-008": {
        "expected_policy_ids": ["POL-SEC-001"],
        "supporting_source_spans": ["14 characters", "90-day"],
        "rationale": "Minimum passphrase length and non-rotation rule in POL-SEC-001 Section 2.",
    },
    "EVAL-009": {
        "expected_policy_ids": ["POL-SEC-001"],
        "supporting_source_spans": ["BitLocker", "FileVault"],
        "rationale": "Full-disk encryption and 5-minute screen lock rules in POL-SEC-001 Section 3.",
    },
    "EVAL-010": {
        "expected_policy_ids": ["POL-SEC-001"],
        "supporting_source_spans": ["Confidential", "Restricted", "public generative AI"],
        "rationale": "Data classification restrictions on external GenAI tools in POL-SEC-001 Section 4.",
    },
    "EVAL-011": {
        "expected_policy_ids": ["POL-SEC-001"],
        "supporting_source_spans": ["security@nexora-tech.example", "1 hour"],
        "rationale": "Security incident reporting SLA and mailbox in POL-SEC-001 Section 5.",
    },
    "EVAL-012": {
        "expected_policy_ids": ["POL-FIN-001"],
        "supporting_source_spans": ["SpendFlow", "30 calendar days", "60 calendar days"],
        "rationale": "Expense submission window and 60-day ineligibility rule in POL-FIN-001 Section 2.",
    },
    "EVAL-013": {
        "expected_policy_ids": ["POL-FIN-001"],
        "supporting_source_spans": ["Standard tier hotel", "Economy"],
        "rationale": "Hotel lodging caps and Economy/Premium Economy flight policy in POL-FIN-001 Section 3.",
    },
    "EVAL-014": {
        "expected_policy_ids": ["POL-HR-003"],
        "supporting_source_spans": ["2 days per week", "Tuesday and Wednesday"],
        "rationale": "Hybrid remote schedule and anchor days in POL-HR-003 Section 1.",
    },
    "EVAL-015": {
        "expected_policy_ids": ["POL-HR-003"],
        "supporting_source_spans": ["$750", "stipend"],
        "rationale": "Home office equipment stipend amount, tenure eligibility, and clawback in POL-HR-003 Section 4.",
    },
    "EVAL-016": {
        "expected_policy_ids": ["POL-HR-003"],
        "supporting_source_spans": ["15 business days", "Work From Anywhere"],
        "rationale": "Temporary out-of-state/international remote work cap in POL-HR-003 Section 5.",
    },
    "EVAL-017": {
        "expected_policy_ids": ["POL-HR-004"],
        "supporting_source_spans": ["7 calendar days", "14 calendar days"],
        "rationale": "New-hire Code of Conduct and InfoSec training deadlines in POL-HR-004 Section 3.",
    },
    "EVAL-018": {
        "expected_policy_ids": ["POL-HR-004"],
        "supporting_source_spans": ["90-calendar-day probation", "Day 30"],
        "rationale": "Probation length, check-in cadence, and post-probation unlocks in POL-HR-004 Section 4.",
    },
    "EVAL-019": {
        "expected_policy_ids": ["POL-HR-005"],
        "supporting_source_spans": ["bi-weekly", "April 1"],
        "rationale": "Payroll frequency and annual merit cycle date in POL-HR-005 Section 2.",
    },
    "EVAL-020": {
        "expected_policy_ids": ["POL-HR-005"],
        "supporting_source_spans": ["90%", "75%", "4% of base salary"],
        "rationale": "Employee/dependent health insurance split (Section 3) and 401k match (Section 4) in POL-HR-005.",
    },
    "EVAL-021": {
        "expected_policy_ids": ["POL-HR-005"],
        "supporting_source_spans": ["$2,500", "referral"],
        "rationale": "Referral bonus tranche schedule in POL-HR-005 Section 5.",
    },
    "EVAL-022": {
        "expected_policy_ids": ["POL-GOV-001"],
        "supporting_source_spans": ["5 business days", "equity"],
        "rationale": "Conflict of interest disclosure window in POL-GOV-001 Section 3.",
    },
    "EVAL-023": {
        "expected_policy_ids": ["POL-GOV-001"],
        "supporting_source_spans": ["gift card", "$75"],
        "rationale": "Strict ban on cash-equivalent gift cards regardless of amount in POL-GOV-001 Section 4.",
    },
    "EVAL-024": {
        "expected_policy_ids": ["POL-HR-001", "POL-HR-003", "POL-HR-004"],
        "supporting_source_spans": [
            "2 accrued PTO",
            "Regular hybrid WFH eligibility begins after successful completion",
            "Regular hybrid work-from-home eligibility",
        ],
        "rationale": "Multi-policy new-hire probation rules spanning PTO limit (POL-HR-001 Sec 2) and WFH restriction (POL-HR-003 Sec 2 / POL-HR-004 Sec 4).",
    },
}


def map_chunks_by_authoritative_spans(
    chunks: List[Dict[str, Any]],
    expected_policy_ids: List[str],
    spans: List[str],
    expected_section: Optional[str] = None,
) -> List[str]:
    """
    Deterministically map authoritative chunk IDs by policy ID + factual span presence
    (zero reliance on embedding similarity).
    """
    matched_ids: List[str] = []
    for ch in chunks:
        if ch.get("policy_id") not in expected_policy_ids:
            continue
        text_low = (ch.get("chunk_text") or "").lower()
        if any(sp.lower() in text_low for sp in spans):
            matched_ids.append(ch["chunk_id"])

    # Clean fallback strictly to source section text if spans split across chunk boundary
    if not matched_ids and expected_section:
        sec_clean = expected_section.split(".", 1)[-1].strip().lower()
        for ch in chunks:
            if ch.get("policy_id") in expected_policy_ids and (
                expected_section.lower() in (ch.get("section_heading") or "").lower()
                or sec_clean in (ch.get("chunk_text") or "").lower()
            ):
                matched_ids.append(ch["chunk_id"])
    return matched_ids


def build_and_persist_relevance_labels(
    eval_questions_path: Path,
    labels_output_path: Path,
    active_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate/refresh provisional ground-truth relevance JSON tied to active chunking config."""
    raw = json.loads(eval_questions_path.read_text(encoding="utf-8"))
    questions = raw.get("questions", [])
    chunk_cfg_sig = (
        f"{active_chunks[0].get('chunking_strategy')}:{active_chunks[0].get('chunking_version')}"
        if active_chunks
        else "unknown"
    )

    annotations: List[Dict[str, Any]] = []
    for q in questions:
        qid = q["id"]
        cat = q["category"]
        if cat == "answerable":
            spec = ANSWERABLE_SPAN_SPECS.get(qid, {})
            pids = spec.get("expected_policy_ids") or (
                [q["source_policy_id"]] if q.get("source_policy_id") else []
            )
            spans = spec.get("supporting_source_spans") or []
            rel_ids = map_chunks_by_authoritative_spans(
                active_chunks, pids, spans, q.get("source_section")
            )
            annotations.append(
                {
                    "question_id": qid,
                    "category": cat,
                    "question": q["question"],
                    "expected_policy_ids": pids,
                    "expected_source_sections": [q["source_section"]] if q.get("source_section") else [],
                    "relevant_chunk_ids": rel_ids,
                    "supporting_source_spans": spans,
                    "relevance_rationale": spec.get("rationale") or q.get("notes", ""),
                    "annotation_status": "provisional_human_review_required",
                }
            )
        else:
            annotations.append(
                {
                    "question_id": qid,
                    "category": cat,
                    "question": q["question"],
                    "expected_policy_ids": [q["source_policy_id"]] if q.get("source_policy_id") else [],
                    "expected_source_sections": [q["source_section"]] if q.get("source_section") else [],
                    "relevant_chunk_ids": [],
                    "supporting_source_spans": [],
                    "expected_behavior": q.get("expected_answer"),
                    "relevance_rationale": (
                        "Unanswerable: top-k vector search always returns a nearest neighbor; future RAG must abstain."
                        if cat == "unanswerable"
                        else "Ambiguous: retrieval should expose conditional branches for clarification."
                    ),
                    "annotation_status": "provisional_human_review_required",
                }
            )

    payload = {
        "schema_version": "1.0.0",
        "dataset_version": raw.get("dataset_version", "1.0.0"),
        "corpus_chunking_signature": chunk_cfg_sig,
        "corpus_chunk_count": len(active_chunks),
        "annotation_notice": (
            "PROVISIONAL RELEVANCE LABELS — Annotated independently via authoritative policy IDs "
            "and factual source spans (zero retrieval model feedback). Pending manual human audit."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "annotations": annotations,
    }
    labels_output_path.parent.mkdir(parents=True, exist_ok=True)
    labels_output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _ndcg_at_k(retrieved_ids: List[str], relevant_set: set, k: int) -> float:
    if not relevant_set or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_set:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 6) if idcg > 0 else 0.0


def evaluate_retrieval_over_corpus(
    labels_payload: Dict[str, Any],
    semantic_pipeline: SemanticSearchPipeline,
    exact_searcher: ExactNumpySearcher,
    ks: List[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """
    Evaluate ChromaDB retrieval + exact NumPy agreement across K in [1, 3, 5, 10]
    for answerable questions, and log unanswerable/ambiguous telemetry separately.
    """
    ks_sorted = sorted(set(int(k) for k in ks))
    max_k = max(ks_sorted)

    annotations = labels_payload.get("annotations", [])
    answerable = [a for a in annotations if a["category"] == "answerable"]
    unanswerable = [a for a in annotations if a["category"] == "unanswerable"]
    ambiguous = [a for a in annotations if a["category"] == "ambiguous"]

    per_question_answerable: List[Dict[str, Any]] = []
    emb_lats, vec_lats, e2e_lats = [], [], []
    mrr_list: List[float] = []
    exact_agree_at_5: List[float] = []

    agg_metrics = {
        k: {"hit": [], "precision": [], "recall": [], "ndcg": []} for k in ks_sorted
    }

    for item in answerable:
        qid = item["question_id"]
        rel_set = set(item["relevant_chunk_ids"])
        q_vec, q_meta = encode_search_query(
            item["question"], semantic_pipeline.model_manager, semantic_pipeline.config
        )
        c_res = semantic_pipeline.search_with_query_vector(q_vec, q_meta, top_k=max_k)
        e_res = exact_searcher.search_with_query_vector(q_vec, q_meta, top_k=max_k)

        c_ids = [r.chunk_id for r in c_res["results"]]
        e_ids = [r.chunk_id for r in e_res["results"]]

        emb_lats.append(c_res["query_embedding_latency_ms"])
        vec_lats.append(c_res["vector_search_latency_ms"])
        e2e_lats.append(c_res["end_to_end_latency_ms"])

        # Reciprocal rank over top max_k
        rr = 0.0
        first_rank = None
        for idx, cid in enumerate(c_ids, start=1):
            if cid in rel_set:
                first_rank = idx
                rr = 1.0 / idx
                break
        mrr_list.append(rr)

        overlap_5 = len(set(c_ids[:5]) & set(e_ids[:5])) / max(len(e_ids[:5]), 1)
        exact_agree_at_5.append(overlap_5)

        q_k_metrics: Dict[str, Any] = {}
        for k in ks_sorted:
            top_k_ids = c_ids[:k]
            hits = sum(1 for cid in top_k_ids if cid in rel_set)
            hit_flag = 1.0 if hits > 0 else 0.0
            prec = hits / k
            rec = hits / len(rel_set) if rel_set else 0.0
            ndcg = _ndcg_at_k(c_ids, rel_set, k)
            agg_metrics[k]["hit"].append(hit_flag)
            agg_metrics[k]["precision"].append(prec)
            agg_metrics[k]["recall"].append(rec)
            agg_metrics[k]["ndcg"].append(ndcg)
            q_k_metrics[f"k={k}"] = {
                "hit": bool(hit_flag),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "ndcg": round(ndcg, 4),
            }

        per_question_answerable.append(
            {
                "question_id": qid,
                "question": item["question"],
                "expected_policy_ids": item["expected_policy_ids"],
                "relevant_chunk_ids": item["relevant_chunk_ids"],
                "retrieved_top5": [
                    {
                        "rank": r.rank,
                        "chunk_id": r.chunk_id,
                        "policy_id": r.policy_id,
                        "section_heading": r.section_heading,
                        "cosine_similarity": r.cosine_similarity,
                        "is_relevant": r.chunk_id in rel_set,
                    }
                    for r in c_res["results"][:5]
                ],
                "first_relevant_rank": first_rank,
                "reciprocal_rank": round(rr, 4),
                "metrics_by_k": q_k_metrics,
                "exact_at_5_agreement": round(overlap_5, 4),
                "latency_ms": c_res["end_to_end_latency_ms"],
                "annotation_status": item["annotation_status"],
            }
        )

    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    def _p95(xs: List[float]) -> float:
        if not xs:
            return 0.0
        s = sorted(xs)
        return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 3)

    metrics_by_k = {}
    for k in ks_sorted:
        metrics_by_k[str(k)] = {
            "k": k,
            "hit_rate": _mean(agg_metrics[k]["hit"]),
            "precision": _mean(agg_metrics[k]["precision"]),
            "recall": _mean(agg_metrics[k]["recall"]),
            "ndcg": _mean(agg_metrics[k]["ndcg"]),
        }

    # Evaluate unanswerable & ambiguous telemetry (never scored as "correct answers")
    unanswerable_telemetry = []
    for item in unanswerable:
        res = semantic_pipeline.search(item["question"], top_k=3)
        top1 = res["results"][0] if res["results"] else None
        unanswerable_telemetry.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "top1_similarity": top1.cosine_similarity if top1 else 0.0,
                "top1_policy_id": top1.policy_id if top1 else None,
                "top1_section": top1.section_heading if top1 else None,
                "note": "Nearest neighbor returned by vector search; similarity != answerability.",
            }
        )

    ambiguous_telemetry = []
    for item in ambiguous:
        res = semantic_pipeline.search(item["question"], top_k=5)
        policies_seen = sorted({r.policy_id for r in res["results"] if r.policy_id})
        top1 = res["results"][0] if res["results"] else None
        ambiguous_telemetry.append(
            {
                "question_id": item["question_id"],
                "question": item["question"],
                "expected_policy_ids": item["expected_policy_ids"],
                "top1_similarity": top1.cosine_similarity if top1 else 0.0,
                "top1_policy_id": top1.policy_id if top1 else None,
                "distinct_policies_in_top5": policies_seen,
            }
        )

    return {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "total_questions": len(annotations),
            "answerable_count": len(answerable),
            "unanswerable_count": len(unanswerable),
            "ambiguous_count": len(ambiguous),
            "annotation_status": "provisional_human_review_required",
            "corpus_chunk_count": labels_payload.get("corpus_chunk_count"),
            "collection_name": semantic_pipeline.config.collection_name(),
        },
        "answerable_metrics": {
            "mrr": _mean(mrr_list),
            "exact_vs_chroma_top5_agreement": _mean(exact_agree_at_5),
            "by_k": metrics_by_k,
        },
        "latency_stats": {
            "query_embedding_median_ms": round(float(statistics.median(emb_lats)), 3) if emb_lats else 0.0,
            "vector_search_median_ms": round(float(statistics.median(vec_lats)), 3) if vec_lats else 0.0,
            "end_to_end_median_ms": round(float(statistics.median(e2e_lats)), 3) if e2e_lats else 0.0,
            "end_to_end_p95_ms": _p95(e2e_lats),
        },
        "failed_at_k1": [q for q in per_question_answerable if not q["metrics_by_k"]["k=1"]["hit"]],
        "failed_at_k5": [q for q in per_question_answerable if not q["metrics_by_k"]["k=5"]["hit"]],
        "per_question_answerable": per_question_answerable,
        "unanswerable_telemetry": unanswerable_telemetry,
        "ambiguous_telemetry": ambiguous_telemetry,
    }


def run_chunking_strategy_ablation(
    doc_repo: DocumentStorageRepository,
    tokenizer_service: MiniLMTokenizerManager,
    model_manager: MiniLMEmbeddingModelManager,
    eval_questions_path: Path,
) -> Dict[str, Any]:
    """
    Compare fixed_size, recursive, and structure_aware chunking (plus heading_plus_text
    vs text_only on structure_aware) inside completely isolated temporary Chroma collections.
    Does not touch production chunks or the production vector index.
    """
    qs = json.loads(eval_questions_path.read_text(encoding="utf-8"))["questions"]
    answerable_qs = [q for q in qs if q["category"] == "answerable"]
    docs, _ = doc_repo.list_documents(page=1, page_size=100)
    processed_docs = [d for d in docs if d["processing_status"] == "PROCESSED"]

    chunk_pipeline = DocumentChunkingPipeline(
        doc_repo=doc_repo, chunk_repo=None, tokenizer_manager=tokenizer_service
    )

    experiments = [
        ("fixed_size", "heading_plus_text"),
        ("recursive", "heading_plus_text"),
        ("structure_aware", "heading_plus_text"),
        ("structure_aware", "text_only"),
    ]

    comparison_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_client = ChromaClientManager(Path(tmp_dir) / "chroma")
        col_mgr = ChromaCollectionManager(tmp_client)

        for strategy, input_mode in experiments:
            cfg = ChunkConfig(
                strategy=strategy,
                chunk_size_tokens=200,
                chunk_overlap_tokens=30,
                min_chunk_tokens=40,
            )
            all_chunks_dicts: List[Dict[str, Any]] = []
            for doc in processed_docs:
                units = doc_repo.get_document_units(doc["document_id"])
                full_text, unit_spans = build_canonical_unit_spans(units)
                drafts = _dispatch_strategy(
                    full_text,
                    unit_spans,
                    cfg,
                    tokenizer_service,
                    doc.get("policy_id"),
                    doc.get("policy_title"),
                )
                recs = chunk_pipeline._build_chunk_records(
                    document_id=doc["document_id"],
                    policy_id=doc.get("policy_id"),
                    policy_title=doc.get("policy_title"),
                    policy_version=doc.get("policy_version"),
                    preprocessing_version=doc.get("preprocessing_version", "2.0.0"),
                    document_content_hash=doc["sha256"],
                    config=cfg,
                    drafts=drafts,
                )
                for r in recs:
                    all_chunks_dicts.append(
                        {
                            "chunk_id": r.chunk_id,
                            "document_id": r.document_id,
                            "policy_id": r.policy_id,
                            "policy_title": r.policy_title,
                            "section_heading": r.section_heading,
                            "contextual_heading": r.contextual_heading,
                            "chunk_text": r.chunk_text,
                            "token_count": r.token_count,
                            "source_page_numbers": r.source_page_numbers,
                        }
                    )

            texts_to_embed = [
                build_embedding_input(
                    c["chunk_text"], c.get("contextual_heading") or c.get("section_heading"), input_mode
                )
                for c in all_chunks_dicts
            ]
            t_emb0 = time.perf_counter()
            vecs, _ = encode_texts(
                model_manager, texts_to_embed, batch_size=16, normalize_embeddings=True
            )
            emb_ms = round((time.perf_counter() - t_emb0) * 1000, 3)

            ret_cfg = RetrievalConfig(chunking_strategy=strategy, input_mode=input_mode)
            col = col_mgr.get_or_create_collection(
                collection_name=f"ablation_{strategy}_{input_mode[:4]}",
                config=ret_cfg,
            )
            t_idx0 = time.perf_counter()
            col.upsert(
                ids=[c["chunk_id"] for c in all_chunks_dicts],
                embeddings=vecs.tolist(),
                documents=[c["chunk_text"] for c in all_chunks_dicts],
                metadatas=[
                    {
                        "chunk_id": c["chunk_id"],
                        "policy_id": c["policy_id"] or "",
                        "source_page_numbers": serialize_page_numbers(c["source_page_numbers"]),
                    }
                    for c in all_chunks_dicts
                ],
            )
            idx_ms = round((time.perf_counter() - t_idx0) * 1000, 3)

            chunk_token_map = {c["chunk_id"]: c["token_count"] for c in all_chunks_dicts}
            hit1, hit3, hit5, rec5, mrr, search_lats, ret_tokens = [], [], [], [], [], [], []
            for q in answerable_qs:
                spec = ANSWERABLE_SPAN_SPECS.get(q["id"], {})
                rel_ids = set(
                    map_chunks_by_authoritative_spans(
                        all_chunks_dicts,
                        spec.get("expected_policy_ids", [q.get("source_policy_id")]),
                        spec.get("supporting_source_spans", []),
                        q.get("source_section"),
                    )
                )
                qv, _ = encode_search_query(q["question"], model_manager, ret_cfg)
                ts = time.perf_counter()
                res = col.query(query_embeddings=[qv.tolist()], n_results=5, include=["distances"])
                search_lats.append((time.perf_counter() - ts) * 1000)

                top5_ids = list((res.get("ids") or [[]])[0])
                hit1.append(1.0 if any(cid in rel_ids for cid in top5_ids[:1]) else 0.0)
                hit3.append(1.0 if any(cid in rel_ids for cid in top5_ids[:3]) else 0.0)
                hit5.append(1.0 if any(cid in rel_ids for cid in top5_ids[:5]) else 0.0)
                rec5.append(
                    sum(1 for cid in top5_ids[:5] if cid in rel_ids) / len(rel_ids)
                    if rel_ids
                    else 0.0
                )
                rr = 0.0
                for rk, cid in enumerate(top5_ids, start=1):
                    if cid in rel_ids:
                        rr = 1.0 / rk
                        break
                mrr.append(rr)
                ret_tokens.append(sum(chunk_token_map.get(cid, 0) for cid in top5_ids[:5]) / max(len(top5_ids), 1))

            comparison_rows.append(
                {
                    "strategy": strategy,
                    "input_mode": input_mode,
                    "total_chunks": len(all_chunks_dicts),
                    "embedding_time_ms": emb_ms,
                    "indexing_time_ms": idx_ms,
                    "hit_rate_at_1": round(sum(hit1) / len(hit1), 4),
                    "hit_rate_at_3": round(sum(hit3) / len(hit3), 4),
                    "hit_rate_at_5": round(sum(hit5) / len(hit5), 4),
                    "recall_at_5": round(sum(rec5) / len(rec5), 4),
                    "mrr": round(sum(mrr) / len(mrr), 4),
                    "avg_retrieved_chunk_tokens": round(sum(ret_tokens) / len(ret_tokens), 1),
                    "search_median_ms": round(float(statistics.median(search_lats)), 3),
                }
            )

        tmp_client.reset_client()

    return {
        "corpus_documents": len(processed_docs),
        "answerable_questions": len(answerable_qs),
        "limitations_note": (
            "Evaluated over an 8-document synthetic corpus (24 answerable queries). "
            "Results inform initial defaults but do not generalize universally without larger domain benchmarks."
        ),
        "strategies": comparison_rows,
    }
