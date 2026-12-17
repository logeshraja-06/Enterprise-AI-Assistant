"""Unified Phase 8 Hybrid Retrieval Pipeline orchestrating Dense, Sparse BM25, RRF, Cross-Encoder & MMR."""

import time
from typing import Any, Dict, List, Optional, Tuple

from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.filters import validate_filters
from ai.retrieval.hybrid.fusion import reciprocal_rank_fusion
from ai.retrieval.optimization.cache import RetrievalCacheManager
from ai.retrieval.optimization.diversity import select_with_mmr
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.reranking.cross_encoder import CrossEncoderReranker
from ai.retrieval.semantic_search import SemanticSearchPipeline
from ai.retrieval.sparse.index import SparseIndexManager

RETRIEVAL_MODES = (
    "dense_only",
    "sparse_only",
    "hybrid_rrf",
    "dense_reranked",
    "hybrid_reranked",
)


def _cand_to_dict(c: Any) -> Dict[str, Any]:
    if isinstance(c, dict):
        return {**c}
    return {
        "rank": c.rank,
        "embedding_id": c.embedding_id,
        "chunk_id": c.chunk_id,
        "document_id": c.document_id,
        "policy_id": c.policy_id,
        "policy_title": c.policy_title,
        "policy_version": c.policy_version,
        "category": c.category,
        "section_heading": c.section_heading,
        "source_page_numbers": list(c.source_page_numbers or []),
        "chunk_index": int(c.chunk_index),
        "chunk_text": c.chunk_text,
        "cosine_similarity": float(c.cosine_similarity),
        "cosine_distance": float(c.cosine_distance),
        "dot_product": float(c.dot_product),
        "euclidean_distance": float(c.euclidean_distance),
        "chunk_content_hash": c.chunk_content_hash,
        "embedding_input_hash": c.embedding_input_hash,
        "model_revision": c.model_revision,
        "input_format_version": c.input_format_version,
        "vector_norm": c.vector_norm,
        "validated_against_sqlite": bool(c.validated_against_sqlite),
    }


class AdvancedRetrievalPipeline:
    """
    Supports configurable Phase 8 retrieval strategies without modifying Phase 5 SemanticSearchPipeline:
      dense_only | sparse_only | hybrid_rrf | dense_reranked | hybrid_reranked
    with optional RRF weighting, Cross-Encoder reranking, MMR diversity, and corpus-fingerprint caching.
    """

    def __init__(
        self,
        dense_pipeline: SemanticSearchPipeline,
        sparse_manager: SparseIndexManager,
        reranker: Optional[CrossEncoderReranker] = None,
        cache_manager: Optional[RetrievalCacheManager] = None,
    ) -> None:
        self.dense_pipeline = dense_pipeline
        self.sparse_manager = sparse_manager
        self.reranker = reranker
        self.cache_manager = cache_manager or RetrievalCacheManager()

    def search(
        self,
        query: str,
        mode: str = "hybrid_reranked",
        top_k: int = 5,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        fused_limit: int = 15,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        filters: Optional[Dict[str, Any]] = None,
        enable_mmr: bool = False,
        mmr_lambda: float = 0.70,
        rerank_device: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        mode_norm = (mode or "hybrid_reranked").lower()
        if mode_norm not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Choose from {RETRIEVAL_MODES}.")

        cleaned_query = " ".join((query or "").split()).strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")
        cleaned_filters = validate_filters(filters)

        t_start = time.perf_counter()
        corpus_fp = self.sparse_manager.get_corpus_fingerprint()
        if use_cache:
            self.cache_manager.sync_corpus_fingerprint(corpus_fp)

        model_rev = self.dense_pipeline.config.model_revision
        reranker_rev = self.reranker.config.revision if (self.reranker and self.reranker.model_manager) else "none"
        hybrid_cache_key = self.cache_manager.build_key(
            q=cleaned_query,
            mode=mode_norm,
            top_k=top_k,
            dense_k=dense_top_k,
            sparse_k=sparse_top_k,
            fused_limit=fused_limit,
            rrf_k=rrf_k,
            dw=dense_weight,
            sw=sparse_weight,
            filters=cleaned_filters,
            mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            rerank_dev=rerank_device or "default",
            corpus_fp=corpus_fp,
            model_rev=model_rev,
            rerank_rev=reranker_rev,
        )

        if use_cache:
            cached_payload = self.cache_manager.get("hybrid_results", hybrid_cache_key)
            if cached_payload is not None:
                out = {**cached_payload}
                out["cache_hit"] = True
                out["latency_breakdown_ms"] = {
                    **out.get("latency_breakdown_ms", {}),
                    "cache_lookup_end_to_end_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                }
                return out

        latencies: Dict[str, float] = {}
        dense_items: List[Dict[str, Any]] = []
        sparse_items: List[Dict[str, Any]] = []
        rrf_diag: Dict[str, Any] = {}
        rerank_diag: Dict[str, Any] = {}
        mmr_diag: Dict[str, Any] = {}

        # 1. Dense Retrieval
        if mode_norm in ("dense_only", "hybrid_rrf", "dense_reranked", "hybrid_reranked"):
            d_k = top_k if mode_norm == "dense_only" else max(top_k, dense_top_k)
            t_d = time.perf_counter()
            d_key = self.cache_manager.build_key(q=cleaned_query, k=d_k, filters=cleaned_filters, corpus_fp=corpus_fp, model_rev=model_rev)
            d_raw = self.cache_manager.get("dense_results", d_key) if use_cache else None
            if d_raw is None:
                d_raw = self.dense_pipeline.search(query=cleaned_query, top_k=d_k, filters=cleaned_filters or None)
                if use_cache:
                    self.cache_manager.put("dense_results", d_key, d_raw)
            dense_items = [_cand_to_dict(c) for c in d_raw.get("results", [])]
            for pos, it in enumerate(dense_items, start=1):
                it["dense_rank"] = int(it.get("rank") or pos)
            latencies["dense_ms"] = round((time.perf_counter() - t_d) * 1000.0, 2)

        # 2. Sparse BM25 Retrieval
        if mode_norm in ("sparse_only", "hybrid_rrf", "hybrid_reranked"):
            s_k = top_k if mode_norm == "sparse_only" else max(top_k, sparse_top_k)
            t_s = time.perf_counter()
            s_key = self.cache_manager.build_key(q=cleaned_query, k=s_k, filters=cleaned_filters, corpus_fp=corpus_fp)
            s_raw = self.cache_manager.get("sparse_results", s_key) if use_cache else None
            if s_raw is None:
                s_raw = self.sparse_manager.search(query=cleaned_query, top_k=s_k, filters=cleaned_filters or None)
                if use_cache:
                    self.cache_manager.put("sparse_results", s_key, s_raw)
            sparse_items = [{**c, "sparse_rank": int(c["rank"])} for c in s_raw.get("results", [])]
            latencies["sparse_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)

        # 3. Mode Routing & Fusion
        if mode_norm == "dense_only":
            candidates = dense_items[:top_k]
        elif mode_norm == "sparse_only":
            candidates = sparse_items[:top_k]
        elif mode_norm == "dense_reranked":
            candidates = dense_items[:fused_limit]
        else:
            candidates, rrf_diag = reciprocal_rank_fusion(
                dense_results=dense_items,
                sparse_results=sparse_items,
                k=rrf_k,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                fused_limit=fused_limit,
            )
            latencies["rrf_fusion_ms"] = rrf_diag.get("fusion_latency_ms", 0.0)

        # 4. Cross-Encoder Reranking (when mode includes reranking)
        score_key_for_mmr = "cosine_similarity" if mode_norm == "dense_only" else ("bm25_score" if mode_norm == "sparse_only" else "rrf_score")
        if mode_norm in ("dense_reranked", "hybrid_reranked"):
            if self.reranker is not None:
                candidates, rerank_diag = self.reranker.rerank(
                    query=cleaned_query,
                    candidates=candidates,
                    top_k=len(candidates) if enable_mmr else top_k,
                    candidate_limit=fused_limit,
                    device_override=rerank_device,
                )
                latencies["reranking_ms"] = rerank_diag.get("latency_ms", 0.0)
                if rerank_diag.get("rerank_applied"):
                    score_key_for_mmr = "reranker_score"
            else:
                rerank_diag = {"rerank_applied": False, "fallback_used": True, "fallback_reason": "reranker_not_configured"}
                candidates = candidates[:top_k]

        # 5. Optional MMR Diversity Selection
        if enable_mmr and len(candidates) > 1:
            t_m = time.perf_counter()
            candidates, mmr_diag = select_with_mmr(
                candidates=candidates,
                top_k=top_k,
                lambda_mult=mmr_lambda,
                score_key=score_key_for_mmr,
            )
            latencies["mmr_ms"] = round((time.perf_counter() - t_m) * 1000.0, 2)
        else:
            candidates = candidates[:top_k]

        for final_pos, c in enumerate(candidates, start=1):
            c["rank"] = final_pos
            c["final_rank"] = final_pos

        latencies["end_to_end_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        result = {
            "query": cleaned_query,
            "mode": mode_norm,
            "top_k": top_k,
            "filters": cleaned_filters,
            "corpus_fingerprint": corpus_fp,
            "cache_hit": False,
            "results": candidates,
            "dense_candidates_preview": dense_items[:10],
            "sparse_candidates_preview": sparse_items[:10],
            "fusion_diagnostics": rrf_diag,
            "reranking_diagnostics": rerank_diag,
            "mmr_diagnostics": mmr_diag,
            "latency_breakdown_ms": latencies,
            "score_semantics_note": "Cosine similarity, BM25, RRF, and Cross-Encoder scores aid candidate ranking; they do not establish factual truth.",
        }
        if use_cache:
            self.cache_manager.put("hybrid_results", hybrid_cache_key, result)
        return result

