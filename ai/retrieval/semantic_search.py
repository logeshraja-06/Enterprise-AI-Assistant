"""ChromaDB Semantic Search Pipeline with SQLite authoritative resolution."""

import time
from typing import Any, Dict, List, Optional
import numpy as np

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.retrieval.config import RetrievalConfig, validate_similarity_threshold, validate_top_k
from ai.retrieval.filters import build_chroma_where_filter, validate_filters
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.models import RetrievalCandidate
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.similarity import compute_pair_metrics, cosine_distance_to_similarity


class IndexNotReadyError(Exception):
    """Raised cleanly when vector index is missing or empty."""

    def __init__(self, code: str, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class SemanticSearchPipeline:
    """
    User Query -> Validation -> MiniLM Query Embedding -> ChromaDB Cosine Search ->
    SQLite Authority Validation -> Distance/Similarity Verification -> Ranked Evidence.
    """

    def __init__(
        self,
        index_manager: VectorIndexManager,
        model_manager: MiniLMEmbeddingModelManager,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.index_manager = index_manager
        self.model_manager = model_manager
        self.config = config or index_manager.config

    def search_with_query_vector(
        self,
        query_vec: np.ndarray,
        query_meta: Dict[str, Any],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
        config: Optional[RetrievalConfig] = None,
        collection_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.config
        k = validate_top_k(top_k, max_top_k=cfg.max_top_k)
        thresh = validate_similarity_threshold(similarity_threshold)
        cleaned_filters = validate_filters(filters)
        where_clause = build_chroma_where_filter(cleaned_filters)

        col_name = collection_name or cfg.collection_name()
        col = self.index_manager.collection_manager.get_existing_collection(col_name)
        if col is None:
            raise IndexNotReadyError(
                "VECTOR_INDEX_NOT_INITIALIZED",
                f"ChromaDB collection '{col_name}' does not exist yet. Run index sync first.",
                503,
            )

        self.index_manager.collection_manager.validate_collection_compatibility(col, cfg)
        total_vectors = int(col.count())
        if total_vectors == 0:
            return {
                "search_mode": "chromadb_hnsw",
                "collection_name": col_name,
                "query": query_meta["normalized_query_text"],
                "query_token_count": query_meta["token_count"],
                "device_used": query_meta["device_used"],
                "top_k_requested": k,
                "result_count": 0,
                "collection_vector_count": 0,
                "unvalidated_stale_filtered": 0,
                "filters_applied": cleaned_filters,
                "similarity_threshold": thresh,
                "query_embedding_latency_ms": query_meta["query_embedding_latency_ms"],
                "vector_search_latency_ms": 0.0,
                "sqlite_resolution_latency_ms": 0.0,
                "end_to_end_latency_ms": query_meta["query_embedding_latency_ms"],
                "max_chroma_vs_numpy_score_diff": 0.0,
                "results": [],
            }

        # Over-fetch slightly if filtering or stale exclusion may drop candidates, capped at total_vectors
        n_fetch = min(total_vectors, max(k, min(total_vectors, k + 5)))
        if where_clause is not None:
            matching_meta = col.get(where=where_clause, include=[])
            matching_count = len(matching_meta.get("ids") or [])
            if matching_count == 0:
                return {
                    "search_mode": "chromadb_hnsw",
                    "collection_name": col_name,
                    "query": query_meta["normalized_query_text"],
                    "query_token_count": query_meta["token_count"],
                    "device_used": query_meta["device_used"],
                    "top_k_requested": k,
                    "result_count": 0,
                    "collection_vector_count": total_vectors,
                    "unvalidated_stale_filtered": 0,
                    "filters_applied": cleaned_filters,
                    "similarity_threshold": thresh,
                    "query_embedding_latency_ms": query_meta["query_embedding_latency_ms"],
                    "vector_search_latency_ms": 0.0,
                    "sqlite_resolution_latency_ms": 0.0,
                    "end_to_end_latency_ms": query_meta["query_embedding_latency_ms"],
                    "max_chroma_vs_numpy_score_diff": 0.0,
                    "results": [],
                }
            n_fetch = min(matching_count, max(k, min(matching_count, k + 5)))

        search_start = time.perf_counter()
        raw_res = col.query(
            query_embeddings=[query_vec.tolist()],
            n_results=n_fetch,
            where=where_clause,
            include=["distances", "metadatas"],
        )
        vector_search_ms = round((time.perf_counter() - search_start) * 1000, 3)

        cand_ids = list((raw_res.get("ids") or [[]])[0])
        cand_dists = list((raw_res.get("distances") or [[]])[0])

        res_start = time.perf_counter()
        auth_map = self.index_manager.sqlite_store.load_active_records_by_embedding_ids(
            cand_ids, cfg
        )
        sqlite_res_ms = round((time.perf_counter() - res_start) * 1000, 3)

        stale_rejected = 0
        max_score_diff = 0.0
        validated_items = []
        for idx, eid in enumerate(cand_ids):
            rec = auth_map.get(eid)
            if rec is None:
                stale_rejected += 1
                continue

            chroma_dist = float(cand_dists[idx])
            chroma_cos_sim = cosine_distance_to_similarity(chroma_dist)
            np_cos_sim, np_cos_dist, np_dp, np_l2 = compute_pair_metrics(
                query_vec, rec["vector"]
            )
            diff = abs(chroma_cos_sim - np_cos_sim)
            if diff > max_score_diff:
                max_score_diff = diff

            if thresh is not None and chroma_cos_sim < thresh:
                continue

            validated_items.append((chroma_cos_sim, eid, rec, round(chroma_dist, 6), np_dp, np_l2))

        validated_items.sort(key=lambda item: (-item[0], item[1]))
        top_items = validated_items[:k]

        results: List[RetrievalCandidate] = []
        for rank_idx, (cos_sim, _, rec, cos_dist, dp, l2) in enumerate(top_items, start=1):
            results.append(
                RetrievalCandidate(
                    rank=rank_idx,
                    embedding_id=rec["embedding_id"],
                    chunk_id=rec["chunk_id"],
                    document_id=rec["document_id"],
                    policy_id=rec["policy_id"],
                    policy_title=rec["policy_title"],
                    policy_version=rec["policy_version"],
                    category=rec["category"],
                    section_heading=rec["section_heading"],
                    source_page_numbers=rec["source_page_numbers"],
                    chunk_index=rec["chunk_index"],
                    chunk_text=rec["chunk_text"],
                    cosine_similarity=cos_sim,
                    cosine_distance=cos_dist,
                    dot_product=dp,
                    euclidean_distance=l2,
                    chunk_content_hash=rec["chunk_content_hash"],
                    embedding_input_hash=rec["embedding_input_hash"],
                    model_revision=rec["model_revision"],
                    input_format_version=rec["input_format_version"],
                    vector_norm=rec["vector_norm"],
                    validated_against_sqlite=True,
                )
            )

        total_ms = round(
            query_meta["query_embedding_latency_ms"] + vector_search_ms + sqlite_res_ms, 3
        )
        return {
            "search_mode": "chromadb_hnsw",
            "collection_name": col_name,
            "query": query_meta["normalized_query_text"],
            "query_token_count": query_meta["token_count"],
            "device_used": query_meta["device_used"],
            "top_k_requested": k,
            "result_count": len(results),
            "collection_vector_count": total_vectors,
            "unvalidated_stale_filtered": stale_rejected,
            "filters_applied": cleaned_filters,
            "similarity_threshold": thresh,
            "query_embedding_latency_ms": query_meta["query_embedding_latency_ms"],
            "vector_search_latency_ms": vector_search_ms,
            "sqlite_resolution_latency_ms": sqlite_res_ms,
            "end_to_end_latency_ms": total_ms,
            "max_chroma_vs_numpy_score_diff": round(max_score_diff, 7),
            "results": results,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.config
        q_vec, q_meta = encode_search_query(query, self.model_manager, cfg)
        return self.search_with_query_vector(
            query_vec=q_vec,
            query_meta=q_meta,
            top_k=top_k,
            filters=filters,
            similarity_threshold=similarity_threshold,
            config=cfg,
        )

