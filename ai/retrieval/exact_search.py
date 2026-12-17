"""Authoritative SQLite corpus reader & brute-force NumPy exact nearest-neighbor search."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.storage import decode_vector_le_f32
from ai.retrieval.config import RetrievalConfig, validate_similarity_threshold, validate_top_k
from ai.retrieval.filters import record_matches_filters, validate_filters
from ai.retrieval.models import RetrievalCandidate
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.similarity import compute_pair_metrics


class AuthoritativeSQLiteStore:
    """Reads validated active embeddings joined with source chunk & document metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _has_required_tables(conn: sqlite3.Connection) -> bool:
        rows = conn.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name IN ('documents', 'document_chunks', 'chunk_embeddings')
            """
        ).fetchall()
        return len(rows) == 3

    def load_active_compatible_records(
        self,
        config: RetrievalConfig,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load active, non-stale embeddings compatible with `config`."""
        with self._connect() as conn:
            if not self._has_required_tables(conn):
                return []
            where = [
                "e.is_active = 1",
                "e.is_stale = 0",
                "c.is_active = 1",
                "c.is_stale = 0",
                "d.processing_status IN ('PROCESSED', 'OCR_REQUIRED')",
                "e.model_identifier = ?",
                "e.model_revision = ?",
                "e.embedding_dimension = ?",
                "e.normalization_method = ?",
                "e.input_format_version = ?",
                "e.input_mode = ?",
                "c.chunking_strategy = ?",
            ]
            params: List[Any] = [
                config.model_identifier,
                config.model_revision,
                int(config.embedding_dimension),
                config.normalization_method,
                config.input_format_version,
                config.input_mode,
                config.chunking_strategy,
            ]
            if document_id:
                where.append("e.document_id = ?")
                params.append(document_id)

            rows = conn.execute(
                f"""
                SELECT
                    e.embedding_id, e.chunk_id, e.document_id, e.policy_id,
                    e.model_identifier, e.model_revision, e.embedding_dimension,
                    e.embedding_vector, e.chunk_content_hash, e.embedding_input_hash,
                    e.input_format_version, e.normalization_method, e.vector_norm,
                    c.chunk_index, c.chunk_text, c.section_heading, c.source_page_numbers_json,
                    c.policy_title AS chunk_policy_title, c.policy_version AS chunk_policy_version,
                    d.policy_title AS doc_policy_title, d.policy_version AS doc_policy_version,
                    d.category AS doc_category
                FROM chunk_embeddings e
                JOIN document_chunks c ON e.chunk_id = c.chunk_id
                JOIN documents d ON e.document_id = d.document_id
                WHERE {' AND '.join(where)}
                ORDER BY COALESCE(e.policy_id, e.document_id) ASC, c.chunk_index ASC
                """,
                params,
            ).fetchall()

        records: List[Dict[str, Any]] = []
        for r in rows:
            vec = decode_vector_le_f32(r["embedding_vector"], int(r["embedding_dimension"]))
            if not np.all(np.isfinite(vec)):
                continue
            pages = json.loads(r["source_page_numbers_json"] or "[]")
            records.append(
                {
                    "embedding_id": r["embedding_id"],
                    "chunk_id": r["chunk_id"],
                    "document_id": r["document_id"],
                    "policy_id": r["policy_id"],
                    "policy_title": r["chunk_policy_title"] or r["doc_policy_title"],
                    "policy_version": r["chunk_policy_version"] or r["doc_policy_version"],
                    "category": r["doc_category"],
                    "section_heading": r["section_heading"],
                    "source_page_numbers": [int(p) for p in pages],
                    "chunk_index": int(r["chunk_index"]),
                    "chunk_text": r["chunk_text"],
                    "chunk_content_hash": r["chunk_content_hash"],
                    "embedding_input_hash": r["embedding_input_hash"],
                    "model_revision": r["model_revision"],
                    "input_format_version": r["input_format_version"],
                    "embedding_dimension": int(r["embedding_dimension"]),
                    "vector_norm": round(float(r["vector_norm"]), 6),
                    "vector": vec,
                }
            )
        return records

    def load_active_records_by_embedding_ids(
        self,
        embedding_ids: List[str],
        config: RetrievalConfig,
    ) -> Dict[str, Dict[str, Any]]:
        if not embedding_ids:
            return {}
        placeholders = ",".join("?" for _ in embedding_ids)
        with self._connect() as conn:
            if not self._has_required_tables(conn):
                return {}
            rows = conn.execute(
                f"""
                SELECT
                    e.embedding_id, e.chunk_id, e.document_id, e.policy_id,
                    e.model_revision, e.embedding_dimension, e.embedding_vector,
                    e.chunk_content_hash, e.embedding_input_hash, e.input_format_version,
                    e.vector_norm,
                    c.chunk_index, c.chunk_text, c.section_heading, c.source_page_numbers_json,
                    c.policy_title AS chunk_policy_title, c.policy_version AS chunk_policy_version,
                    d.policy_title AS doc_policy_title, d.policy_version AS doc_policy_version,
                    d.category AS doc_category
                FROM chunk_embeddings e
                JOIN document_chunks c ON e.chunk_id = c.chunk_id
                JOIN documents d ON e.document_id = d.document_id
                WHERE e.embedding_id IN ({placeholders})
                  AND e.is_active = 1 AND e.is_stale = 0
                  AND c.is_active = 1 AND c.is_stale = 0
                  AND e.model_revision = ?
                  AND e.embedding_dimension = ?
                """,
                [*embedding_ids, config.model_revision, int(config.embedding_dimension)],
            ).fetchall()

        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            vec = decode_vector_le_f32(r["embedding_vector"], int(r["embedding_dimension"]))
            pages = json.loads(r["source_page_numbers_json"] or "[]")
            out[r["embedding_id"]] = {
                "embedding_id": r["embedding_id"],
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "policy_id": r["policy_id"],
                "policy_title": r["chunk_policy_title"] or r["doc_policy_title"],
                "policy_version": r["chunk_policy_version"] or r["doc_policy_version"],
                "category": r["doc_category"],
                "section_heading": r["section_heading"],
                "source_page_numbers": [int(p) for p in pages],
                "chunk_index": int(r["chunk_index"]),
                "chunk_text": r["chunk_text"],
                "chunk_content_hash": r["chunk_content_hash"],
                "embedding_input_hash": r["embedding_input_hash"],
                "model_revision": r["model_revision"],
                "input_format_version": r["input_format_version"],
                "vector_norm": round(float(r["vector_norm"]), 6),
                "vector": vec,
            }
        return out


class ExactNumpySearcher:
    """
    Educational & correctness reference brute-force exact nearest-neighbor search.
    Computes cosine similarity against every eligible vector using NumPy.
    """

    def __init__(
        self,
        store: AuthoritativeSQLiteStore,
        model_manager: MiniLMEmbeddingModelManager,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.store = store
        self.model_manager = model_manager
        self.config = config or RetrievalConfig()

    def search_with_query_vector(
        self,
        query_vec: np.ndarray,
        query_meta: Dict[str, Any],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
        config: Optional[RetrievalConfig] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.config
        k = validate_top_k(top_k, max_top_k=cfg.max_top_k)
        thresh = validate_similarity_threshold(similarity_threshold)
        cleaned_filters = validate_filters(filters)

        t0 = time.perf_counter()
        all_records = self.store.load_active_compatible_records(cfg)
        eligible = [r for r in all_records if record_matches_filters(r, cleaned_filters)]

        scored: List[Tuple[float, str, Dict[str, Any], Tuple[float, float, float, float]]] = []
        if eligible:
            mat = np.vstack([r["vector"] for r in eligible]).astype(np.float64)
            q64 = np.asarray(query_vec, dtype=np.float64)
            q_norm = float(np.linalg.norm(q64))
            m_norms = np.linalg.norm(mat, axis=1)
            sims = (mat @ q64) / np.maximum(m_norms * max(q_norm, 1e-12), 1e-12)

            for idx, rec in enumerate(eligible):
                metrics = compute_pair_metrics(query_vec, rec["vector"])
                cos_sim = metrics[0]
                if thresh is not None and cos_sim < thresh:
                    continue
                scored.append((cos_sim, rec["embedding_id"], rec, metrics))

        # Deterministic sort: highest cosine similarity first, then embedding_id ascending
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = scored[:k]

        results: List[RetrievalCandidate] = []
        for rank_idx, (_, _, rec, metrics) in enumerate(selected, start=1):
            cos_sim, cos_dist, dp, l2 = metrics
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

        search_ms = round((time.perf_counter() - t0) * 1000, 3)
        return {
            "search_mode": "exact_numpy",
            "query": query_meta["normalized_query_text"],
            "query_token_count": query_meta["token_count"],
            "device_used": query_meta["device_used"],
            "top_k_requested": k,
            "result_count": len(results),
            "eligible_corpus_count": len(eligible),
            "filters_applied": cleaned_filters,
            "similarity_threshold": thresh,
            "query_embedding_latency_ms": query_meta["query_embedding_latency_ms"],
            "vector_search_latency_ms": search_ms,
            "end_to_end_latency_ms": round(
                query_meta["query_embedding_latency_ms"] + search_ms, 3
            ),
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

