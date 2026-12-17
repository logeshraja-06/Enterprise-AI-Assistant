"""Lifecycle-aware Sparse BM25 index manager bound strictly to active SQLite chunks."""

from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional

from ai.retrieval.filters import record_matches_filters, validate_filters
from ai.retrieval.sparse.bm25 import BM25Config, BM25Scorer
from ai.retrieval.sparse.storage import SparseIndexStorage, compute_corpus_fingerprint
from ai.retrieval.sparse.tokenizer import tokenize_lexical


class SparseIndexManager:
    """Builds, persists, invalidates & queries Okapi BM25 over active SQLite policy chunks."""

    def __init__(
        self,
        db_path: Path,
        sparse_dir: Optional[Path] = None,
        config: Optional[BM25Config] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.sparse_dir = Path(sparse_dir) if sparse_dir else self.db_path.parent.parent / "vector_db" / "sparse"
        self.storage = SparseIndexStorage(self.sparse_dir / "bm25_index.json")
        self.config = (config or BM25Config()).validate()

    def _load_active_chunks(self) -> List[Dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with sqlite3.connect(str(self.db_path), timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT dc.chunk_id, dc.document_id, dc.policy_id, dc.policy_title,
                       dc.policy_version, d.category, dc.section_heading,
                       dc.source_page_numbers_json, dc.chunk_index, dc.chunk_text,
                       dc.chunk_content_hash
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.document_id
                WHERE dc.is_active = 1 AND dc.is_stale = 0
                ORDER BY dc.policy_id ASC, dc.chunk_index ASC
                """
            ).fetchall()
            records: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["source_page_numbers"] = json.loads(d.pop("source_page_numbers_json") or "[]")
                records.append(d)
            return records

    def get_corpus_fingerprint(self) -> str:
        records = self._load_active_chunks()
        return compute_corpus_fingerprint(records, asdict(self.config))

    def ensure_index(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Load valid sparse index or atomically rebuild whenever SQLite chunks change."""
        t0 = time.perf_counter()
        records = self._load_active_chunks()
        fp = compute_corpus_fingerprint(records, asdict(self.config))

        scorer = BM25Scorer(config=self.config)
        loaded_from_disk = False

        if not force_rebuild:
            cached = self.storage.load_if_valid(fp)
            if cached and cached.get("corpus_size") == len(records):
                scorer.load_precomputed(records, cached)
                loaded_from_disk = True

        if not loaded_from_disk:
            scorer.fit(records)
            size_bytes = self.storage.save_atomic(fp, scorer.to_serializable())
        else:
            size_bytes = self.storage.index_path.stat().st_size if self.storage.index_path.exists() else 0

        return {
            "scorer": scorer,
            "corpus_fingerprint": fp,
            "chunk_count": len(records),
            "vocab_size": len(scorer.idf),
            "avgdl": round(scorer.avgdl, 2),
            "loaded_from_disk": loaded_from_disk,
            "index_size_bytes": size_bytes,
            "load_or_build_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def get_status(self) -> Dict[str, Any]:
        info = self.ensure_index(force_rebuild=False)
        return {
            "sparse_engine": "okapi_bm25_manual",
            "k1": self.config.k1,
            "b": self.config.b,
            "indexed_chunks": info["chunk_count"],
            "vocabulary_terms": info["vocab_size"],
            "avg_doc_length_tokens": info["avgdl"],
            "corpus_fingerprint": info["corpus_fingerprint"],
            "index_size_bytes": info["index_size_bytes"],
            "loaded_from_disk": info["loaded_from_disk"],
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return {"query": "", "query_tokens": [], "results": [], "latency_ms": 0.0, "corpus_fingerprint": ""}

        cleaned_filters = validate_filters(filters)
        t0 = time.perf_counter()
        idx_info = self.ensure_index(force_rebuild=False)
        scorer: BM25Scorer = idx_info["scorer"]

        eligible_indices: Optional[List[int]] = None
        if cleaned_filters:
            eligible_indices = [
                i for i, rec in enumerate(scorer.documents)
                if record_matches_filters(rec, cleaned_filters)
            ]

        hits = scorer.search(cleaned_query, top_k=top_k, candidate_indices=eligible_indices)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        formatted: List[Dict[str, Any]] = []
        for hit in hits:
            rec = hit["record"]
            formatted.append(
                {
                    "rank": hit["rank"],
                    "chunk_id": rec["chunk_id"],
                    "document_id": rec["document_id"],
                    "policy_id": rec.get("policy_id"),
                    "policy_title": rec.get("policy_title"),
                    "policy_version": rec.get("policy_version"),
                    "category": rec.get("category"),
                    "section_heading": rec.get("section_heading"),
                    "source_page_numbers": list(rec.get("source_page_numbers") or []),
                    "chunk_index": int(rec.get("chunk_index", 0)),
                    "chunk_text": rec["chunk_text"],
                    "chunk_content_hash": rec["chunk_content_hash"],
                    "bm25_score": hit["bm25_score"],
                    "score_breakdown": hit["score_breakdown"],
                    "validated_against_sqlite": True,
                }
            )

        return {
            "query": cleaned_query,
            "query_tokens": tokenize_lexical(cleaned_query),
            "filters_applied": cleaned_filters,
            "total_indexed_chunks": idx_info["chunk_count"],
            "corpus_fingerprint": idx_info["corpus_fingerprint"],
            "bm25_params": {"k1": self.config.k1, "b": self.config.b},
            "results": formatted,
            "latency_ms": round(elapsed_ms, 2),
        }

