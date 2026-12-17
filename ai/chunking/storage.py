"""SQLite chunk & chunk-run persistence with safe schema migration and lifecycle management."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from ai.chunking.models import ChunkConfig, ChunkRecord


class ChunkStorageRepository:
    """Extends the Phase 2 SQLite database with persistent chunk_runs and document_chunks."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Safely migrate/create Phase 3 tables without disturbing Phase 2 tables."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_runs (
                    run_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    chunk_size_tokens INTEGER NOT NULL,
                    chunk_overlap_tokens INTEGER NOT NULL,
                    min_chunk_tokens INTEGER NOT NULL,
                    max_encoded_sequence_length INTEGER NOT NULL,
                    chunking_version TEXT NOT NULL,
                    tokenizer_identifier TEXT NOT NULL,
                    tokenizer_revision TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    document_content_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    source_coverage_ratio REAL NOT NULL,
                    quality_passed INTEGER NOT NULL,
                    quality_report_json TEXT NOT NULL,
                    generation_time_ms REAL NOT NULL,
                    storage_time_ms REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    is_stale INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents (document_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    policy_id TEXT,
                    policy_title TEXT,
                    policy_version TEXT,
                    chunk_index INTEGER NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    chunking_version TEXT NOT NULL,
                    tokenizer_identifier TEXT NOT NULL,
                    tokenizer_revision TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    document_content_hash TEXT NOT NULL,
                    chunk_content_hash TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    contextual_heading TEXT,
                    section_heading TEXT,
                    source_unit_ids_json TEXT NOT NULL,
                    source_page_numbers_json TEXT NOT NULL,
                    source_character_offsets_json TEXT NOT NULL,
                    character_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    encoded_token_count INTEGER NOT NULL,
                    overlap_token_count INTEGER NOT NULL,
                    previous_chunk_id TEXT,
                    next_chunk_id TEXT,
                    quality_warnings_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    is_stale INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES chunk_runs (run_id) ON DELETE CASCADE,
                    FOREIGN KEY (document_id) REFERENCES documents (document_id) ON DELETE CASCADE,
                    UNIQUE (document_id, run_id, chunk_index)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_active ON document_chunks(document_id, is_active, chunk_index);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_strategy ON document_chunks(chunking_strategy, is_active);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_runs_doc ON chunk_runs(document_id, is_active);"
            )

    def _row_to_chunk_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "chunk_id": row["chunk_id"],
            "run_id": row["run_id"],
            "document_id": row["document_id"],
            "policy_id": row["policy_id"],
            "policy_title": row["policy_title"],
            "policy_version": row["policy_version"],
            "chunk_index": row["chunk_index"],
            "chunking_strategy": row["chunking_strategy"],
            "chunking_version": row["chunking_version"],
            "tokenizer_identifier": row["tokenizer_identifier"],
            "tokenizer_revision": row["tokenizer_revision"],
            "preprocessing_version": row["preprocessing_version"],
            "document_content_hash": row["document_content_hash"],
            "chunk_content_hash": row["chunk_content_hash"],
            "chunk_text": row["chunk_text"],
            "contextual_heading": row["contextual_heading"],
            "section_heading": row["section_heading"],
            "source_unit_ids": json.loads(row["source_unit_ids_json"]),
            "source_page_numbers": json.loads(row["source_page_numbers_json"]),
            "source_character_offsets": json.loads(row["source_character_offsets_json"]),
            "character_count": row["character_count"],
            "word_count": row["word_count"],
            "token_count": row["token_count"],
            "encoded_token_count": row["encoded_token_count"],
            "overlap_token_count": row["overlap_token_count"],
            "previous_chunk_id": row["previous_chunk_id"],
            "next_chunk_id": row["next_chunk_id"],
            "quality_warnings": json.loads(row["quality_warnings_json"]),
            "is_active": bool(row["is_active"]),
            "is_stale": bool(row["is_stale"]),
            "created_at": row["created_at"],
        }

    def get_matching_active_run(
        self,
        document_id: str,
        document_content_hash: str,
        config_hash: str,
        tokenizer_revision: str,
    ) -> Optional[Dict[str, Any]]:
        """Check if an identical active, non-stale chunk run already exists (idempotency)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM chunk_runs
                WHERE document_id = ?
                  AND document_content_hash = ?
                  AND config_hash = ?
                  AND tokenizer_revision = ?
                  AND is_active = 1
                  AND is_stale = 0
                LIMIT 1
                """,
                (document_id, document_content_hash, config_hash, tokenizer_revision),
            ).fetchone()
            if not row:
                return None
            return dict(row)

    def save_chunk_run(
        self,
        run_record: Dict[str, Any],
        chunks: List[ChunkRecord],
    ) -> None:
        """
        Transactionally deactivate prior runs/chunks for the document,
        remove any prior run with the same run_id if regenerating,
        and insert the new active chunk run + chunks.
        """
        with self._connect() as conn:
            doc_id = run_record["document_id"]
            # Deactivate previous active runs and chunks for this document
            conn.execute(
                "UPDATE chunk_runs SET is_active = 0 WHERE document_id = ? AND is_active = 1",
                (doc_id,),
            )
            conn.execute(
                "UPDATE document_chunks SET is_active = 0 WHERE document_id = ? AND is_active = 1",
                (doc_id,),
            )
            # Invalidate obsolete embeddings tied to this document's previous chunks
            existing_tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "chunk_embeddings" in existing_tables:
                conn.execute(
                    "UPDATE chunk_embeddings SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                    (doc_id,),
                )
            if "embedding_runs" in existing_tables and "chunk_embeddings" in existing_tables:
                conn.execute(
                    """
                    UPDATE embedding_runs SET is_active = 0, is_stale = 1
                    WHERE run_id IN (
                        SELECT DISTINCT run_id FROM chunk_embeddings WHERE document_id = ?
                    )
                    """,
                    (doc_id,),
                )
            # Clean out any matching run_id/chunk_ids if regenerating same deterministic run
            conn.execute(
                "DELETE FROM document_chunks WHERE run_id = ?",
                (run_record["run_id"],),
            )
            conn.execute(
                "DELETE FROM chunk_runs WHERE run_id = ?",
                (run_record["run_id"],),
            )
            chunk_ids = [c.chunk_id for c in chunks]
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                conn.execute(
                    f"DELETE FROM document_chunks WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )

            conn.execute(
                """
                INSERT INTO chunk_runs (
                    run_id, document_id, strategy, chunk_size_tokens,
                    chunk_overlap_tokens, min_chunk_tokens, max_encoded_sequence_length,
                    chunking_version, tokenizer_identifier, tokenizer_revision,
                    preprocessing_version, document_content_hash, config_hash,
                    total_chunks, source_coverage_ratio, quality_passed,
                    quality_report_json, generation_time_ms, storage_time_ms,
                    is_active, is_stale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                """,
                (
                    run_record["run_id"],
                    doc_id,
                    run_record["strategy"],
                    run_record["chunk_size_tokens"],
                    run_record["chunk_overlap_tokens"],
                    run_record["min_chunk_tokens"],
                    run_record["max_encoded_sequence_length"],
                    run_record["chunking_version"],
                    run_record["tokenizer_identifier"],
                    run_record["tokenizer_revision"],
                    run_record["preprocessing_version"],
                    run_record["document_content_hash"],
                    run_record["config_hash"],
                    run_record["total_chunks"],
                    run_record["source_coverage_ratio"],
                    1 if run_record["quality_passed"] else 0,
                    json.dumps(run_record["quality_report"]),
                    run_record["generation_time_ms"],
                    run_record["storage_time_ms"],
                    run_record["created_at"],
                ),
            )

            for c in chunks:
                conn.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, run_id, document_id, policy_id, policy_title,
                        policy_version, chunk_index, chunking_strategy, chunking_version,
                        tokenizer_identifier, tokenizer_revision, preprocessing_version,
                        document_content_hash, chunk_content_hash, chunk_text,
                        contextual_heading, section_heading, source_unit_ids_json,
                        source_page_numbers_json, source_character_offsets_json,
                        character_count, word_count, token_count, encoded_token_count,
                        overlap_token_count, previous_chunk_id, next_chunk_id,
                        quality_warnings_json, is_active, is_stale, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                    """,
                    (
                        c.chunk_id,
                        run_record["run_id"],
                        c.document_id,
                        c.policy_id,
                        c.policy_title,
                        c.policy_version,
                        c.chunk_index,
                        c.chunking_strategy,
                        c.chunking_version,
                        c.tokenizer_identifier,
                        c.tokenizer_revision,
                        c.preprocessing_version,
                        c.document_content_hash,
                        c.chunk_content_hash,
                        c.chunk_text,
                        c.contextual_heading,
                        c.section_heading,
                        json.dumps(c.source_unit_ids),
                        json.dumps(c.source_page_numbers),
                        json.dumps(c.source_character_offsets),
                        c.character_count,
                        c.word_count,
                        c.token_count,
                        c.encoded_token_count,
                        c.overlap_token_count,
                        c.previous_chunk_id,
                        c.next_chunk_id,
                        json.dumps(c.quality_warnings),
                        c.created_at,
                    ),
                )

    def invalidate_document_chunks(self, document_id: str) -> int:
        """Mark any chunks for a reprocessed/updated document inactive and stale."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE chunk_runs SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                (document_id,),
            )
            cur = conn.execute(
                "UPDATE document_chunks SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                (document_id,),
            )
            return int(cur.rowcount)

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            return self._row_to_chunk_dict(row) if row else None

    def list_chunks(
        self,
        page: int = 1,
        page_size: int = 20,
        document_id: Optional[str] = None,
        policy_id: Optional[str] = None,
        strategy: Optional[str] = None,
        active_only: bool = True,
        search: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        clauses: List[str] = []
        params: List[Any] = []

        if active_only:
            clauses.append("is_active = 1 AND is_stale = 0")
        if document_id:
            clauses.append("document_id = ?")
            params.append(document_id)
        if policy_id:
            clauses.append("UPPER(COALESCE(policy_id, '')) = ?")
            params.append(policy_id.upper())
        if strategy:
            clauses.append("chunking_strategy = ?")
            params.append(strategy)
        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                "(chunk_text LIKE ? OR COALESCE(section_heading, '') LIKE ? OR COALESCE(policy_id, '') LIKE ?)"
            )
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * page_size

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM document_chunks {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM document_chunks
                {where_sql}
                ORDER BY COALESCE(policy_id, document_id) ASC, chunk_index ASC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return [self._row_to_chunk_dict(r) for r in rows], int(total)

    def get_document_chunk_status(self, document_id: str) -> Dict[str, Any]:
        """Inspect active vs stale chunk status for a document."""
        with self._connect() as conn:
            active_run = conn.execute(
                """
                SELECT * FROM chunk_runs
                WHERE document_id = ? AND is_active = 1 AND is_stale = 0
                ORDER BY created_at DESC LIMIT 1
                """,
                (document_id,),
            ).fetchone()
            stale_count = conn.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE document_id = ? AND is_stale = 1",
                (document_id,),
            ).fetchone()[0]

        if active_run:
            return {
                "chunk_status": "CHUNKED",
                "active_run": dict(active_run),
                "stale_chunk_count": int(stale_count),
            }
        if stale_count > 0:
            return {
                "chunk_status": "STALE",
                "active_run": None,
                "stale_chunk_count": int(stale_count),
            }
        return {
            "chunk_status": "NOT_CHUNKED",
            "active_run": None,
            "stale_chunk_count": 0,
        }

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS active_chunks,
                    COUNT(DISTINCT document_id) AS chunked_documents,
                    COALESCE(MIN(token_count), 0) AS min_tokens,
                    COALESCE(MAX(token_count), 0) AS max_tokens,
                    COALESCE(AVG(token_count), 0.0) AS avg_tokens,
                    COALESCE(SUM(token_count), 0) AS total_tokens,
                    COALESCE(SUM(overlap_token_count), 0) AS overlap_tokens,
                    COALESCE(SUM(character_count), 0) AS total_characters
                FROM document_chunks
                WHERE is_active = 1 AND is_stale = 0
                """
            ).fetchone()

            stale_chunks = conn.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE is_stale = 1"
            ).fetchone()[0]

            strat_rows = conn.execute(
                """
                SELECT chunking_strategy, COUNT(*) AS cnt
                FROM document_chunks
                WHERE is_active = 1 AND is_stale = 0
                GROUP BY chunking_strategy
                """
            ).fetchall()

            cov_row = conn.execute(
                """
                SELECT COALESCE(AVG(source_coverage_ratio), 0.0) AS avg_cov
                FROM chunk_runs
                WHERE is_active = 1 AND is_stale = 0
                """
            ).fetchone()

            total_processed_docs = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE processing_status = 'PROCESSED'"
            ).fetchone()[0]

            last_run = conn.execute(
                """
                SELECT strategy, chunk_size_tokens, chunk_overlap_tokens,
                       min_chunk_tokens, max_encoded_sequence_length,
                       tokenizer_identifier, tokenizer_revision
                FROM chunk_runs
                WHERE is_active = 1 AND is_stale = 0
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchone()

        return {
            "total_processed_documents": int(total_processed_docs),
            "chunked_documents": int(agg["chunked_documents"]),
            "active_chunks": int(agg["active_chunks"]),
            "stale_chunks": int(stale_chunks),
            "min_tokens": int(agg["min_tokens"]),
            "max_tokens": int(agg["max_tokens"]),
            "avg_tokens": round(float(agg["avg_tokens"]), 2),
            "total_tokens": int(agg["total_tokens"]),
            "overlap_duplicated_tokens": int(agg["overlap_tokens"]),
            "total_characters": int(agg["total_characters"]),
            "average_source_coverage_ratio": round(float(cov_row["avg_cov"]), 4),
            "chunks_by_strategy": {r["chunking_strategy"]: r["cnt"] for r in strat_rows},
            "active_configuration": dict(last_run) if last_run else None,
        }

