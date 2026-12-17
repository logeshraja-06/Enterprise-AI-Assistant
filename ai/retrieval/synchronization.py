"""Durable SQLite outbox synchronization between authoritative SQLite and ChromaDB."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional
import numpy as np

from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.filters import serialize_page_numbers


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VectorSynchronizationManager:
    """
    Tracks sync jobs in SQLite (`vector_sync_jobs`, `vector_index_registry`) and reconciles
    ChromaDB strictly against authoritative active SQLite embeddings.

    Note: SQLite and ChromaDB cannot share one atomic distributed transaction;
    instead, durable job state + idempotent hash reconciliation guarantee recovery.
    """

    def __init__(
        self,
        db_path: Path,
        collection_manager: ChromaCollectionManager,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.store = AuthoritativeSQLiteStore(self.db_path)
        self.collection_manager = collection_manager
        self.config = config or RetrievalConfig()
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
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_sync_jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    document_id TEXT,
                    collection_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    upserted_count INTEGER NOT NULL DEFAULT 0,
                    deleted_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_index_registry (
                    embedding_id TEXT PRIMARY KEY,
                    collection_name TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    chunk_content_hash TEXT NOT NULL,
                    embedding_input_hash TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    synced_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sync_jobs_status ON vector_sync_jobs(status, updated_at DESC);"
            )

    def enqueue_job(
        self,
        job_type: str,
        document_id: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> str:
        col_name = collection_name or self.config.collection_name()
        now = _utc_now()
        raw = f"{job_type}|{document_id or 'corpus'}|{col_name}|{now}|{time.perf_counter_ns()}"
        job_id = f"sync_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:14]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vector_sync_jobs (
                    job_id, job_type, document_id, collection_name, status,
                    attempts, upserted_count, deleted_count, skipped_count,
                    error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', 0, 0, 0, 0, NULL, ?, ?)
                """,
                (job_id, job_type, document_id, col_name, now, now),
            )
        return job_id

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vector_sync_jobs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_job_counts(self) -> Dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM vector_sync_jobs GROUP BY status"
            ).fetchall()
        counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0}
        for r in rows:
            counts[r["status"]] = int(r["cnt"])
        return counts

    def reconcile(
        self,
        job_id: Optional[str] = None,
        job_type: str = "reconcile",
        document_id: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
        collection_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Idempotently synchronize ChromaDB with all currently active, valid SQLite embeddings:
        - Deletes orphaned, stale, inactive, or deleted vectors from ChromaDB.
        - Upserts missing or hash-changed vectors in batches.
        - Updates durable SQLite sync job state & index registry.
        """
        cfg = config or self.config
        col_name = collection_name or cfg.collection_name()
        if job_id is None:
            job_id = self.enqueue_job(
                job_type=job_type, document_id=document_id, collection_name=col_name
            )

        started = time.perf_counter()
        with self._connect() as conn:
            conn.execute(
                "UPDATE vector_sync_jobs SET status = 'running', attempts = attempts + 1, error_message = NULL, updated_at = ? WHERE job_id = ?",
                (_utc_now(), job_id),
            )

        try:
            col = self.collection_manager.get_or_create_collection(
                collection_name=col_name, config=cfg
            )
            active_records = self.store.load_active_compatible_records(cfg)
            active_by_id = {r["embedding_id"]: r for r in active_records}

            existing_data = col.get(include=["metadatas"])
            existing_ids = list(existing_data.get("ids") or [])
            existing_metas = list(existing_data.get("metadatas") or [])
            chroma_map = {
                eid: (existing_metas[i] or {})
                for i, eid in enumerate(existing_ids)
            }

            # 1. Delete orphaned / stale / deleted vectors present in ChromaDB
            to_delete = [eid for eid in existing_ids if eid not in active_by_id]
            deleted_count = 0
            if to_delete:
                for i in range(0, len(to_delete), cfg.upsert_batch_size):
                    batch_del = to_delete[i : i + cfg.upsert_batch_size]
                    col.delete(ids=batch_del)
                    deleted_count += len(batch_del)

            # 2. Identify new or hash-changed vectors to upsert
            to_upsert: List[Dict[str, Any]] = []
            skipped_count = 0
            for eid, rec in active_by_id.items():
                vec = rec["vector"]
                if vec.shape != (cfg.embedding_dimension,) or not np.all(np.isfinite(vec)):
                    raise ValueError(
                        f"Invalid vector for embedding '{eid}': shape={vec.shape}"
                    )
                if cfg.normalization_method == "l2":
                    norm = float(np.linalg.norm(vec))
                    if abs(norm - 1.0) > 1e-2:
                        raise ValueError(
                            f"Expected L2-normalized vector for '{eid}', got norm={norm:.6f}"
                        )

                cur_meta = chroma_map.get(eid)
                if (
                    cur_meta is not None
                    and cur_meta.get("embedding_input_hash") == rec["embedding_input_hash"]
                    and cur_meta.get("chunk_content_hash") == rec["chunk_content_hash"]
                    and cur_meta.get("model_revision") == rec["model_revision"]
                    and cur_meta.get("input_format_version") == rec["input_format_version"]
                ):
                    skipped_count += 1
                    continue
                to_upsert.append(rec)

            upserted_count = 0
            bs = max(1, int(cfg.upsert_batch_size))
            for i in range(0, len(to_upsert), bs):
                batch = to_upsert[i : i + bs]
                ids_b = [r["embedding_id"] for r in batch]
                embs_b = [r["vector"].tolist() for r in batch]
                docs_b = [r["chunk_text"] for r in batch]
                metas_b = [
                    {
                        "embedding_id": r["embedding_id"],
                        "chunk_id": r["chunk_id"],
                        "document_id": r["document_id"],
                        "policy_id": r["policy_id"] or "",
                        "policy_title": r["policy_title"] or "",
                        "policy_version": r["policy_version"] or "",
                        "category": r["category"] or "",
                        "section_heading": r["section_heading"] or "",
                        "source_page_numbers": serialize_page_numbers(r["source_page_numbers"]),
                        "chunk_index": int(r["chunk_index"]),
                        "chunk_content_hash": r["chunk_content_hash"],
                        "embedding_input_hash": r["embedding_input_hash"],
                        "model_revision": r["model_revision"],
                        "embedding_dimension": int(r["embedding_dimension"]),
                        "input_format_version": r["input_format_version"],
                    }
                    for r in batch
                ]
                col.upsert(
                    ids=ids_b,
                    embeddings=embs_b,
                    metadatas=metas_b,
                    documents=docs_b,
                )
                upserted_count += len(batch)

            final_count = int(col.count())
            now = _utc_now()
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM vector_index_registry WHERE collection_name = ?",
                    (col_name,),
                )
                for rec in active_records:
                    conn.execute(
                        """
                        INSERT INTO vector_index_registry (
                            embedding_id, collection_name, chunk_id, document_id,
                            chunk_content_hash, embedding_input_hash, model_revision, synced_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec["embedding_id"],
                            col_name,
                            rec["chunk_id"],
                            rec["document_id"],
                            rec["chunk_content_hash"],
                            rec["embedding_input_hash"],
                            rec["model_revision"],
                            now,
                        ),
                    )
                conn.execute(
                    """
                    UPDATE vector_sync_jobs
                    SET status = 'completed',
                        upserted_count = ?,
                        deleted_count = ?,
                        skipped_count = ?,
                        error_message = NULL,
                        updated_at = ?,
                        completed_at = ?
                    WHERE job_id = ?
                    """,
                    (upserted_count, deleted_count, skipped_count, now, now, job_id),
                )
                # Mark any older pending/failed jobs superseded cleanly when full reconcile succeeds
                conn.execute(
                    """
                    UPDATE vector_sync_jobs
                    SET status = 'completed', updated_at = ?, completed_at = COALESCE(completed_at, ?)
                    WHERE collection_name = ? AND status = 'pending' AND job_id != ?
                    """,
                    (now, now, col_name, job_id),
                )

            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            return {
                "job_id": job_id,
                "status": "completed",
                "collection_name": col_name,
                "sqlite_eligible_count": len(active_records),
                "chroma_vector_count": final_count,
                "upserted_count": upserted_count,
                "deleted_count": deleted_count,
                "skipped_count": skipped_count,
                "in_sync": final_count == len(active_records),
                "sync_latency_ms": latency_ms,
            }
        except Exception as exc:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE vector_sync_jobs SET status = 'failed', error_message = ?, updated_at = ? WHERE job_id = ?",
                    (str(exc)[:500], _utc_now(), job_id),
                )
            raise

