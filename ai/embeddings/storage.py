"""
SQLite embedding registry & atomic binary float32 persistence (Phase 4).

- Does NOT implement ChromaDB, FAISS, or any vector database.
- Stores embedding metadata & little-endian float32 binary vectors (`<f4`)
  inside SQLite (`embedding_models`, `embedding_runs`, `chunk_embeddings`),
  paired with atomic `.npy` run matrices (loaded strictly with `allow_pickle=False`)
  and JSON manifests under `storage/embeddings/`.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np

from ai.embeddings.models import ChunkEmbeddingRecord


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.parent / f".{target_path.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_npy(target_path: Path, array: np.ndarray) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.parent / f".{target_path.name}.tmp.{uuid.uuid4().hex[:8]}.npy"
    try:
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(array, dtype="<f4"), allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def encode_vector_le_f32(vec: np.ndarray) -> bytes:
    """Serialize 1D array to little-endian float32 bytes."""
    return np.asarray(vec, dtype="<f4").tobytes()


def decode_vector_le_f32(blob: bytes, expected_dim: int) -> np.ndarray:
    """Deserialize little-endian float32 bytes and verify exact dimension."""
    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if arr.shape != (expected_dim,):
        raise ValueError(
            f"Corrupt vector blob: expected shape ({expected_dim},), got {arr.shape}."
        )
    return arr


class EmbeddingStorageRepository:
    """SQLite + atomic NumPy artifact repository for Phase 4 embeddings."""

    def __init__(self, db_path: Path, embeddings_dir: Path) -> None:
        self.db_path = db_path
        self.embeddings_dir = embeddings_dir
        self.runs_dir = embeddings_dir / "runs"
        self.manifests_dir = embeddings_dir / "manifests"

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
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
        """Safely create Phase 4 tables without disturbing Phase 1-3 data."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_models (
                    model_key TEXT PRIMARY KEY,
                    model_identifier TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    tokenizer_revision TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    effective_max_seq_length INTEGER NOT NULL,
                    total_parameters INTEGER NOT NULL,
                    pooling_mode TEXT NOT NULL,
                    license TEXT,
                    first_loaded_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_runs (
                    run_id TEXT PRIMARY KEY,
                    model_identifier TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    tokenizer_revision TEXT NOT NULL,
                    input_mode TEXT NOT NULL,
                    input_format_version TEXT NOT NULL,
                    normalization_method TEXT NOT NULL,
                    embedding_dtype TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    batch_size INTEGER NOT NULL,
                    inference_device TEXT NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    newly_encoded_chunks INTEGER NOT NULL,
                    reused_chunks INTEGER NOT NULL,
                    artifact_rel_path TEXT,
                    quality_passed INTEGER NOT NULL,
                    quality_report_json TEXT NOT NULL,
                    generation_latency_ms REAL NOT NULL,
                    storage_latency_ms REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    is_stale INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    policy_id TEXT,
                    model_identifier TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    tokenizer_revision TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    embedding_dtype TEXT NOT NULL,
                    embedding_vector BLOB NOT NULL,
                    embedding_input_hash TEXT NOT NULL,
                    chunk_content_hash TEXT NOT NULL,
                    input_format_version TEXT NOT NULL,
                    input_mode TEXT NOT NULL,
                    normalization_method TEXT NOT NULL,
                    vector_norm REAL NOT NULL,
                    encoded_token_count INTEGER NOT NULL,
                    inference_device TEXT NOT NULL,
                    inference_latency REAL NOT NULL,
                    embedding_version TEXT NOT NULL,
                    artifact_rel_path TEXT NOT NULL,
                    row_index INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    is_stale INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES embedding_runs (run_id) ON DELETE CASCADE,
                    FOREIGN KEY (chunk_id) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE,
                    FOREIGN KEY (document_id) REFERENCES documents (document_id) ON DELETE CASCADE,
                    UNIQUE (chunk_id, model_identifier, model_revision, embedding_input_hash, is_active)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_emb_active ON chunk_embeddings(is_active, is_stale, document_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_emb_chunk ON chunk_embeddings(chunk_id, is_active);"
            )

    def upsert_model_record(self, info: Dict[str, Any], timestamp: str) -> None:
        model_id = info["model_identifier"]
        rev = info.get("resolved_revision") or info["pinned_revision"]
        key = f"{model_id}@{rev}"
        arch = info.get("architecture_details") or {}
        pooling = "mean" if arch.get("pooling", {}).get("pooling_mode_mean_tokens", True) else "other"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO embedding_models (
                    model_key, model_identifier, model_revision, tokenizer_revision,
                    embedding_dimension, effective_max_seq_length, total_parameters,
                    pooling_mode, license, first_loaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    model_id,
                    rev,
                    rev,
                    int(info.get("embedding_dimension", 384)),
                    int(info.get("effective_max_seq_length", 256)),
                    int(info.get("total_parameters", 0)),
                    pooling,
                    info.get("license"),
                    timestamp,
                ),
            )

    def _row_to_embedding_dict(
        self, row: sqlite3.Row, include_vector_preview: bool = True, include_full_vector: bool = False
    ) -> Dict[str, Any]:
        vec = decode_vector_le_f32(row["embedding_vector"], int(row["embedding_dimension"]))
        out: Dict[str, Any] = {
            "embedding_id": row["embedding_id"],
            "run_id": row["run_id"],
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "policy_id": row["policy_id"],
            "model_identifier": row["model_identifier"],
            "model_revision": row["model_revision"],
            "tokenizer_revision": row["tokenizer_revision"],
            "embedding_dimension": int(row["embedding_dimension"]),
            "embedding_dtype": row["embedding_dtype"],
            "embedding_input_hash": row["embedding_input_hash"],
            "chunk_content_hash": row["chunk_content_hash"],
            "input_format_version": row["input_format_version"],
            "input_mode": row["input_mode"],
            "normalization_method": row["normalization_method"],
            "vector_norm": round(float(row["vector_norm"]), 6),
            "encoded_token_count": int(row["encoded_token_count"]),
            "inference_device": row["inference_device"],
            "inference_latency": float(row["inference_latency"]),
            "embedding_version": row["embedding_version"],
            "artifact_rel_path": row["artifact_rel_path"],
            "row_index": int(row["row_index"]),
            "vector_byte_size": len(row["embedding_vector"]),
            "is_active": bool(row["is_active"]),
            "is_stale": bool(row["is_stale"]),
            "created_at": row["created_at"],
        }
        if include_vector_preview:
            out["vector_preview"] = [round(float(v), 6) for v in vec[:12]]
        if include_full_vector:
            out["vector_values"] = [round(float(v), 6) for v in vec.tolist()]
        return out

    def get_active_embeddings_by_chunk(
        self,
        model_identifier: str,
        model_revision: str,
        input_mode: str,
        input_format_version: str,
        normalization_method: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Return currently valid active embeddings keyed by chunk_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunk_embeddings
                WHERE is_active = 1
                  AND is_stale = 0
                  AND model_identifier = ?
                  AND model_revision = ?
                  AND input_mode = ?
                  AND input_format_version = ?
                  AND normalization_method = ?
                """,
                (
                    model_identifier,
                    model_revision,
                    input_mode,
                    input_format_version,
                    normalization_method,
                ),
            ).fetchall()
            return {
                r["chunk_id"]: {
                    **self._row_to_embedding_dict(r, include_vector_preview=False),
                    "_vector": decode_vector_le_f32(
                        r["embedding_vector"], int(r["embedding_dimension"])
                    ),
                }
                for r in rows
            }

    def save_embedding_run(
        self,
        run_record: Dict[str, Any],
        records: List[ChunkEmbeddingRecord],
        matrix: np.ndarray,
        target_chunk_ids: List[str],
        deactivate_all_other_spaces: bool = True,
    ) -> None:
        """
        Atomically write `.npy` matrix + JSON manifest, then transactionally
        update SQLite `embedding_runs` and `chunk_embeddings`.
        Rolls back disk artifacts if SQLite commit fails.
        """
        run_id = run_record["run_id"]
        npy_rel = f"runs/{run_id}.npy"
        npy_path = self.embeddings_dir / npy_rel
        manifest_path = self.manifests_dir / f"{run_id}.json"

        atomic_write_npy(npy_path, matrix)
        manifest_payload = {
            "run_id": run_id,
            "model_identifier": run_record["model_identifier"],
            "model_revision": run_record["model_revision"],
            "embedding_dimension": run_record["embedding_dimension"],
            "embedding_dtype": run_record["embedding_dtype"],
            "matrix_shape": list(matrix.shape),
            "chunk_ids": [r.chunk_id for r in records],
            "embedding_ids": [r.embedding_id for r in records],
            "created_at": run_record["created_at"],
        }
        atomic_write_bytes(
            manifest_path,
            json.dumps(manifest_payload, indent=2).encode("utf-8"),
        )

        try:
            with self._connect() as conn:
                if deactivate_all_other_spaces:
                    conn.execute(
                        "UPDATE embedding_runs SET is_active = 0 WHERE is_active = 1"
                    )
                    conn.execute(
                        "UPDATE chunk_embeddings SET is_active = 0 WHERE is_active = 1"
                    )
                elif target_chunk_ids:
                    placeholders = ",".join("?" for _ in target_chunk_ids)
                    conn.execute(
                        f"UPDATE chunk_embeddings SET is_active = 0 WHERE chunk_id IN ({placeholders}) AND is_active = 1",
                        target_chunk_ids,
                    )

                # Clean up any identical previous run_id / embedding_id if regenerating
                conn.execute(
                    "DELETE FROM chunk_embeddings WHERE run_id = ?", (run_id,)
                )
                conn.execute("DELETE FROM embedding_runs WHERE run_id = ?", (run_id,))
                emb_ids = [r.embedding_id for r in records]
                if emb_ids:
                    ph = ",".join("?" for _ in emb_ids)
                    conn.execute(
                        f"DELETE FROM chunk_embeddings WHERE embedding_id IN ({ph})",
                        emb_ids,
                    )

                conn.execute(
                    """
                    INSERT INTO embedding_runs (
                        run_id, model_identifier, model_revision, tokenizer_revision,
                        input_mode, input_format_version, normalization_method,
                        embedding_dtype, embedding_dimension, batch_size, inference_device,
                        total_chunks, newly_encoded_chunks, reused_chunks,
                        artifact_rel_path, quality_passed, quality_report_json,
                        generation_latency_ms, storage_latency_ms, is_active, is_stale, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                    """,
                    (
                        run_id,
                        run_record["model_identifier"],
                        run_record["model_revision"],
                        run_record["tokenizer_revision"],
                        run_record["input_mode"],
                        run_record["input_format_version"],
                        run_record["normalization_method"],
                        run_record["embedding_dtype"],
                        run_record["embedding_dimension"],
                        run_record["batch_size"],
                        run_record["inference_device"],
                        run_record["total_chunks"],
                        run_record["newly_encoded_chunks"],
                        run_record["reused_chunks"],
                        npy_rel,
                        1 if run_record["quality_passed"] else 0,
                        json.dumps(run_record["quality_report"]),
                        run_record["generation_latency_ms"],
                        run_record["storage_latency_ms"],
                        run_record["created_at"],
                    ),
                )

                for rec in records:
                    conn.execute(
                        """
                        INSERT INTO chunk_embeddings (
                            embedding_id, run_id, chunk_id, document_id, policy_id,
                            model_identifier, model_revision, tokenizer_revision,
                            embedding_dimension, embedding_dtype, embedding_vector,
                            embedding_input_hash, chunk_content_hash,
                            input_format_version, input_mode, normalization_method,
                            vector_norm, encoded_token_count, inference_device,
                            inference_latency, embedding_version, artifact_rel_path,
                            row_index, is_active, is_stale, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                        """,
                        (
                            rec.embedding_id,
                            rec.run_id,
                            rec.chunk_id,
                            rec.document_id,
                            rec.policy_id,
                            rec.model_identifier,
                            rec.model_revision,
                            rec.tokenizer_revision,
                            rec.embedding_dimension,
                            rec.embedding_dtype,
                            rec.embedding_vector_bytes,
                            rec.embedding_input_hash,
                            rec.chunk_content_hash,
                            rec.input_format_version,
                            rec.input_mode,
                            rec.normalization_method,
                            rec.vector_norm,
                            rec.encoded_token_count,
                            rec.inference_device,
                            rec.inference_latency,
                            rec.embedding_version,
                            npy_rel,
                            rec.row_index,
                            rec.created_at,
                        ),
                    )
        except Exception:
            npy_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            raise

    def cleanup_orphaned_artifacts(self) -> int:
        """Delete orphaned runs with zero remaining chunks and remove stale `.npy`/manifests."""
        with self._connect() as conn:
            conn.execute(
                """
                DELETE FROM embedding_runs
                WHERE run_id NOT IN (SELECT DISTINCT run_id FROM chunk_embeddings)
                """
            )
            active_runs = {
                r[0]
                for r in conn.execute("SELECT run_id FROM embedding_runs").fetchall()
            }
        removed = 0
        for f in list(self.runs_dir.glob("*.npy")) + list(self.manifests_dir.glob("*.json")):
            if f.stem not in active_runs:
                f.unlink(missing_ok=True)
                removed += 1
        return removed

    def invalidate_document_embeddings(self, document_id: str) -> int:
        """Mark embeddings for a reprocessed/re-chunked document inactive & stale."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE chunk_embeddings SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                (document_id,),
            )
            conn.execute(
                """
                UPDATE embedding_runs SET is_active = 0, is_stale = 1
                WHERE run_id IN (
                    SELECT DISTINCT run_id FROM chunk_embeddings WHERE document_id = ?
                )
                """,
                (document_id,),
            )
            return int(cur.rowcount)

    def load_run_matrix(self, artifact_rel_path: str) -> np.ndarray:
        """Load `.npy` vector matrix safely with allow_pickle=False."""
        target = (self.embeddings_dir / artifact_rel_path).resolve()
        if not target.is_relative_to(self.embeddings_dir.resolve()):
            raise ValueError("Embedding artifact path escapes embeddings directory.")
        arr = np.load(str(target), allow_pickle=False)
        if arr.dtype != np.float32:
            raise ValueError(f"Expected float32 matrix, got {arr.dtype}.")
        return arr

    def get_embedding_by_id(
        self, embedding_id: str, include_full_vector: bool = True
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chunk_embeddings WHERE embedding_id = ?", (embedding_id,)
            ).fetchone()
            return (
                self._row_to_embedding_dict(
                    row, include_vector_preview=True, include_full_vector=include_full_vector
                )
                if row
                else None
            )

    def get_embedding_by_chunk_id(
        self, chunk_id: str, include_full_vector: bool = False
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM chunk_embeddings
                WHERE chunk_id = ? AND is_active = 1 AND is_stale = 0
                ORDER BY created_at DESC LIMIT 1
                """,
                (chunk_id,),
            ).fetchone()
            return (
                self._row_to_embedding_dict(
                    row, include_vector_preview=True, include_full_vector=include_full_vector
                )
                if row
                else None
            )

    def list_embeddings(
        self,
        page: int = 1,
        page_size: int = 20,
        document_id: Optional[str] = None,
        policy_id: Optional[str] = None,
        active_only: bool = True,
    ) -> Tuple[List[Dict[str, Any]], int]:
        clauses: List[str] = []
        params: List[Any] = []
        if active_only:
            clauses.append("e.is_active = 1 AND e.is_stale = 0")
        if document_id:
            clauses.append("e.document_id = ?")
            params.append(document_id)
        if policy_id:
            clauses.append("UPPER(COALESCE(e.policy_id, '')) = ?")
            params.append(policy_id.upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * page_size

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM chunk_embeddings e {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT e.*, c.chunk_index, c.section_heading, c.chunk_text
                FROM chunk_embeddings e
                JOIN document_chunks c ON e.chunk_id = c.chunk_id
                {where_sql}
                ORDER BY COALESCE(e.policy_id, e.document_id) ASC, c.chunk_index ASC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        items: List[Dict[str, Any]] = []
        for r in rows:
            item = self._row_to_embedding_dict(r, include_vector_preview=True)
            item["chunk_index"] = int(r["chunk_index"])
            item["section_heading"] = r["section_heading"]
            item["chunk_text_preview"] = r["chunk_text"][:220]
            items.append(item)
        return items, int(total)

    def get_active_corpus_vectors(self) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """Load all active non-stale embeddings + chunk/doc metadata for PCA visualization."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*, c.chunk_index, c.section_heading, c.chunk_text,
                       d.policy_title, d.category, d.original_filename
                FROM chunk_embeddings e
                JOIN document_chunks c ON e.chunk_id = c.chunk_id
                JOIN documents d ON e.document_id = d.document_id
                WHERE e.is_active = 1 AND e.is_stale = 0
                  AND c.is_active = 1 AND c.is_stale = 0
                ORDER BY COALESCE(e.policy_id, e.document_id) ASC, c.chunk_index ASC
                """
            ).fetchall()

        if not rows:
            return [], np.zeros((0, 384), dtype=np.float32)

        meta: List[Dict[str, Any]] = []
        vecs: List[np.ndarray] = []
        for r in rows:
            vecs.append(
                decode_vector_le_f32(r["embedding_vector"], int(r["embedding_dimension"]))
            )
            meta.append(
                {
                    "embedding_id": r["embedding_id"],
                    "chunk_id": r["chunk_id"],
                    "document_id": r["document_id"],
                    "policy_id": r["policy_id"],
                    "policy_title": r["policy_title"] or r["original_filename"],
                    "category": r["category"] or "Uploaded",
                    "chunk_index": int(r["chunk_index"]),
                    "section_heading": r["section_heading"],
                    "chunk_text_preview": r["chunk_text"][:240],
                    "vector_norm": round(float(r["vector_norm"]), 6),
                }
            )
        return meta, np.vstack(vecs).astype(np.float32)

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS active_embeddings,
                    COUNT(DISTINCT document_id) AS embedded_documents,
                    COALESCE(MIN(vector_norm), 0.0) AS min_norm,
                    COALESCE(MAX(vector_norm), 0.0) AS max_norm,
                    COALESCE(AVG(vector_norm), 0.0) AS avg_norm,
                    COALESCE(SUM(LENGTH(embedding_vector)), 0) AS raw_vector_bytes,
                    COALESCE(MIN(encoded_token_count), 0) AS min_tokens,
                    COALESCE(MAX(encoded_token_count), 0) AS max_tokens,
                    COALESCE(AVG(encoded_token_count), 0.0) AS avg_tokens
                FROM chunk_embeddings
                WHERE is_active = 1 AND is_stale = 0
                """
            ).fetchone()

            stale_count = conn.execute(
                "SELECT COUNT(*) FROM chunk_embeddings WHERE is_stale = 1"
            ).fetchone()[0]

            active_chunks_total = conn.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE is_active = 1 AND is_stale = 0"
            ).fetchone()[0]

            last_run = conn.execute(
                """
                SELECT run_id, model_identifier, model_revision, input_mode,
                       embedding_dimension, embedding_dtype, batch_size,
                       inference_device, artifact_rel_path, generation_latency_ms,
                       storage_latency_ms, created_at
                FROM embedding_runs
                WHERE is_active = 1 AND is_stale = 0
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchone()

            by_doc_rows = conn.execute(
                """
                SELECT document_id, policy_id, COUNT(*) AS emb_count
                FROM chunk_embeddings
                WHERE is_active = 1 AND is_stale = 0
                GROUP BY document_id, policy_id
                ORDER BY COALESCE(policy_id, document_id) ASC
                """
            ).fetchall()

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        npy_bytes = sum(
            f.stat().st_size for f in self.runs_dir.glob("*.npy") if f.is_file()
        )

        return {
            "active_chunks_total": int(active_chunks_total),
            "active_embeddings": int(agg["active_embeddings"]),
            "stale_embeddings": int(stale_count),
            "embedded_documents": int(agg["embedded_documents"]),
            "min_norm": round(float(agg["min_norm"]), 6),
            "max_norm": round(float(agg["max_norm"]), 6),
            "avg_norm": round(float(agg["avg_norm"]), 6),
            "min_encoded_tokens": int(agg["min_tokens"]),
            "max_encoded_tokens": int(agg["max_tokens"]),
            "avg_encoded_tokens": round(float(agg["avg_tokens"]), 2),
            "raw_vector_bytes": int(agg["raw_vector_bytes"]),
            "npy_artifacts_bytes": int(npy_bytes),
            "sqlite_file_bytes": int(db_size_bytes),
            "per_document_counts": [
                {
                    "document_id": r["document_id"],
                    "policy_id": r["policy_id"],
                    "embedding_count": int(r["emb_count"]),
                }
                for r in by_doc_rows
            ],
            "active_run": dict(last_run) if last_run else None,
        }

