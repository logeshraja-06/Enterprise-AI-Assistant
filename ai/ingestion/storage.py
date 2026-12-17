"""
Persistent SQLite metadata store and atomic JSON/file storage for Phase 2.

- SQLite stores structured document metadata, processing state, and
  page/section units (never vector embeddings).
- Raw and cleaned extracted text payloads are stored atomically as JSON
  files under storage/processed/raw/ and storage/processed/cleaned/.
- Original uploaded documents are preserved immutably under
  storage/documents/uploads/.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import uuid

from ai.ingestion.models import ContentUnit


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically using a sibling temp file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target_path: Path, payload: Dict[str, Any]) -> None:
    """Serialize JSON with UTF-8 encoding and write atomically."""
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    atomic_write_bytes(target_path, raw)


class DocumentStorageRepository:
    """SQLite + atomic JSON repository for ingested documents."""

    def __init__(
        self,
        db_path: Path,
        documents_dir: Path,
        processed_dir: Path,
    ) -> None:
        self.db_path = db_path
        self.documents_dir = documents_dir
        self.uploads_dir = documents_dir / "uploads"
        self.raw_dir = processed_dir / "raw"
        self.cleaned_dir = processed_dir / "cleaned"

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    storage_rel_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    policy_id TEXT,
                    policy_title TEXT,
                    policy_version TEXT,
                    effective_date TEXT,
                    owner TEXT,
                    category TEXT,
                    upload_timestamp TEXT NOT NULL,
                    processing_timestamp TEXT NOT NULL,
                    page_count INTEGER,
                    character_count INTEGER NOT NULL,
                    cleaned_character_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    cleaned_word_count INTEGER NOT NULL,
                    processing_status TEXT NOT NULL,
                    extraction_warnings_json TEXT NOT NULL,
                    quality_checks_json TEXT NOT NULL,
                    preprocessing_operations_json TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    extraction_time_ms REAL NOT NULL,
                    preprocessing_time_ms REAL NOT NULL,
                    total_time_ms REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_units (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    unit_index INTEGER NOT NULL,
                    unit_type TEXT NOT NULL,
                    page_number INTEGER,
                    section_title TEXT,
                    line_start INTEGER,
                    line_end INTEGER,
                    raw_text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    cleaned_char_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    warnings_json TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents (document_id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(processing_status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_units_doc_id ON document_units(document_id, unit_index);"
            )

    def _row_to_doc_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "document_id": row["document_id"],
            "original_filename": row["original_filename"],
            "storage_rel_path": row["storage_rel_path"],
            "file_type": row["file_type"],
            "file_size_bytes": row["file_size_bytes"],
            "sha256": row["sha256"],
            "policy_id": row["policy_id"],
            "policy_title": row["policy_title"],
            "policy_version": row["policy_version"],
            "effective_date": row["effective_date"],
            "owner": row["owner"],
            "category": row["category"],
            "upload_timestamp": row["upload_timestamp"],
            "processing_timestamp": row["processing_timestamp"],
            "page_count": row["page_count"],
            "character_count": row["character_count"],
            "cleaned_character_count": row["cleaned_character_count"],
            "word_count": row["word_count"],
            "cleaned_word_count": row["cleaned_word_count"],
            "processing_status": row["processing_status"],
            "extraction_warnings": json.loads(row["extraction_warnings_json"]),
            "quality_checks": json.loads(row["quality_checks_json"]),
            "preprocessing_operations": json.loads(
                row["preprocessing_operations_json"]
            ),
            "preprocessing_version": row["preprocessing_version"],
            "source_type": row["source_type"],
            "extraction_time_ms": row["extraction_time_ms"],
            "preprocessing_time_ms": row["preprocessing_time_ms"],
            "total_time_ms": row["total_time_ms"],
        }

    def get_by_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
            return self._row_to_doc_dict(row) if row else None

    def get_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return self._row_to_doc_dict(row) if row else None

    def resolve_original_file_path(self, storage_rel_path: str) -> Path:
        """Resolve a relative storage path safely inside documents_dir."""
        candidate = (self.documents_dir / storage_rel_path).resolve()
        base = self.documents_dir.resolve()
        if not candidate.is_relative_to(base):
            raise ValueError("Resolved storage path escapes documents directory.")
        return candidate

    def save_uploaded_original(
        self, document_id: str, extension: str, content: bytes
    ) -> str:
        """Save original uploaded bytes immutably and return relative path."""
        rel_path = f"uploads/{document_id}{extension.lower()}"
        target = self.resolve_original_file_path(rel_path)
        atomic_write_bytes(target, content)
        return rel_path

    def save_processed_document(
        self,
        record: Dict[str, Any],
        units: List[ContentUnit],
        raw_payload: Dict[str, Any],
        cleaned_payload: Dict[str, Any],
        is_reprocess: bool = False,
    ) -> None:
        """Persist raw/cleaned JSON files atomically and upsert SQLite records."""
        doc_id = record["document_id"]
        raw_path = self.raw_dir / f"{doc_id}.json"
        cleaned_path = self.cleaned_dir / f"{doc_id}.json"

        atomic_write_json(raw_path, raw_payload)
        atomic_write_json(cleaned_path, cleaned_payload)

        try:
            with self._connect() as conn:
                if is_reprocess:
                    conn.execute(
                        "DELETE FROM document_units WHERE document_id = ?", (doc_id,)
                    )
                    # Invalidate any existing Phase 3 chunks when source document is reprocessed
                    existing_chunk_tables = {
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                    if "chunk_runs" in existing_chunk_tables:
                        conn.execute(
                            "UPDATE chunk_runs SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                            (doc_id,),
                        )
                    if "document_chunks" in existing_chunk_tables:
                        conn.execute(
                            "UPDATE document_chunks SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                            (doc_id,),
                        )
                    if "chunk_embeddings" in existing_chunk_tables:
                        conn.execute(
                            "UPDATE chunk_embeddings SET is_active = 0, is_stale = 1 WHERE document_id = ?",
                            (doc_id,),
                        )
                        conn.execute(
                            """
                            UPDATE embedding_runs SET is_active = 0, is_stale = 1
                            WHERE run_id IN (
                                SELECT DISTINCT run_id FROM chunk_embeddings WHERE document_id = ?
                            )
                            """,
                            (doc_id,),
                        )
                    conn.execute(
                        """
                        UPDATE documents SET
                            policy_id = ?,
                            policy_title = ?,
                            policy_version = ?,
                            effective_date = ?,
                            owner = ?,
                            category = ?,
                            processing_timestamp = ?,
                            page_count = ?,
                            character_count = ?,
                            cleaned_character_count = ?,
                            word_count = ?,
                            cleaned_word_count = ?,
                            processing_status = ?,
                            extraction_warnings_json = ?,
                            quality_checks_json = ?,
                            preprocessing_operations_json = ?,
                            preprocessing_version = ?,
                            extraction_time_ms = ?,
                            preprocessing_time_ms = ?,
                            total_time_ms = ?
                        WHERE document_id = ?
                        """,
                        (
                            record["policy_id"],
                            record["policy_title"],
                            record["policy_version"],
                            record["effective_date"],
                            record["owner"],
                            record["category"],
                            record["processing_timestamp"],
                            record["page_count"],
                            record["character_count"],
                            record["cleaned_character_count"],
                            record["word_count"],
                            record["cleaned_word_count"],
                            record["processing_status"],
                            json.dumps(record["extraction_warnings"]),
                            json.dumps(record["quality_checks"]),
                            json.dumps(record["preprocessing_operations"]),
                            record["preprocessing_version"],
                            record["extraction_time_ms"],
                            record["preprocessing_time_ms"],
                            record["total_time_ms"],
                            doc_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO documents (
                            document_id, original_filename, storage_rel_path,
                            file_type, file_size_bytes, sha256,
                            policy_id, policy_title, policy_version,
                            effective_date, owner, category,
                            upload_timestamp, processing_timestamp,
                            page_count, character_count, cleaned_character_count,
                            word_count, cleaned_word_count, processing_status,
                            extraction_warnings_json, quality_checks_json,
                            preprocessing_operations_json, preprocessing_version,
                            source_type, extraction_time_ms, preprocessing_time_ms,
                            total_time_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record["document_id"],
                            record["original_filename"],
                            record["storage_rel_path"],
                            record["file_type"],
                            record["file_size_bytes"],
                            record["sha256"],
                            record["policy_id"],
                            record["policy_title"],
                            record["policy_version"],
                            record["effective_date"],
                            record["owner"],
                            record["category"],
                            record["upload_timestamp"],
                            record["processing_timestamp"],
                            record["page_count"],
                            record["character_count"],
                            record["cleaned_character_count"],
                            record["word_count"],
                            record["cleaned_word_count"],
                            record["processing_status"],
                            json.dumps(record["extraction_warnings"]),
                            json.dumps(record["quality_checks"]),
                            json.dumps(record["preprocessing_operations"]),
                            record["preprocessing_version"],
                            record["source_type"],
                            record["extraction_time_ms"],
                            record["preprocessing_time_ms"],
                            record["total_time_ms"],
                        ),
                    )

                for u in units:
                    conn.execute(
                        """
                        INSERT INTO document_units (
                            document_id, unit_index, unit_type,
                            page_number, section_title, line_start, line_end,
                            raw_text, cleaned_text, char_count, cleaned_char_count,
                            word_count, warnings_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            u.unit_index,
                            u.unit_type,
                            u.page_number,
                            u.section_title,
                            u.line_start,
                            u.line_end,
                            u.raw_text,
                            u.cleaned_text,
                            len(u.raw_text),
                            len(u.cleaned_text),
                            len(u.cleaned_text.split()),
                            json.dumps(u.warnings),
                        ),
                    )
        except Exception:
            if not is_reprocess:
                raw_path.unlink(missing_ok=True)
                cleaned_path.unlink(missing_ok=True)
            raise

    def list_documents(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        status: Optional[str] = None,
        file_type: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        clauses: List[str] = []
        params: List[Any] = []

        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                "(original_filename LIKE ? OR COALESCE(policy_id, '') LIKE ? OR COALESCE(policy_title, '') LIKE ?)"
            )
            params.extend([like, like, like])
        if status and status.strip():
            clauses.append("processing_status = ?")
            params.append(status.strip().upper())
        if file_type and file_type.strip():
            clauses.append("file_type = ?")
            params.append(file_type.strip().lower())
        if source_type and source_type.strip():
            clauses.append("source_type = ?")
            params.append(source_type.strip().lower())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * page_size

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM documents {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM documents
                {where_sql}
                ORDER BY
                    CASE WHEN source_type = 'sample_policy' THEN 0 ELSE 1 END,
                    COALESCE(policy_id, original_filename) ASC,
                    upload_timestamp DESC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return [self._row_to_doc_dict(r) for r in rows], int(total)

    def get_document_units(
        self, document_id: str, page_number: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if page_number is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM document_units
                    WHERE document_id = ? AND page_number = ?
                    ORDER BY unit_index ASC
                    """,
                    (document_id, page_number),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM document_units
                    WHERE document_id = ?
                    ORDER BY unit_index ASC
                    """,
                    (document_id,),
                ).fetchall()

        return [
            {
                "unit_index": r["unit_index"],
                "unit_type": r["unit_type"],
                "page_number": r["page_number"],
                "section_title": r["section_title"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "raw_text": r["raw_text"],
                "cleaned_text": r["cleaned_text"],
                "char_count": r["char_count"],
                "cleaned_char_count": r["cleaned_char_count"],
                "word_count": r["word_count"],
                "warnings": json.loads(r["warnings_json"]),
            }
            for r in rows
        ]

    def get_processed_json(
        self, document_id: str, kind: str
    ) -> Optional[Dict[str, Any]]:
        target = (
            self.raw_dir / f"{document_id}.json"
            if kind == "raw"
            else self.cleaned_dir / f"{document_id}.json"
        )
        if not target.exists():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def delete_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Delete an uploaded document's SQLite rows, processed JSONs, and uploaded file."""
        existing = self.get_by_id(document_id)
        if not existing:
            return None

        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

        (self.raw_dir / f"{document_id}.json").unlink(missing_ok=True)
        (self.cleaned_dir / f"{document_id}.json").unlink(missing_ok=True)

        if existing["source_type"] == "uploaded":
            try:
                file_path = self.resolve_original_file_path(
                    existing["storage_rel_path"]
                )
                if file_path.exists() and file_path.parent == self.uploads_dir.resolve():
                    file_path.unlink(missing_ok=True)
            except ValueError:
                pass

        return existing

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    COALESCE(SUM(CASE WHEN processing_status = 'PROCESSED' THEN 1 ELSE 0 END), 0) AS processed_count,
                    COALESCE(SUM(CASE WHEN processing_status = 'OCR_REQUIRED' THEN 1 ELSE 0 END), 0) AS ocr_required_count,
                    COALESCE(SUM(CASE WHEN processing_status = 'FAILED' THEN 1 ELSE 0 END), 0) AS failed_count,
                    COALESCE(SUM(CASE WHEN source_type = 'sample_policy' THEN 1 ELSE 0 END), 0) AS sample_policy_count,
                    COALESCE(SUM(CASE WHEN source_type = 'uploaded' THEN 1 ELSE 0 END), 0) AS uploaded_count,
                    COALESCE(SUM(COALESCE(page_count, 0)), 0) AS total_pages,
                    COALESCE(SUM(character_count), 0) AS total_raw_characters,
                    COALESCE(SUM(cleaned_character_count), 0) AS total_cleaned_characters,
                    COALESCE(SUM(cleaned_word_count), 0) AS total_words
                FROM documents
                """
            ).fetchone()

            by_type_rows = conn.execute(
                "SELECT file_type, COUNT(*) AS cnt FROM documents GROUP BY file_type"
            ).fetchall()

        return {
            "total_documents": row["total_documents"],
            "processed_count": row["processed_count"],
            "ocr_required_count": row["ocr_required_count"],
            "failed_count": row["failed_count"],
            "sample_policy_count": row["sample_policy_count"],
            "uploaded_count": row["uploaded_count"],
            "total_pages": row["total_pages"],
            "total_raw_characters": row["total_raw_characters"],
            "total_cleaned_characters": row["total_cleaned_characters"],
            "total_words": row["total_words"],
            "by_file_type": {r["file_type"]: r["cnt"] for r in by_type_rows},
        }

