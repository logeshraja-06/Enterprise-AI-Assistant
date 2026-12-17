"""SQLite persistence and historical source-status audit for Phase 7 RAG executions."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from ai.rag.models import RAGResult


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RAGStorageRepository:
    """Manages rag_runs, rag_retrieved_evidence, rag_citations, and rag_evaluation_* tables."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rag_runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    user_message_id TEXT,
                    assistant_message_id TEXT,
                    original_query TEXT NOT NULL,
                    processed_query TEXT NOT NULL,
                    retrieval_query TEXT NOT NULL,
                    was_rewritten INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    answer_text TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    retrieval_config_json TEXT NOT NULL,
                    generation_params_json TEXT NOT NULL,
                    query_analysis_json TEXT NOT NULL,
                    selection_summary_json TEXT NOT NULL,
                    context_budget_json TEXT,
                    validation_json TEXT,
                    latency_json TEXT NOT NULL,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rag_runs_created
                    ON rag_runs (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_rag_runs_conv
                    ON rag_runs (conversation_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_rag_runs_asst_msg
                    ON rag_runs (assistant_message_id);

                CREATE TABLE IF NOT EXISTS rag_retrieved_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    policy_id TEXT,
                    policy_title TEXT,
                    policy_version TEXT,
                    section_heading TEXT,
                    source_pages_json TEXT NOT NULL,
                    retrieval_rank INTEGER NOT NULL,
                    cosine_similarity REAL NOT NULL,
                    lexical_overlap REAL NOT NULL,
                    chunk_content_hash TEXT NOT NULL,
                    selected INTEGER NOT NULL DEFAULT 1,
                    rejection_reason TEXT,
                    FOREIGN KEY (run_id) REFERENCES rag_runs(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_rag_evidence_run
                    ON rag_retrieved_evidence (run_id);

                CREATE TABLE IF NOT EXISTS rag_citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    policy_id TEXT,
                    policy_title TEXT,
                    policy_version TEXT,
                    chunk_id TEXT NOT NULL,
                    source_pages_json TEXT NOT NULL,
                    section_heading TEXT,
                    excerpt TEXT NOT NULL,
                    cosine_similarity REAL NOT NULL,
                    chunk_content_hash TEXT NOT NULL,
                    source_status TEXT NOT NULL,
                    valid_reference INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (run_id) REFERENCES rag_runs(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_rag_citations_run
                    ON rag_citations (run_id);

                CREATE TABLE IF NOT EXISTS rag_evaluation_runs (
                    eval_run_id TEXT PRIMARY KEY,
                    dataset_version TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    comparison_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rag_evaluation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    eval_run_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    suite_name TEXT NOT NULL,
                    rag_run_id TEXT,
                    response_status TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    answer_preview TEXT NOT NULL,
                    FOREIGN KEY (eval_run_id) REFERENCES rag_evaluation_runs(eval_run_id) ON DELETE CASCADE
                );
                """
            )

    def save_run(self, result: RAGResult) -> None:
        now = _utc_now_iso()
        sel_summary = {
            "retrieved_count": result.selection_report.retrieved_count,
            "selected_count": len(result.selection_report.selected_evidence),
            "rejected_count": len(result.selection_report.rejected_evidence),
            "answerability_assessment": result.selection_report.answerability_assessment,
            "decision_reason": result.selection_report.decision_reason,
            "conflict_detected": result.selection_report.conflict_detected,
            "clarification_needed": result.selection_report.clarification_needed,
            "missing_focus_terms": result.selection_report.missing_focus_terms,
            "max_similarity": round(result.selection_report.max_similarity, 4),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO rag_runs (
                    run_id, conversation_id, user_message_id, assistant_message_id,
                    original_query, processed_query, retrieval_query, was_rewritten,
                    status, verified, answer_text, model_id, prompt_version,
                    retrieval_config_json, generation_params_json, query_analysis_json,
                    selection_summary_json, context_budget_json, validation_json,
                    latency_json, error_code, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.conversation_id,
                    result.user_message_id,
                    result.assistant_message_id,
                    result.query_analysis.original_query,
                    result.query_analysis.normalized_query,
                    result.query_analysis.retrieval_query,
                    1 if result.query_analysis.was_rewritten else 0,
                    result.status.value,
                    1 if result.verified else 0,
                    result.answer,
                    result.model_id,
                    result.prompt_version,
                    json.dumps(result.retrieval_config_snapshot),
                    json.dumps(result.generation_params_snapshot),
                    json.dumps(result.query_analysis.to_dict()),
                    json.dumps(sel_summary),
                    json.dumps(result.context_budget.to_dict()) if result.context_budget else None,
                    json.dumps(result.validation.to_dict()) if result.validation else None,
                    json.dumps(result.latency_breakdown_ms),
                    result.error_code,
                    result.error_message,
                    now,
                ),
            )
            conn.execute("DELETE FROM rag_retrieved_evidence WHERE run_id = ?", (result.run_id,))
            conn.execute("DELETE FROM rag_citations WHERE run_id = ?", (result.run_id,))

            all_evidence = list(result.selection_report.selected_evidence) + list(result.selection_report.rejected_evidence)
            for item in all_evidence:
                conn.execute(
                    """
                    INSERT INTO rag_retrieved_evidence (
                        run_id, evidence_id, chunk_id, document_id, policy_id, policy_title,
                        policy_version, section_heading, source_pages_json, retrieval_rank,
                        cosine_similarity, lexical_overlap, chunk_content_hash, selected, rejection_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        item.evidence_id,
                        item.chunk_id,
                        item.document_id,
                        item.policy_id,
                        item.policy_title,
                        item.policy_version,
                        item.section_heading,
                        json.dumps(item.source_page_numbers),
                        item.retrieval_rank,
                        float(item.cosine_similarity),
                        float(item.lexical_overlap_score),
                        item.chunk_content_hash,
                        1 if item.selected else 0,
                        item.rejection_reason,
                    ),
                )

            for cit in result.citations:
                conn.execute(
                    """
                    INSERT INTO rag_citations (
                        run_id, evidence_id, document_id, policy_id, policy_title, policy_version,
                        chunk_id, source_pages_json, section_heading, excerpt, cosine_similarity,
                        chunk_content_hash, source_status, valid_reference
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        cit.evidence_id,
                        cit.document_id,
                        cit.policy_id,
                        cit.policy_title,
                        cit.policy_version,
                        cit.chunk_id,
                        json.dumps(cit.source_page_numbers),
                        cit.section_heading,
                        cit.excerpt,
                        float(cit.cosine_similarity),
                        cit.chunk_content_hash,
                        cit.source_status,
                        1 if cit.valid_reference else 0,
                    ),
                )

    def _current_chunk_hashes(self, conn: sqlite3.Connection, chunk_ids: List[str]) -> Dict[str, str]:
        if not chunk_ids:
            return {}
        try:
            placeholders = ",".join("?" for _ in chunk_ids)
            rows = conn.execute(
                f"SELECT chunk_id, chunk_content_hash FROM document_chunks "
                f"WHERE is_active = 1 AND is_stale = 0 AND chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
            return {r["chunk_id"]: r["chunk_content_hash"] for r in rows}
        except sqlite3.OperationalError:
            return {}

    def _live_source_status(self, live_hashes: Dict[str, str], chunk_id: str, snap_hash: str) -> str:
        cur = live_hashes.get(chunk_id)
        if cur is None:
            return "source_deleted"
        if cur != snap_hash:
            return "source_modified"
        return "verified_active"

    def list_runs(self, page: int = 1, page_size: int = 20) -> Dict[str, Any]:
        offset = (page - 1) * page_size
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM rag_runs").fetchone()[0]
            rows = conn.execute(
                """
                SELECT run_id, conversation_id, original_query, retrieval_query, was_rewritten,
                       status, verified, answer_text, model_id, prompt_version, latency_json, created_at
                FROM rag_runs
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (page_size, offset),
            ).fetchall()
            items = []
            for r in rows:
                d = dict(r)
                d["was_rewritten"] = bool(d["was_rewritten"])
                d["verified"] = bool(d["verified"])
                d["latency_breakdown_ms"] = json.loads(d.pop("latency_json") or "{}")
                d["answer_preview"] = (d.pop("answer_text") or "")[:240]
                items.append(d)
        return {"runs": items, "total": total, "page": page, "page_size": page_size}

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM rag_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            ev_rows = conn.execute(
                "SELECT * FROM rag_retrieved_evidence WHERE run_id = ? ORDER BY retrieval_rank ASC",
                (run_id,),
            ).fetchall()
            cit_rows = conn.execute(
                "SELECT * FROM rag_citations WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()

            chunk_ids = list({r["chunk_id"] for r in ev_rows} | {r["chunk_id"] for r in cit_rows})
            live_hashes = self._current_chunk_hashes(conn, chunk_ids)

            evidence = []
            for r in ev_rows:
                item = dict(r)
                item["source_page_numbers"] = json.loads(item.pop("source_pages_json") or "[]")
                item["selected"] = bool(item["selected"])
                item["current_source_status"] = self._live_source_status(live_hashes, item["chunk_id"], item["chunk_content_hash"])
                evidence.append(item)

            citations = []
            for r in cit_rows:
                c = dict(r)
                c["source_page_numbers"] = json.loads(c.pop("source_pages_json") or "[]")
                c["valid_reference"] = bool(c["valid_reference"])
                if live_hashes or chunk_ids:
                    c["source_status"] = self._live_source_status(live_hashes, c["chunk_id"], c["chunk_content_hash"])
                citations.append(c)

            return {
                "run_id": row["run_id"],
                "conversation_id": row["conversation_id"],
                "user_message_id": row["user_message_id"],
                "assistant_message_id": row["assistant_message_id"],
                "original_query": row["original_query"],
                "processed_query": row["processed_query"],
                "retrieval_query": row["retrieval_query"],
                "was_rewritten": bool(row["was_rewritten"]),
                "status": row["status"],
                "verified": bool(row["verified"]),
                "answer": row["answer_text"],
                "model_id": row["model_id"],
                "prompt_version": row["prompt_version"],
                "retrieval_config_snapshot": json.loads(row["retrieval_config_json"] or "{}"),
                "generation_params_snapshot": json.loads(row["generation_params_json"] or "{}"),
                "query_analysis": json.loads(row["query_analysis_json"] or "{}"),
                "selection_summary": json.loads(row["selection_summary_json"] or "{}"),
                "context_budget": json.loads(row["context_budget_json"]) if row["context_budget_json"] else None,
                "validation": json.loads(row["validation_json"]) if row["validation_json"] else None,
                "latency_breakdown_ms": json.loads(row["latency_json"] or "{}"),
                "error_code": row["error_code"],
                "error_message": row["error_message"],
                "created_at": row["created_at"],
                "retrieved_evidence": evidence,
                "citations": citations,
            }

    def get_rag_metadata_for_conversation(self, conversation_id: str) -> Dict[str, Dict[str, Any]]:
        """Map assistant_message_id -> RAG status, citations (with live hash check), and retrieval query."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, assistant_message_id, retrieval_query, was_rewritten, status, verified, validation_json, latency_json
                FROM rag_runs
                WHERE conversation_id = ? AND assistant_message_id IS NOT NULL
                """,
                (conversation_id,),
            ).fetchall()
            if not rows:
                return {}
            run_ids = [r["run_id"] for r in rows]
            placeholders = ",".join("?" for _ in run_ids)
            cit_rows = conn.execute(
                f"SELECT * FROM rag_citations WHERE run_id IN ({placeholders}) ORDER BY id ASC",
                run_ids,
            ).fetchall()
            chunk_ids = list({c["chunk_id"] for c in cit_rows})
            live_hashes = self._current_chunk_hashes(conn, chunk_ids)

            cits_by_run: Dict[str, List[Dict[str, Any]]] = {}
            for r in cit_rows:
                c = dict(r)
                c["source_page_numbers"] = json.loads(c.pop("source_pages_json") or "[]")
                c["valid_reference"] = bool(c["valid_reference"])
                c["source_status"] = self._live_source_status(live_hashes, c["chunk_id"], c["chunk_content_hash"])
                cits_by_run.setdefault(c["run_id"], []).append(c)

            mapping: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                mapping[r["assistant_message_id"]] = {
                    "rag_run_id": r["run_id"],
                    "rag_status": r["status"],
                    "rag_verified": bool(r["verified"]),
                    "retrieval_query": r["retrieval_query"],
                    "was_rewritten": bool(r["was_rewritten"]),
                    "citations": cits_by_run.get(r["run_id"], []),
                    "validation": json.loads(r["validation_json"]) if r["validation_json"] else None,
                    "latency_breakdown_ms": json.loads(r["latency_json"] or "{}"),
                }
            return mapping

    def prune_old_runs(self, keep_latest: int = 200) -> int:
        """Retain the most recent `keep_latest` RAG runs to keep SQLite compact."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id FROM rag_runs ORDER BY created_at DESC LIMIT -1 OFFSET ?",
                (max(1, keep_latest),),
            ).fetchall()
            if not rows:
                return 0
            ids = [r["run_id"] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM rag_runs WHERE run_id IN ({placeholders})", ids)
            return len(ids)

    def save_evaluation_run(
        self,
        dataset_version: str,
        model_id: str,
        prompt_version: str,
        summary: Dict[str, Any],
        per_question_rows: List[Dict[str, Any]],
        comparison: Optional[Dict[str, Any]] = None,
    ) -> str:
        eval_run_id = f"rageval_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rag_evaluation_runs (
                    eval_run_id, dataset_version, model_id, prompt_version, summary_json, comparison_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_run_id,
                    dataset_version,
                    model_id,
                    prompt_version,
                    json.dumps(summary),
                    json.dumps(comparison) if comparison is not None else None,
                    now,
                ),
            )
            for row in per_question_rows:
                conn.execute(
                    """
                    INSERT INTO rag_evaluation_results (
                        eval_run_id, question_id, category, suite_name, rag_run_id, response_status, metrics_json, answer_preview
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eval_run_id,
                        row["question_id"],
                        row["category"],
                        row.get("suite_name", "primary_36"),
                        row.get("rag_run_id"),
                        row["response_status"],
                        json.dumps(row["metrics"]),
                        (row.get("answer") or "")[:400],
                    ),
                )
        return eval_run_id

    def get_latest_evaluation_run(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rag_evaluation_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            results = conn.execute(
                "SELECT * FROM rag_evaluation_results WHERE eval_run_id = ? ORDER BY id ASC",
                (row["eval_run_id"],),
            ).fetchall()
            parsed_rows = []
            for r in results:
                d = dict(r)
                d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
                parsed_rows.append(d)
            return {
                "eval_run_id": row["eval_run_id"],
                "dataset_version": row["dataset_version"],
                "model_id": row["model_id"],
                "prompt_version": row["prompt_version"],
                "summary": json.loads(row["summary_json"] or "{}"),
                "comparison": json.loads(row["comparison_json"]) if row["comparison_json"] else None,
                "created_at": row["created_at"],
                "results": parsed_rows,
            }

