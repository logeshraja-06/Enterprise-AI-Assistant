"""Migration-safe SQLite repository for Phase 6 conversations, messages & LLM run metrics."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import uuid


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _auto_title(text: str) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "New Conversation"
    return clean[:58] + ("..." if len(clean) > 58 else "")


class ConversationRepository:
    """
    Persistent local SQLite storage for chat conversations, messages, generation runs,
    model configuration snapshots, and runtime usage metrics.
    Local development convenience only — conversation IDs are NOT authentication tokens.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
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
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    system_prompt TEXT,
                    template_id TEXT,
                    settings_json TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_id TEXT,
                    parent_message_id TEXT,
                    regenerated_from_message_id TEXT,
                    run_id TEXT,
                    completion_status TEXT NOT NULL DEFAULT 'completed',
                    error_message TEXT,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT REFERENCES conversations(conversation_id) ON DELETE SET NULL,
                    message_id TEXT,
                    model_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    stream_mode INTEGER NOT NULL DEFAULT 0,
                    settings_snapshot_json TEXT NOT NULL,
                    context_report_json TEXT NOT NULL,
                    prompt_eval_count INTEGER,
                    eval_count INTEGER,
                    estimated_prompt_tokens INTEGER,
                    time_to_first_token_ms REAL,
                    total_duration_ms REAL,
                    load_duration_ms REAL,
                    prompt_eval_duration_ms REAL,
                    eval_duration_ms REAL,
                    prompt_tokens_per_sec REAL,
                    generation_tokens_per_sec REAL,
                    finish_status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_updated ON conversations(updated_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_msg_conv_created ON conversation_messages(conversation_id, is_active, created_at ASC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_conv ON generation_runs(conversation_id, created_at DESC);"
            )

    def create_conversation(
        self,
        title: Optional[str] = None,
        model_id: str = "qwen2.5:3b",
        system_prompt: Optional[str] = None,
        template_id: Optional[str] = "general_assistant",
        settings_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        clean_title = (title or "New Conversation").strip()[:140] or "New Conversation"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, title, model_id, system_prompt, template_id,
                    settings_json, message_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    cid,
                    clean_title,
                    model_id,
                    system_prompt,
                    template_id,
                    json.dumps(settings_snapshot or {}),
                    now,
                    now,
                ),
            )
        return self.get_conversation(cid)  # type: ignore[return-value]

    def list_conversations(self, page: int = 1, page_size: int = 30) -> Tuple[List[Dict[str, Any]], int]:
        offset = (max(1, page) - 1) * max(1, page_size)
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
            rows = conn.execute(
                """
                SELECT * FROM conversations
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (page_size, offset),
            ).fetchall()
        items = [self._row_to_conversation(r) for r in rows]
        return items, total

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return self._row_to_conversation(row) if row else None

    def get_conversation_with_messages(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        conv = self.get_conversation(conversation_id)
        if conv is None:
            return None
        with self._connect() as conn:
            msg_rows = conn.execute(
                """
                SELECT m.*, r.prompt_eval_count, r.eval_count, r.time_to_first_token_ms,
                       r.total_duration_ms, r.generation_tokens_per_sec, r.context_report_json
                FROM conversation_messages m
                LEFT JOIN generation_runs r ON m.run_id = r.run_id
                WHERE m.conversation_id = ? AND m.is_active = 1
                ORDER BY m.created_at ASC, m.rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        messages = []
        for r in msg_rows:
            messages.append(
                {
                    "message_id": r["message_id"],
                    "conversation_id": r["conversation_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "model_id": r["model_id"],
                    "parent_message_id": r["parent_message_id"],
                    "regenerated_from_message_id": r["regenerated_from_message_id"],
                    "run_id": r["run_id"],
                    "completion_status": r["completion_status"],
                    "error_message": r["error_message"],
                    "created_at": r["created_at"],
                    "usage": (
                        {
                            "prompt_eval_count": r["prompt_eval_count"],
                            "eval_count": r["eval_count"],
                            "time_to_first_token_ms": r["time_to_first_token_ms"],
                            "total_duration_ms": r["total_duration_ms"],
                            "generation_tokens_per_sec": r["generation_tokens_per_sec"],
                            "context_report": json.loads(r["context_report_json"]) if r["context_report_json"] else None,
                        }
                        if r["run_id"]
                        else None
                    ),
                }
            )
        return {**conv, "messages": messages}

    def update_conversation(
        self,
        conversation_id: str,
        title: Optional[str] = None,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        template_id: Optional[str] = None,
        settings_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        conv = self.get_conversation(conversation_id)
        if conv is None:
            return None
        now = _utc_now()
        new_title = title.strip()[:140] if (title is not None and title.strip()) else conv["title"]
        new_model = model_id or conv["model_id"]
        new_sys = system_prompt if system_prompt is not None else conv["system_prompt"]
        new_tpl = template_id if template_id is not None else conv["template_id"]
        new_cfg = settings_snapshot if settings_snapshot is not None else conv["settings"]
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, model_id = ?, system_prompt = ?, template_id = ?,
                    settings_json = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (new_title, new_model, new_sys, new_tpl, json.dumps(new_cfg), now, conversation_id),
            )
        return self.get_conversation(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
        return cur.rowcount > 0

    def clear_all_conversations(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations")
        return cur.rowcount

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        model_id: Optional[str] = None,
        parent_message_id: Optional[str] = None,
        regenerated_from_message_id: Optional[str] = None,
        run_id: Optional[str] = None,
        completion_status: str = "completed",
        error_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._connect() as conn:
            if regenerated_from_message_id:
                conn.execute(
                    "UPDATE conversation_messages SET is_active = 0 WHERE message_id = ? AND conversation_id = ?",
                    (regenerated_from_message_id, conversation_id),
                )
            conn.execute(
                """
                INSERT INTO conversation_messages (
                    message_id, conversation_id, role, content, model_id,
                    parent_message_id, regenerated_from_message_id, run_id,
                    completion_status, error_message, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    model_id,
                    parent_message_id,
                    regenerated_from_message_id,
                    run_id,
                    completion_status,
                    error_message,
                    now,
                ),
            )
            # Update title automatically on first user turn if still default
            conv_row = conn.execute(
                "SELECT title FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            new_title = conv_row["title"] if conv_row else "Conversation"
            if role == "user" and new_title in {"New Conversation", "Conversation"}:
                new_title = _auto_title(content)

            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM conversation_messages WHERE conversation_id = ? AND is_active = 1",
                    (conversation_id,),
                ).fetchone()[0]
            )
            conn.execute(
                "UPDATE conversations SET title = ?, message_count = ?, updated_at = ? WHERE conversation_id = ?",
                (new_title, cnt, now, conversation_id),
            )
        return {
            "message_id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "model_id": model_id,
            "parent_message_id": parent_message_id,
            "regenerated_from_message_id": regenerated_from_message_id,
            "run_id": run_id,
            "completion_status": completion_status,
            "error_message": error_message,
            "created_at": now,
        }

    def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversation_messages WHERE message_id = ?", (message_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_active_messages_before(self, conversation_id: str, target_message_id: str) -> List[Dict[str, str]]:
        """Fetch active history strictly preceding `target_message_id` for clean regeneration."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rowid, message_id, role, content
                FROM conversation_messages
                WHERE conversation_id = ? AND is_active = 1
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        out: List[Dict[str, str]] = []
        for r in rows:
            if r["message_id"] == target_message_id:
                break
            out.append({"role": r["role"], "content": r["content"]})
        return out

    def record_generation_run(self, payload: Dict[str, Any]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO generation_runs (
                    run_id, conversation_id, message_id, model_id, provider, stream_mode,
                    settings_snapshot_json, context_report_json,
                    prompt_eval_count, eval_count, estimated_prompt_tokens,
                    time_to_first_token_ms, total_duration_ms, load_duration_ms,
                    prompt_eval_duration_ms, eval_duration_ms,
                    prompt_tokens_per_sec, generation_tokens_per_sec,
                    finish_status, error_message, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["run_id"],
                    payload.get("conversation_id"),
                    payload.get("message_id"),
                    payload["model_id"],
                    payload.get("provider", "ollama"),
                    1 if payload.get("stream_mode") else 0,
                    json.dumps(payload.get("settings_snapshot") or {}),
                    json.dumps(payload.get("context_report") or {}),
                    payload.get("prompt_eval_count"),
                    payload.get("eval_count"),
                    payload.get("estimated_prompt_tokens"),
                    payload.get("time_to_first_token_ms"),
                    payload.get("total_duration_ms"),
                    payload.get("load_duration_ms"),
                    payload.get("prompt_eval_duration_ms"),
                    payload.get("eval_duration_ms"),
                    payload.get("prompt_tokens_per_sec"),
                    payload.get("generation_tokens_per_sec"),
                    payload["finish_status"],
                    payload.get("error_message"),
                    payload.get("created_at") or now,
                    now,
                ),
            )

    def get_recent_generation_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["settings_snapshot"] = json.loads(d.pop("settings_snapshot_json", "{}"))
            d["context_report"] = json.loads(d.pop("context_report_json", "{}"))
            out.append(d)
        return out

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "conversation_id": row["conversation_id"],
            "title": row["title"],
            "model_id": row["model_id"],
            "system_prompt": row["system_prompt"],
            "template_id": row["template_id"],
            "settings": json.loads(row["settings_json"] or "{}"),
            "message_count": int(row["message_count"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

