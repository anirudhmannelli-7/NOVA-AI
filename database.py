"""Async SQLite database layer for NOVA AI conversations, messages, and settings."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from config import settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_title_from_text(text: str, max_len: int = 56) -> str:
    single_line = " ".join(text.strip().split())
    if len(single_line) <= max_len:
        return single_line or "New Conversation"
    return single_line[: max_len - 1].rstrip() + "…"


class Database:
    """Thread-safe SQLite wrapper exposing async methods via asyncio.to_thread."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or settings.DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_sync(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    model TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'auto',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'auto',
                    model TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                    ON messages(conversation_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations(updated_at DESC);

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe migration for existing databases created before authentication
            cols = {row[1] for row in conn.execute("PRAGMA table_info(conversations)").fetchall()}
            if "user_id" not in cols:
                conn.execute("ALTER TABLE conversations ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at DESC)")
            conn.commit()

    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    async def health_check(self) -> dict[str, Any]:
        def _check() -> dict[str, Any]:
            with self._connect() as conn:
                conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
                msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return {
                "status": "ok",
                "database": str(self.db_path.name),
                "conversations": conv_count,
                "messages": msg_count,
            }

        return await asyncio.to_thread(_check)

    # ---------- Conversations ----------

    async def create_conversation(
        self,
        title: str = "New Conversation",
        model: Optional[str] = None,
        language: str = "auto",
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        conv_id = uuid.uuid4().hex
        now = _utc_now()
        chosen_model = model or settings.DEFAULT_MODEL
        clean_title = (title or "New Conversation").strip()[:120]
        owner_id = user_id or ""

        def _create() -> dict[str, Any]:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO conversations (id, user_id, title, model, language, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conv_id, owner_id, clean_title, chosen_model, language, now, now),
                )
                conn.commit()
            return {
                "id": conv_id,
                "user_id": owner_id,
                "title": clean_title,
                "model": chosen_model,
                "language": language,
                "created_at": now,
                "updated_at": now,
                "message_count": 0,
                "preview": "",
            }

        return await asyncio.to_thread(_create)

    async def list_conversations(
        self,
        search: str = "",
        limit: int = 100,
        user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        query = search.strip()

        def _list() -> list[dict[str, Any]]:
            with self._connect() as conn:
                where_clauses: list[str] = []
                params: list[Any] = []
                if user_id is not None:
                    where_clauses.append("c.user_id = ?")
                    params.append(user_id)
                if query:
                    like = f"%{query}%"
                    where_clauses.append(
                        "(c.title LIKE ? OR EXISTS ("
                        "SELECT 1 FROM messages m3 WHERE m3.conversation_id = c.id AND m3.content LIKE ?))"
                    )
                    params.extend([like, like])
                where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                params.append(safe_limit)
                rows = conn.execute(
                    f"""
                    SELECT
                        c.id,
                        c.title,
                        c.model,
                        c.language,
                        c.created_at,
                        c.updated_at,
                        (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                        COALESCE(
                            (SELECT m2.content FROM messages m2
                             WHERE m2.conversation_id = c.id
                             ORDER BY m2.created_at DESC LIMIT 1),
                            ''
                        ) AS preview
                    FROM conversations c
                    {where_sql}
                    ORDER BY c.updated_at DESC
                    LIMIT ?
                    """,
                    tuple(params),
                ).fetchall()

                items: list[dict[str, Any]] = []
                for row in rows:
                    item = dict(row)
                    preview = " ".join(str(item.get("preview", "")).split())
                    item["preview"] = preview[:110] + ("…" if len(preview) > 110 else "")
                    items.append(item)
                return items

        return await asyncio.to_thread(_list)

    async def get_conversation(
        self,
        chat_id: str,
        user_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        def _get() -> Optional[dict[str, Any]]:
            with self._connect() as conn:
                if user_id is not None:
                    conv = conn.execute(
                        "SELECT id, user_id, title, model, language, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                        (chat_id, user_id),
                    ).fetchone()
                else:
                    conv = conn.execute(
                        "SELECT id, user_id, title, model, language, created_at, updated_at FROM conversations WHERE id = ?",
                        (chat_id,),
                    ).fetchone()
                if not conv:
                    return None
                msgs = conn.execute(
                    """
                    SELECT id, conversation_id, role, content, language, model, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (chat_id,),
                ).fetchall()
                result = dict(conv)
                result["messages"] = [dict(m) for m in msgs]
                return result

        return await asyncio.to_thread(_get)

    async def rename_conversation(
        self,
        chat_id: str,
        title: str,
        user_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        clean_title = title.strip()[:120]
        now = _utc_now()

        def _rename() -> Optional[dict[str, Any]]:
            with self._connect() as conn:
                if user_id is not None:
                    cur = conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                        (clean_title, now, chat_id, user_id),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (clean_title, now, chat_id),
                    )
                conn.commit()
                if cur.rowcount == 0:
                    return None
                row = conn.execute(
                    "SELECT id, user_id, title, model, language, created_at, updated_at FROM conversations WHERE id = ?",
                    (chat_id,),
                ).fetchone()
                return dict(row) if row else None

        return await asyncio.to_thread(_rename)

    async def delete_conversation(
        self,
        chat_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        def _delete() -> bool:
            with self._connect() as conn:
                if user_id is not None:
                    cur = conn.execute(
                        "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                        (chat_id, user_id),
                    )
                else:
                    cur = conn.execute("DELETE FROM conversations WHERE id = ?", (chat_id,))
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_delete)

    async def clear_all_conversations(self, user_id: Optional[str] = None) -> int:
        def _clear() -> int:
            with self._connect() as conn:
                if user_id is not None:
                    cur = conn.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
                else:
                    cur = conn.execute("DELETE FROM conversations")
                conn.commit()
                return cur.rowcount

        return await asyncio.to_thread(_clear)

    # ---------- Messages ----------

    async def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        language: str = "auto",
        model: Optional[str] = None,
        auto_title: bool = False,
    ) -> dict[str, Any]:
        msg_id = uuid.uuid4().hex
        now = _utc_now()

        def _add() -> dict[str, Any]:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO messages (id, conversation_id, role, content, language, model, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (msg_id, chat_id, role, content, language, model, now),
                )
                if auto_title and role == "user":
                    new_title = _make_title_from_text(content)
                    conn.execute(
                        """
                        UPDATE conversations
                        SET title = CASE WHEN title = 'New Conversation' THEN ? ELSE title END,
                            model = COALESCE(?, model),
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (new_title, model, now, chat_id),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET model = COALESCE(?, model), updated_at = ? WHERE id = ?",
                        (model, now, chat_id),
                    )
                conn.commit()
            return {
                "id": msg_id,
                "conversation_id": chat_id,
                "role": role,
                "content": content,
                "language": language,
                "model": model,
                "created_at": now,
            }

        return await asyncio.to_thread(_add)

    async def get_recent_messages(self, chat_id: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
        safe_limit = limit or settings.MAX_HISTORY_MESSAGES

        def _get() -> list[dict[str, Any]]:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, role, content, language, model, created_at
                    FROM (
                        SELECT id, role, content, language, model, created_at, rowid
                        FROM messages
                        WHERE conversation_id = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                    ) sub
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (chat_id, safe_limit),
                ).fetchall()
                return [dict(r) for r in rows]

        return await asyncio.to_thread(_get)

    async def delete_message(self, message_id: str) -> bool:
        def _delete() -> bool:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
                conn.commit()
                return cur.rowcount > 0

        return await asyncio.to_thread(_delete)

    async def delete_last_assistant_message(self, chat_id: str) -> Optional[str]:
        def _delete_last() -> Optional[str]:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, role FROM messages
                    WHERE conversation_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (chat_id,),
                ).fetchone()
                if not row or row["role"] != "assistant":
                    return None
                conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
                conn.commit()
                return str(row["id"])

        return await asyncio.to_thread(_delete_last)

    # ---------- Settings ----------

    def default_user_settings(self) -> dict[str, Any]:
        return {
            "model": settings.DEFAULT_MODEL,
            "voice": settings.DEFAULT_VOICE,
            "speech_speed": settings.DEFAULT_SPEECH_SPEED,
            "language": "auto",
            "theme": "midnight",
            "auto_speak": False,
            "temperature": 0.7,
            "browser_tts_fallback": True,
        }

    async def get_settings(self) -> dict[str, Any]:
        defaults = self.default_user_settings()

        def _get() -> dict[str, Any]:
            with self._connect() as conn:
                rows = conn.execute("SELECT key, value FROM settings").fetchall()
            merged = dict(defaults)
            for row in rows:
                try:
                    merged[row["key"]] = json.loads(row["value"])
                except (json.JSONDecodeError, TypeError):
                    merged[row["key"]] = row["value"]
            return merged

        return await asyncio.to_thread(_get)

    async def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = _utc_now()
        clean_updates = {k: v for k, v in updates.items() if v is not None}

        def _update() -> None:
            with self._connect() as conn:
                for key, value in clean_updates.items():
                    conn.execute(
                        """
                        INSERT INTO settings (key, value, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                        """,
                        (key, json.dumps(value), now),
                    )
                conn.commit()

        await asyncio.to_thread(_update)
        return await self.get_settings()


db = Database()
