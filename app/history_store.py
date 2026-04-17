from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .schemas import HistoryItem, HistoryMessage


def _utc_now_iso() -> str:
    return datetime.utcnow().isoformat()


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                  session_id TEXT PRIMARY KEY,
                  created_at TEXT NOT NULL,
                  last_question TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  session_id TEXT NOT NULL,
                  role TEXT NOT NULL,
                  content TEXT NOT NULL,
                  ts TEXT NOT NULL,
                  FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def ensure_session(self, session_id: str) -> None:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO sessions(session_id, created_at, last_question) VALUES (?, ?, ?)",
                    (session_id, _utc_now_iso(), ""),
                )
                conn.commit()
        finally:
            conn.close()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        conn = self._connect()
        try:
            self.ensure_session(session_id)
            conn.execute(
                "INSERT INTO messages(session_id, role, content, ts) VALUES (?, ?, ?, ?)",
                (session_id, role, content, _utc_now_iso()),
            )
            if role == "user":
                conn.execute(
                    "UPDATE sessions SET last_question = ? WHERE session_id = ?",
                    (content, session_id),
                )
            conn.commit()
        finally:
            conn.close()

    def get_history(self, limit: int = 50) -> List[HistoryItem]:
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT session_id, created_at, last_question
                FROM sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            sessions = cur.fetchall()

            out: List[HistoryItem] = []
            for s in sessions:
                msg_cur = conn.execute(
                    """
                    SELECT role, content, ts
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY ts ASC
                    """,
                    (s["session_id"],),
                )
                msgs_rows = msg_cur.fetchall()
                messages = [
                    HistoryMessage(
                        role=row["role"],
                        content=row["content"],
                        timestamp=datetime.fromisoformat(row["ts"]),
                    )
                    for row in msgs_rows
                ]
                out.append(
                    HistoryItem(
                        session_id=s["session_id"],
                        created_at=datetime.fromisoformat(s["created_at"]),
                        last_question=s["last_question"] or "",
                        messages=messages,
                    )
                )
            return out
        finally:
            conn.close()

