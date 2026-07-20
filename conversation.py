"""
Conversation memory module.

Stores per-session chat history (user message, AI response, timestamp) in
a lightweight SQLite database, so history survives server restarts without
requiring an external database server. This satisfies "Module 8:
Conversation Memory" from the project brief while keeping setup trivial.

For production use, swap this for MongoDB/PostgreSQL as suggested in the
project's technology stack.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List

DB_PATH = Path(__file__).resolve().parent.parent.parent / "conversations.db"


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    return conn


def add_turn(session_id: str, role: str, content: str) -> None:
    conn = _get_connection()
    with conn:
        conn.execute(
            "INSERT INTO conversation_turns (session_id, role, content, timestamp) "
            "VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.now(timezone.utc).isoformat()),
        )
    conn.close()


def get_history(session_id: str, limit: int = 50) -> List[dict]:
    conn = _get_connection()
    cur = conn.execute(
        "SELECT role, content, timestamp FROM conversation_turns "
        "WHERE session_id = ? ORDER BY id ASC LIMIT ?",
        (session_id, limit),
    )
    rows = cur.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]
