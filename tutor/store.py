"""Students, sessions and messages, in one SQLite file.

This is the product's own record of what was said. It is not a memory: the
agents never read it, except that each sees the messages of the session it is
in. The naive memories live in process and are rebuilt from here at start.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, example INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    number INTEGER NOT NULL, started_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',      -- open, filing, filed, failed
    facts INTEGER, error TEXT,
    UNIQUE (student_id, number)
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,                       -- student, naive, memcache
    text TEXT NOT NULL, details TEXT NOT NULL DEFAULT '{}', error TEXT
);
"""


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._open() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection per operation, so that any thread may call."""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _all(self, sql: str, *args) -> list[dict]:
        with self._open() as db:
            return [dict(r) for r in db.execute(sql, args)]

    def _run(self, sql: str, *args) -> None:
        with self._open() as db:
            db.execute(sql, args)

    # ----------------------------------------------------------- students

    def add_student(self, student_id: str, name: str, example: bool = False) -> dict:
        self._run("INSERT INTO students VALUES (?, ?, ?, ?)",
                  student_id, name, example, datetime.now(UTC).isoformat())
        return self.student(student_id)

    def students(self) -> list[dict]:
        return self._all("SELECT * FROM students ORDER BY created_at")

    def student(self, student_id: str) -> dict:
        rows = self._all("SELECT * FROM students WHERE id = ?", student_id)
        if not rows:
            raise KeyError("That student does not exist.")
        return rows[0]

    def delete_student(self, student_id: str) -> None:
        self._run("DELETE FROM students WHERE id = ?", student_id)

    # ----------------------------------------------------------- sessions

    def add_session(self, student_id: str, started_at: datetime) -> dict:
        with self._open() as db:
            number = db.execute(
                "SELECT coalesce(max(number), 0) + 1 FROM sessions WHERE student_id = ?",
                (student_id,)).fetchone()[0]
            session_id = f"{student_id}-s{number:04d}"
            db.execute(
                "INSERT INTO sessions (id, student_id, number, started_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, student_id, number, started_at.isoformat()))
        return self.session(session_id)

    def sessions(self, student_id: str) -> list[dict]:
        return self._all(
            "SELECT * FROM sessions WHERE student_id = ? ORDER BY number", student_id)

    def session(self, session_id: str) -> dict:
        rows = self._all("SELECT * FROM sessions WHERE id = ?", session_id)
        if not rows:
            raise KeyError("That session does not exist.")
        return rows[0]

    def set_status(self, session_id: str, status: str, *, facts: int | None = None,
                   error: str | None = None) -> None:
        self._run("UPDATE sessions SET status = ?, facts = ?, error = ? WHERE id = ?",
                  status, facts, error, session_id)

    def fail_interrupted(self, error: str) -> None:
        self._run("UPDATE sessions SET status = 'failed', error = ? "
                  "WHERE status = 'filing'", error)

    def delete_session(self, session_id: str) -> None:
        self._run("DELETE FROM sessions WHERE id = ?", session_id)

    # ----------------------------------------------------------- messages

    def add_message(self, session_id: str, role: str, text: str,
                    details: dict | None = None, error: str | None = None) -> None:
        self._run("INSERT INTO messages (session_id, role, text, details, error) "
                  "VALUES (?, ?, ?, ?, ?)",
                  session_id, role, text, json.dumps(details or {}), error)

    def messages(self, session_id: str) -> list[dict]:
        rows = self._all("SELECT * FROM messages WHERE session_id = ? ORDER BY id", session_id)
        return [{**r, "details": json.loads(r["details"])} for r in rows]
