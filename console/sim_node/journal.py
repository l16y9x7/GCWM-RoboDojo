"""Local command journal and event outbox for reconnect-safe node reporting."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any


class NodeJournal:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
          CREATE TABLE IF NOT EXISTS commands (
            command_id TEXT PRIMARY KEY, command_type TEXT NOT NULL,
            payload_json TEXT NOT NULL, state TEXT NOT NULL,
            response_json TEXT, updated_at TEXT NOT NULL
          );
          CREATE TABLE IF NOT EXISTS outbox (
            event_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0
          );
          CREATE TABLE IF NOT EXISTS dead_letter_events (
            event_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL,
            rejected_at TEXT NOT NULL, error TEXT NOT NULL
          );
          CREATE INDEX IF NOT EXISTS outbox_pending ON outbox(delivered, created_at);
        """)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def record_command(self, command: dict[str, Any], now: str) -> bool:
        command_id = command["command_id"]
        with self._lock, self._db:
            row = self._db.execute("SELECT 1 FROM commands WHERE command_id=?", (command_id,)).fetchone()
            self._db.execute(
                "INSERT OR IGNORE INTO commands VALUES(?,?,?,?,NULL,?)",
                (command_id, command["command_type"], json.dumps(command), "received", now),
            )
            return row is None

    def command(self, command_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM commands WHERE command_id=?", (command_id,)).fetchone()
            if row is None:
                return None
            return {**dict(row), "payload": json.loads(row["payload_json"]),
                    "response": json.loads(row["response_json"]) if row["response_json"] else None}

    def set_command_state(self, command_id: str, state: str, response: dict[str, Any] | None, now: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE commands SET state=?,response_json=?,updated_at=? WHERE command_id=?",
                (state, json.dumps(response) if response is not None else None, now, command_id),
            )

    def enqueue(self, payload: dict[str, Any], now: str) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR IGNORE INTO outbox VALUES(?,?,?,0)",
                             (payload["event_id"], json.dumps(payload), now))

    def pending(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT payload_json FROM outbox WHERE delivered=0 ORDER BY created_at LIMIT ?", (limit,),
            ).fetchall()
            return [json.loads(row["payload_json"]) for row in rows]

    def mark_delivered(self, event_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))

    def reject_event(self, event_id: str, error: str, now: str) -> None:
        with self._lock, self._db:
            row = self._db.execute("SELECT payload_json FROM outbox WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                return
            self._db.execute(
                "INSERT OR REPLACE INTO dead_letter_events VALUES(?,?,?,?)",
                (event_id, row["payload_json"], now, error[:2000]),
            )
            self._db.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))

    def remove_pending_event(self, event_id: str) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))
            return cursor.rowcount > 0
