"""Per-ticket call limits. A runaway agent loop hits the limit instead of the shop."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

_PRUNE_EVERY = 100


class CallLimiter:
    """Counts tool calls per ticket in SQLite. Fails closed: if the counter cannot be updated, deny."""

    def __init__(self, path: str | Path = ":memory:", *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._consumed = 0
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS ticket_calls ("
                "ticket_id TEXT PRIMARY KEY, count INTEGER NOT NULL, expires_at INTEGER NOT NULL)"
            )

    def try_consume(self, ticket_id: str, *, limit: int, expires_at: int) -> bool:
        """Count one call. True while the ticket is within `limit` calls, False once it is used up."""
        if limit < 1:
            return False
        try:
            with self._lock:
                cursor = self._execute_consume(ticket_id, limit, expires_at)
                allowed = cursor.rowcount == 1
                self._consumed += 1
                due = self._consumed % _PRUNE_EVERY == 0
            if due:
                self.prune()
            return allowed
        except sqlite3.Error as exc:
            logger.error("call limiter failed, denying: %s", type(exc).__name__)
            return False

    def _execute_consume(self, ticket_id: str, limit: int, expires_at: int) -> sqlite3.Cursor:
        with self._conn:
            return self._conn.execute(
                "INSERT INTO ticket_calls (ticket_id, count, expires_at) VALUES (?, 1, ?) "
                "ON CONFLICT(ticket_id) DO UPDATE SET count = count + 1 "
                "WHERE ticket_calls.count < ?",
                (ticket_id, expires_at, limit),
            )

    def used(self, ticket_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT count FROM ticket_calls WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
        return int(row[0]) if row else 0

    def prune(self) -> int:
        """Delete counters of tickets that have expired. Returns how many rows were removed."""
        now = int(self._clock())
        try:
            with self._lock, self._conn:
                cursor = self._conn.execute("DELETE FROM ticket_calls WHERE expires_at <= ?", (now,))
                return max(cursor.rowcount, 0)
        except sqlite3.Error as exc:
            logger.error("call limiter prune failed: %s", type(exc).__name__)
            return 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
