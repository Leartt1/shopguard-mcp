"""Audit log: which tool was called, with which argument names, and how it ended. Never values or raw ids."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

Outcome = Literal["ok", "error", "forbidden", "limit_reached", "unauthenticated"]

_MAX_ARG_NAMES = 20
_MAX_ARG_NAME_LEN = 64
_MIN_PEPPER_BYTES = 16
_HASH_LEN = 16


class AuditRecord(BaseModel):
    at: str
    ticket: str
    subject: str
    tool: str
    arg_names: list[str]
    outcome: Outcome
    error_code: str | None
    duration_ms: int


class AuditLog:
    """Append-only record of tool calls.

    Ticket and subject ids are stored as keyed hashes: the same id always gives the same hash, so records
    correlate, but the id cannot be read back from the log. Only argument names are stored, never values.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        pepper: bytes,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if len(pepper) < _MIN_PEPPER_BYTES:
            raise ValueError(f"pepper must be at least {_MIN_PEPPER_BYTES} bytes")
        self._pepper = pepper
        self._clock = clock
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS audit ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, ticket TEXT NOT NULL, "
                "subject TEXT NOT NULL, tool TEXT NOT NULL, arg_names TEXT NOT NULL, "
                "outcome TEXT NOT NULL, error_code TEXT, duration_ms INTEGER NOT NULL)"
            )

    def hash_id(self, value: str) -> str:
        """The stored form of an id, so tests and operators can look up a known id."""
        return hmac.new(self._pepper, value.encode(), hashlib.sha256).hexdigest()[:_HASH_LEN]

    def _hash_or_dash(self, value: str | None) -> str:
        return "-" if value is None else self.hash_id(value)

    def record(
        self,
        *,
        ticket_id: str | None,
        subject: str | None,
        tool: str,
        arg_names: Iterable[str],
        outcome: Outcome,
        error_code: str | None,
        duration_ms: float,
    ) -> None:
        """Write one record. Best effort: a failed write is logged and swallowed.

        The call limiter is the fail-closed control. The audit log must not take the shop down, so an
        audit write error never fails the tool call.
        """
        try:
            names = sorted(name[:_MAX_ARG_NAME_LEN] for name in arg_names)[:_MAX_ARG_NAMES]
            at = datetime.fromtimestamp(self._clock(), tz=UTC).isoformat(timespec="milliseconds")
            row = (
                at,
                self._hash_or_dash(ticket_id),
                self._hash_or_dash(subject),
                tool,
                json.dumps(names),
                outcome,
                error_code,
                int(duration_ms),
            )
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO audit (at, ticket, subject, tool, arg_names, outcome, error_code, "
                    "duration_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    row,
                )
        except Exception as exc:  # best effort, see docstring
            logger.error("audit write failed: %s", type(exc).__name__)

    def recent(self, limit: int = 50) -> list[AuditRecord]:
        """The newest records first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT at, ticket, subject, tool, arg_names, outcome, error_code, duration_ms "
                "FROM audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            AuditRecord(
                at=at,
                ticket=ticket,
                subject=subject,
                tool=tool,
                arg_names=json.loads(names),
                outcome=outcome,
                error_code=error_code,
                duration_ms=duration_ms,
            )
            for at, ticket, subject, tool, names, outcome, error_code, duration_ms in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
