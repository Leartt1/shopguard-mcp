"""Revoked tickets, so a ticket can be cut off before it expires."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RevocationList:
    """Revoked ticket ids (`jti`), each kept only until the ticket would have expired anyway.

    In-memory and per process: a multi-replica deployment needs a shared store (later).
    """

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, int] = {}

    def revoke(self, ticket_id: str, expires_at: int) -> None:
        with self._lock:
            self._prune()
            self._entries[ticket_id] = expires_at

    def is_revoked(self, ticket_id: str) -> bool:
        with self._lock:
            self._prune()
            return ticket_id in self._entries

    def _prune(self) -> None:
        now = self._clock()
        for ticket_id in [t for t, exp in self._entries.items() if exp <= now]:
            del self._entries[ticket_id]
