"""The demo store: a deterministic, generated catalog served from a read-only SQLite file."""

from __future__ import annotations

from shopguard.backends.demo.generate import CURRENCY, DEFAULT_SEED, build_database
from shopguard.backends.demo.store import DemoStore

__all__ = ["CURRENCY", "DEFAULT_SEED", "DemoStore", "build_database"]
