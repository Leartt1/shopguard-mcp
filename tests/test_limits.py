from __future__ import annotations

import threading
from pathlib import Path

import pytest

from shopguard.limits import CallLimiter

FAR = 4_000_000_000


def test_exactly_limit_successes_then_false() -> None:
    limiter = CallLimiter()
    results = [limiter.try_consume("t1", limit=3, expires_at=FAR) for _ in range(6)]
    assert results == [True, True, True, False, False, False]
    assert limiter.used("t1") == 3


def test_tickets_are_independent() -> None:
    limiter = CallLimiter()
    assert limiter.try_consume("a", limit=1, expires_at=FAR)
    assert not limiter.try_consume("a", limit=1, expires_at=FAR)
    assert limiter.try_consume("b", limit=1, expires_at=FAR)
    assert limiter.used("unknown") == 0


@pytest.mark.parametrize("limit", [0, -1])
def test_non_positive_limit_denies(limit: int) -> None:
    limiter = CallLimiter()
    assert not limiter.try_consume("t", limit=limit, expires_at=FAR)
    assert limiter.used("t") == 0


def test_concurrent_consumers_get_exactly_limit() -> None:
    limiter = CallLimiter()
    results: list[bool] = []
    barrier = threading.Barrier(50)

    def worker() -> None:
        barrier.wait()
        results.append(limiter.try_consume("shared", limit=8, expires_at=FAR))

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 50
    assert results.count(True) == 8
    assert limiter.used("shared") == 8


def test_prune_removes_only_expired() -> None:
    now = [1000.0]
    limiter = CallLimiter(clock=lambda: now[0])
    limiter.try_consume("old", limit=5, expires_at=1500)
    limiter.try_consume("new", limit=5, expires_at=3000)
    assert limiter.prune() == 0
    now[0] = 2000.0
    assert limiter.prune() == 1
    assert limiter.used("old") == 0
    assert limiter.used("new") == 1


def test_prune_runs_opportunistically() -> None:
    now = [1000.0]
    limiter = CallLimiter(clock=lambda: now[0])
    limiter.try_consume("old", limit=5, expires_at=1500)
    now[0] = 2000.0
    for i in range(100):
        limiter.try_consume(f"t{i}", limit=1, expires_at=3000)
    assert limiter.used("old") == 0


def test_closed_connection_fails_closed() -> None:
    limiter = CallLimiter()
    assert limiter.try_consume("t", limit=5, expires_at=FAR)
    limiter.close()
    assert limiter.try_consume("t", limit=5, expires_at=FAR) is False


def test_persists_in_a_file(tmp_path: Path) -> None:
    path = tmp_path / "limits.db"
    first = CallLimiter(path)
    first.try_consume("t", limit=2, expires_at=FAR)
    first.close()
    second = CallLimiter(path)
    assert second.used("t") == 1
