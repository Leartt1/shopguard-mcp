from __future__ import annotations

from pathlib import Path

import pytest

from shopguard.audit import AuditLog

PEPPER = b"0123456789abcdef-pepper"
TICKET = "ticket-id-SECRET-123"
SUBJECT = "customer-SECRET-456"


def _record(log: AuditLog, tool: str = "search_products", **overrides: object) -> None:
    kwargs: dict[str, object] = {
        "ticket_id": TICKET,
        "subject": SUBJECT,
        "tool": tool,
        "arg_names": ["query", "limit"],
        "outcome": "ok",
        "error_code": None,
        "duration_ms": 12.7,
    }
    kwargs.update(overrides)
    log.record(**kwargs)  # type: ignore[arg-type]


def test_pepper_must_be_long_enough() -> None:
    with pytest.raises(ValueError):
        AuditLog(pepper=b"short")


def test_hash_is_stable_and_not_the_raw_id() -> None:
    log = AuditLog(pepper=PEPPER)
    assert log.hash_id(TICKET) == log.hash_id(TICKET)
    assert log.hash_id(TICKET) != log.hash_id(SUBJECT)
    assert log.hash_id(TICKET) != TICKET
    assert len(log.hash_id(TICKET)) == 16
    other = AuditLog(pepper=b"another-pepper-value")
    assert other.hash_id(TICKET) != log.hash_id(TICKET)


def test_record_round_trip_and_ordering() -> None:
    log = AuditLog(pepper=PEPPER, clock=lambda: 1_800_000_000)
    _record(log, "first")
    _record(log, "second", outcome="forbidden", error_code="forbidden: missing scope")
    records = log.recent()
    assert [r.tool for r in records] == ["second", "first"]
    newest = records[0]
    assert newest.outcome == "forbidden"
    assert newest.error_code == "forbidden: missing scope"
    assert newest.ticket == log.hash_id(TICKET)
    assert newest.subject == log.hash_id(SUBJECT)
    assert newest.arg_names == ["limit", "query"]
    assert newest.duration_ms == 12
    assert newest.at.startswith("2027-01-15T")
    assert newest.at.endswith("+00:00")
    assert len(log.recent(limit=1)) == 1


def test_missing_ids_are_dashes() -> None:
    log = AuditLog(pepper=PEPPER)
    _record(log, ticket_id=None, subject=None, outcome="unauthenticated")
    record = log.recent()[0]
    assert record.ticket == "-"
    assert record.subject == "-"


def test_arg_names_are_capped() -> None:
    log = AuditLog(pepper=PEPPER)
    _record(log, arg_names=[f"arg{i:02d}" for i in range(30)] + ["x" * 200])
    names = log.recent()[0].arg_names
    assert len(names) == 20
    assert names == sorted(names)
    _record(log, arg_names=["y" * 200])
    assert log.recent()[0].arg_names == ["y" * 64]


def test_raw_ids_never_reach_the_database_file(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    log = AuditLog(path, pepper=PEPPER)
    _record(log)
    log.close()
    data = path.read_bytes()
    for wal in tmp_path.glob("audit.db-*"):
        data += wal.read_bytes()
    assert TICKET.encode() not in data
    assert SUBJECT.encode() not in data
    assert PEPPER not in data
    assert AuditLog(path, pepper=PEPPER).recent()[0].ticket == AuditLog(pepper=PEPPER).hash_id(TICKET)


def test_api_has_no_place_for_argument_values() -> None:
    log = AuditLog(pepper=PEPPER)
    with pytest.raises(TypeError):
        log.record(  # type: ignore[call-arg]
            ticket_id=None,
            subject=None,
            tool="t",
            arg_names=[],
            outcome="ok",
            error_code=None,
            duration_ms=1,
            arguments={"query": "secret"},
        )


def test_write_failure_is_swallowed() -> None:
    log = AuditLog(pepper=PEPPER)
    log.close()
    _record(log)  # must not raise
