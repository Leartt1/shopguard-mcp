from __future__ import annotations

import stat
from pathlib import Path

import pytest

from shopguard.__main__ import CliError, build_app_from_args, build_parser, main
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier
from shopguard.backends.demo import build_database

pytestmark = pytest.mark.anyio

ISSUER = "http://127.0.0.1:8000"
RESOURCE = "http://127.0.0.1:8000/mcp"


def verifier_for(key: Path) -> TicketVerifier:
    issuer = TicketIssuer.from_pem(key.read_bytes(), issuer=ISSUER, audience=RESOURCE)
    return TicketVerifier(issuer.jwks(), issuer=ISSUER, audience=RESOURCE)


async def test_guest_ticket_is_accepted_by_the_matching_verifier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "keys" / "issuer_key.pem"
    main(["ticket", "--guest", "--key", str(key)])
    token = capsys.readouterr().out.strip()
    access = await verifier_for(key).verify_token(token)
    assert access is not None
    assert access.subject is not None
    assert access.subject.startswith("guest_")
    assert access.scopes == ["catalog:read"]
    assert stat.S_IMODE(key.stat().st_mode) == 0o600


async def test_customer_ticket_reuses_the_key_and_carries_both_scopes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "issuer_key.pem"
    main(["ticket", "--customer", "cus_0003", "--key", str(key), "--db", str(tmp_path / "none.sqlite3")])
    first = key.read_bytes()
    token = capsys.readouterr().out.strip()
    main(["ticket", "--guest", "--key", str(key)])
    assert key.read_bytes() == first
    access = await verifier_for(key).verify_token(token)
    assert access is not None
    assert access.subject == "cus_0003"
    assert access.scopes == ["catalog:read", "orders:read:own"]


async def test_ticket_for_another_port_is_not_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "issuer_key.pem"
    main(["ticket", "--guest", "--key", str(key), "--port", "9000"])
    assert await verifier_for(key).verify_token(capsys.readouterr().out.strip()) is None


def test_unknown_customer_prints_a_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "demo.sqlite3"
    build_database(db)
    key = tmp_path / "k.pem"
    main(["ticket", "--customer", "cus_9999", "--key", str(key), "--db", str(db)])
    captured = capsys.readouterr()
    assert captured.out.strip()
    assert "cus_9999 is not in the demo store" in captured.err
    main(["ticket", "--customer", "cus_0003", "--key", str(key), "--db", str(db)])
    assert "not in the demo store" not in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["cus_3", "cus_00033", "admin", "cus_000a", "CUS_0003", "cus_0003\n"])
def test_bad_customer_ids_are_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["ticket", "--customer", bad, "--key", str(tmp_path / "k.pem")])
    assert exc.value.code == 2


@pytest.mark.parametrize("ttl", ["0", "3601"])
def test_bad_ttl_is_rejected(tmp_path: Path, ttl: str) -> None:
    with pytest.raises(SystemExit):
        main(["ticket", "--guest", "--key", str(tmp_path / "k.pem"), "--ttl", ttl])


def test_ticket_needs_exactly_one_identity(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["ticket", "--key", str(tmp_path / "k.pem")])
    with pytest.raises(SystemExit):
        main(["ticket", "--guest", "--customer", "cus_0003", "--key", str(tmp_path / "k.pem")])


def serve_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "serve",
        "--db",
        str(tmp_path / "demo.sqlite3"),
        "--key",
        str(tmp_path / "key.pem"),
        *extra,
    ]


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com", "::"])
def test_public_bind_is_refused_without_the_flag(tmp_path: Path, host: str) -> None:
    args = build_parser().parse_args(serve_args(tmp_path, "--host", host))
    with pytest.raises(CliError, match="not for production"):
        build_app_from_args(args)
    assert not (tmp_path / "demo.sqlite3").exists()
    assert not (tmp_path / "key.pem").exists()


def test_main_exits_with_usage_error_on_public_bind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(serve_args(tmp_path, "--host", "0.0.0.0"))
    assert exc.value.code == 2
    assert "--allow-public-bind" in capsys.readouterr().err


def test_old_flag_is_gone(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(serve_args(tmp_path, "--host", "0.0.0.0", "--i-know-there-is-no-auth"))


def test_loopback_builds_a_server_and_private_files(tmp_path: Path) -> None:
    args = build_parser().parse_args(serve_args(tmp_path, "--max-calls", "3"))
    server = build_app_from_args(args)
    assert server.name == "shopguard"
    for name in ("key.pem", "audit_pepper.bin"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
    assert (tmp_path / "limits.sqlite3").exists()
    assert (tmp_path / "audit.sqlite3").exists()
    assert len((tmp_path / "audit_pepper.bin").read_bytes()) == 32


def test_public_bind_with_the_flag_builds(tmp_path: Path) -> None:
    args = build_parser().parse_args(serve_args(tmp_path, "--host", "0.0.0.0", "--allow-public-bind"))
    assert build_app_from_args(args).name == "shopguard"


def test_serve_is_the_default_command() -> None:
    args = build_parser().parse_args(["serve"])
    assert (args.host, args.port, args.max_calls, args.allow_public_bind) == ("127.0.0.1", 8000, 8, False)
