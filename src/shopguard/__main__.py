"""Command line entry point: `shopguard serve` and `shopguard ticket` (also `python -m shopguard`)."""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import os
import re
import secrets
import sqlite3
import sys
from pathlib import Path

from mcp.server import MCPServer

from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier
from shopguard.backends.demo import DEFAULT_SEED, DemoStore, build_database
from shopguard.limits import CallLimiter
from shopguard.server import build_server

STORE = "demo"
DEFAULT_KEY = Path("data/issuer_key.pem")
DEFAULT_DB = Path("data/demo.sqlite3")
MAX_TICKET_TTL = 3600
_CUSTOMER_ID = re.compile(r"^cus_[0-9]{4}$")
_PEPPER_BYTES = 32


class CliError(Exception):
    """A usage error: reported to the user without a stack trace."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _write_private(path: Path, data: bytes) -> None:
    """Create `path` with mode 0600. Fails if it already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _urls(host: str, port: int) -> tuple[str, str]:
    issuer_url = f"http://{host}:{port}"
    return issuer_url, f"{issuer_url}/mcp"


def load_issuer(key_path: Path, *, host: str, port: int, ttl_seconds: int = 600) -> TicketIssuer:
    """The demo ticket issuer. Stands in for the shop's login system. The key is made on first use."""
    issuer_url, resource_url = _urls(host, port)
    if not key_path.exists():
        seed = TicketIssuer.generate(issuer=issuer_url, audience=resource_url)
        with contextlib.suppress(FileExistsError):  # another process won the race: use its key
            _write_private(key_path, seed.private_pem())
    return TicketIssuer.from_pem(
        key_path.read_bytes(), issuer=issuer_url, audience=resource_url, ttl_seconds=ttl_seconds
    )


def load_pepper(path: Path) -> bytes:
    if not path.exists():
        with contextlib.suppress(FileExistsError):
            _write_private(path, secrets.token_bytes(_PEPPER_BYTES))
    pepper = path.read_bytes()
    if len(pepper) < _PEPPER_BYTES:
        raise CliError(f"{path} is too short to be a pepper; delete it to make a new one")
    return pepper


def _customer_in_store(db: Path, customer_id: str) -> bool:
    try:
        with contextlib.closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            row = conn.execute("SELECT 1 FROM customers WHERE id = ?", (customer_id,)).fetchone()
    except sqlite3.Error:
        return False
    return row is not None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shopguard", description="Shopguard MCP server (demo store).")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the server (default)")
    serve.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    serve.add_argument("--db", type=Path, default=DEFAULT_DB, help="demo database path")
    serve.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for the generated demo store")
    serve.add_argument("--rebuild", action="store_true", help="regenerate the demo database")
    serve.add_argument("--key", type=Path, default=DEFAULT_KEY, help="demo issuer key (PEM)")
    serve.add_argument("--max-calls", type=int, default=8, help="tool calls allowed per ticket")
    serve.add_argument(
        "--allow-public-bind",
        action="store_true",
        help="allow a non-loopback host (the demo issuer key is local and not for production)",
    )

    ticket = sub.add_parser("ticket", help="print a demo ticket")
    who = ticket.add_mutually_exclusive_group(required=True)
    who.add_argument("--customer", help="customer id, for example cus_0003")
    who.add_argument("--guest", action="store_true", help="an anonymous visitor (catalog only)")
    ticket.add_argument("--key", type=Path, default=DEFAULT_KEY, help="demo issuer key (PEM)")
    ticket.add_argument("--db", type=Path, default=DEFAULT_DB, help="demo database path (for a warning only)")
    ticket.add_argument("--host", default="127.0.0.1", help="host of the server (default: 127.0.0.1)")
    ticket.add_argument("--port", type=int, default=8000, help="port of the server (default: 8000)")
    ticket.add_argument("--ttl", type=int, default=600, help="ticket lifetime in seconds (default: 600)")
    return parser


def build_app_from_args(args: argparse.Namespace) -> MCPServer:
    """Everything `serve` does except running it. Raises CliError for bad arguments."""
    if not _is_loopback(args.host) and not args.allow_public_bind:
        raise CliError(
            f"refusing to bind {args.host}: the demo issuer key is local and not for production. "
            "Use a loopback host, or pass --allow-public-bind."
        )
    if args.max_calls < 1:
        raise CliError("--max-calls must be at least 1")

    if args.rebuild or not args.db.exists():
        args.db.parent.mkdir(parents=True, exist_ok=True)
        build_database(args.db, seed=args.seed)
        print(f"Built demo database at {args.db} (seed {args.seed})", file=sys.stderr)

    issuer_url, resource_url = _urls(args.host, args.port)
    issuer = load_issuer(args.key, host=args.host, port=args.port)
    data_dir = args.db.parent
    verifier = TicketVerifier(
        issuer.jwks(), issuer=issuer_url, audience=resource_url, revocations=RevocationList()
    )
    return build_server(
        DemoStore(args.db),
        verifier=verifier,
        resource_url=resource_url,
        issuer_url=issuer_url,
        limiter=CallLimiter(data_dir / "limits.sqlite3"),
        audit=AuditLog(data_dir / "audit.sqlite3", pepper=load_pepper(data_dir / "audit_pepper.bin")),
        max_calls_per_ticket=args.max_calls,
        jwks=issuer.jwks(),
    )


def issue_ticket_from_args(args: argparse.Namespace) -> str:
    if not 1 <= args.ttl <= MAX_TICKET_TTL:
        raise CliError(f"--ttl must be between 1 and {MAX_TICKET_TTL} seconds")
    issuer = load_issuer(args.key, host=args.host, port=args.port, ttl_seconds=args.ttl)
    if args.guest:
        return issuer.issue_guest(store=STORE).token
    customer: str = args.customer
    if not _CUSTOMER_ID.fullmatch(customer):
        raise CliError("--customer must look like cus_0003")
    if args.db.exists() and not _customer_in_store(args.db, customer):
        print(f"warning: {customer} is not in the demo store at {args.db}", file=sys.stderr)
    return issuer.issue(subject=customer, store=STORE, scopes=[CATALOG_READ, ORDERS_READ_OWN]).token


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in {"serve", "ticket", "-h", "--help"}:
        raw.insert(0, "serve")
    parser = build_parser()
    args = parser.parse_args(raw)
    try:
        if args.command == "ticket":
            print(issue_ticket_from_args(args))
            return
        server = build_app_from_args(args)
    except CliError as exc:
        parser.error(str(exc))

    print(f"Serving on http://{args.host}:{args.port}/mcp")
    print(f"Get a ticket with: shopguard ticket --customer cus_0003 --key {args.key} --port {args.port}")
    server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
