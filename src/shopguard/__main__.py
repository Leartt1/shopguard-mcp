"""Command line entry point: `shopguard serve`, `ticket` and `chat` (also `python -m shopguard`)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import os
import re
import secrets
import sqlite3
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer

from shopguard.agent.loop import ShopAgent
from shopguard.agent.openai_responses import OpenAIResponsesModel
from shopguard.agent.types import AgentReply, TranscriptItem
from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import IssuedTicket, TicketIssuer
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
TICKET_REFRESH_MARGIN_SECONDS = 30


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
    _add_ticket_arguments(ticket)

    chat = sub.add_parser("chat", help="chat with the reference shopping agent (needs a running server)")
    _add_ticket_arguments(chat)
    chat.add_argument("--url", help="MCP endpoint (default: http://HOST:PORT/mcp)")
    chat.add_argument("--trace", action="store_true", help="print one line per tool call")
    return parser


def _add_ticket_arguments(parser: argparse.ArgumentParser) -> None:
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--customer", help="customer id, for example cus_0003")
    who.add_argument("--guest", action="store_true", help="an anonymous visitor (catalog only)")
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY, help="demo issuer key (PEM)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="demo database path (for a warning only)")
    parser.add_argument("--host", default="127.0.0.1", help="host of the server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port of the server (default: 8000)")
    parser.add_argument("--ttl", type=int, default=600, help="ticket lifetime in seconds (default: 600)")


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
    return issue_ticket_info_from_args(args).token


def issue_ticket_info_from_args(args: argparse.Namespace) -> IssuedTicket:
    if not 1 <= args.ttl <= MAX_TICKET_TTL:
        raise CliError(f"--ttl must be between 1 and {MAX_TICKET_TTL} seconds")
    issuer = load_issuer(args.key, host=args.host, port=args.port, ttl_seconds=args.ttl)
    if args.guest:
        return issuer.issue_guest(store=STORE)
    customer: str = args.customer
    if not _CUSTOMER_ID.fullmatch(customer):
        raise CliError("--customer must look like cus_0003")
    if args.db.exists() and not _customer_in_store(args.db, customer):
        print(f"warning: {customer} is not in the demo store at {args.db}", file=sys.stderr)
    return issuer.issue(subject=customer, store=STORE, scopes=[CATALOG_READ, ORDERS_READ_OWN])


async def chat_turns(
    session: Client,
    agent: ShopAgent,
    inputs: Iterable[str],
    *,
    transcript: list[TranscriptItem] | None = None,
) -> list[AgentReply]:
    """Run the shopper's lines through the agent in one session. An empty line ends the chat."""
    history: list[TranscriptItem] = [] if transcript is None else transcript
    replies: list[AgentReply] = []
    for line in inputs:
        if not line.strip():
            break
        replies.append(await agent.run(session, history, line.strip()))
    return replies


def _trace_lines(reply: AgentReply) -> list[str]:
    return [f"[tool] {e.name} {'error' if e.is_error else 'ok'} {e.duration_ms:.0f} ms" for e in reply.events]


def _hit_call_limit(reply: AgentReply) -> bool:
    return any(e.is_error and e.text.startswith("limit_reached") for e in reply.events)


async def run_chat(
    *,
    issue: Callable[[], IssuedTicket],
    connect: Callable[[str], AbstractAsyncContextManager[Client]],
    agent: ShopAgent,
    read_line: Callable[[], Awaitable[str | None]],
    emit: Callable[[str], None],
    trace: bool = False,
    clock: Callable[[], float] = time.time,
) -> None:
    """The chat backend: keeps one ticket and MCP session, and swaps them when they run out."""
    transcript: list[TranscriptItem] = []
    ticket = issue()
    current = contextlib.AsyncExitStack()
    session = await current.enter_async_context(connect(ticket.token))

    async def renew() -> None:
        # A session is bound to its ticket: a new ticket means a new session.
        nonlocal ticket, current, session
        # Close first: the MCP client's task scopes must exit in the order they were entered.
        await current.aclose()
        current = contextlib.AsyncExitStack()
        ticket = issue()
        session = await current.enter_async_context(connect(ticket.token))

    try:
        while True:
            line = await read_line()
            if line is None or not line.strip():
                return
            if clock() >= ticket.expires_at - TICKET_REFRESH_MARGIN_SECONDS:
                await renew()
            reply = (await chat_turns(session, agent, [line], transcript=transcript))[0]
            if trace:
                for entry in _trace_lines(reply):
                    emit(entry)
            emit(reply.text)
            if _hit_call_limit(reply):
                await renew()
    finally:
        await current.aclose()


@asynccontextmanager
async def _connect_http(url: str, token: str) -> AsyncIterator[Client]:
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=30.0) as http,
        Client(streamable_http_client(url, http_client=http)) as client,
    ):
        yield client


async def _read_stdin_line() -> str | None:
    try:
        return await asyncio.to_thread(input, "> ")
    except EOFError:
        return None


def chat_from_args(args: argparse.Namespace) -> None:
    issue_ticket_info_from_args(args)  # fail early on bad arguments, before the model is set up
    try:
        model = OpenAIResponsesModel.from_env()
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    url = args.url or _urls(args.host, args.port)[1]

    async def go() -> None:
        try:
            await run_chat(
                issue=lambda: issue_ticket_info_from_args(args),
                connect=lambda token: _connect_http(url, token),
                agent=ShopAgent(model),
                read_line=_read_stdin_line,
                emit=print,
                trace=args.trace,
            )
        finally:
            await model.aclose()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(go())


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in {"serve", "ticket", "chat", "-h", "--help"}:
        raw.insert(0, "serve")
    parser = build_parser()
    args = parser.parse_args(raw)
    try:
        if args.command == "ticket":
            print(issue_ticket_from_args(args))
            return
        if args.command == "chat":
            chat_from_args(args)
            return
        server = build_app_from_args(args)
    except CliError as exc:
        parser.error(str(exc))

    print(f"Serving on http://{args.host}:{args.port}/mcp")
    print(f"Get a ticket with: shopguard ticket --customer cus_0003 --key {args.key} --port {args.port}")
    server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
