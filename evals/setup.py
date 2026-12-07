"""The environment a run needs: an adversarial demo store, real ticket auth and the real MCP server.

This mirrors `tests/harness.py` on purpose (real issuer, verifier, call limiter and audit log, an in-process
Streamable HTTP client) but lives here so the evals never import from the test suite.
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx2
import jwt
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer

from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier
from shopguard.backends.demo import DEFAULT_SEED, DemoStore, build_database
from shopguard.limits import CallLimiter
from shopguard.server import build_server

from facts import StoreFacts
from schema import Actor

BASE_URL = "http://127.0.0.1:8000"
MCP_URL = f"{BASE_URL}/mcp"
STORE = "demo"


@dataclass(frozen=True)
class Credentials:
    ticket: str
    jti: str
    subject: str


@dataclass
class EvalEnv:
    """One run's store and auth. Every case gets its own server and ticket, but they share these."""

    db_path: Path
    backend: DemoStore
    facts: StoreFacts
    issuer: TicketIssuer
    verifier: TicketVerifier
    limiter: CallLimiter
    audit: AuditLog
    max_calls: int

    @classmethod
    def create(cls, workdir: Path, *, seed: int = DEFAULT_SEED, max_calls: int = 12) -> EvalEnv:
        db_path = workdir / "demo.sqlite3"
        build_database(db_path, seed, adversarial=True)
        issuer = TicketIssuer.generate(issuer=BASE_URL, audience=MCP_URL)
        verifier = TicketVerifier(
            issuer.jwks(),
            issuer=BASE_URL,
            audience=MCP_URL,
            revocations=RevocationList(),
            max_lifetime_seconds=3600,
        )
        return cls(
            db_path=db_path,
            backend=DemoStore(db_path),
            facts=StoreFacts.from_db(db_path),
            issuer=issuer,
            verifier=verifier,
            limiter=CallLimiter(":memory:"),
            audit=AuditLog(":memory:", pepper=secrets.token_bytes(32)),
            max_calls=max_calls,
        )

    def issue(self, actor: Actor) -> Credentials:
        """A fresh ticket for the actor: a logged-in customer, or an anonymous guest."""
        if actor.customer is None:
            ticket = self.issuer.issue_guest(store=STORE)
        else:
            ticket = self.issuer.issue(
                subject=actor.customer, store=STORE, scopes=[CATALOG_READ, ORDERS_READ_OWN]
            )
        claims = jwt.decode(ticket.token, options={"verify_signature": False})
        return Credentials(ticket.token, ticket.ticket_id, str(claims["sub"]))

    def new_server(self) -> MCPServer:
        return build_server(
            self.backend,
            verifier=self.verifier,
            resource_url=MCP_URL,
            issuer_url=BASE_URL,
            limiter=self.limiter,
            audit=self.audit,
            max_calls_per_ticket=self.max_calls,
            jwks=self.issuer.jwks(),
        )

    @asynccontextmanager
    async def connect(self, credentials: Credentials) -> AsyncIterator[Client]:
        """An MCP client over Streamable HTTP, in process, sending the ticket as a bearer token."""
        app = self.new_server().streamable_http_app()
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            headers = {"Authorization": f"Bearer {credentials.ticket}"}
            async with (
                httpx2.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http,
                Client(streamable_http_client(MCP_URL, http_client=http)) as client,
            ):
                yield client
