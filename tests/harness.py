"""Test harness: an in-process MCP server with ticket-style auth, and a client that talks to it."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier
from shopguard.backends.base import StoreBackend
from shopguard.limits import CallLimiter
from shopguard.server import build_server

BASE_URL = "http://127.0.0.1:8000"
MCP_URL = f"{BASE_URL}/mcp"


@dataclass
class AuthKit:
    """Real issuer, verifier, limiter and audit log, all in memory, for tests of the full call path."""

    issuer: TicketIssuer
    verifier: TicketVerifier
    revocations: RevocationList
    limiter: CallLimiter
    audit: AuditLog

    @classmethod
    def create(cls, *, max_lifetime_seconds: int = 3600) -> AuthKit:
        issuer = TicketIssuer.generate(issuer=BASE_URL, audience=MCP_URL)
        revocations = RevocationList()
        verifier = TicketVerifier(
            issuer.jwks(),
            issuer=BASE_URL,
            audience=MCP_URL,
            revocations=revocations,
            max_lifetime_seconds=max_lifetime_seconds,
        )
        return cls(
            issuer=issuer,
            verifier=verifier,
            revocations=revocations,
            limiter=CallLimiter(":memory:"),
            audit=AuditLog(":memory:", pepper=secrets.token_bytes(32)),
        )

    def customer_ticket(self, customer: str = "cus_0003") -> str:
        return self.issuer.issue(subject=customer, store="demo", scopes=[CATALOG_READ, ORDERS_READ_OWN]).token

    def guest_ticket(self) -> str:
        return self.issuer.issue_guest(store="demo").token


def kit_server(backend: StoreBackend, kit: AuthKit, *, max_calls: int = 8) -> MCPServer:
    """The real `build_server` wired to the kit."""
    return build_server(
        backend,
        verifier=kit.verifier,
        resource_url=MCP_URL,
        issuer_url=BASE_URL,
        limiter=kit.limiter,
        audit=kit.audit,
        max_calls_per_ticket=max_calls,
        jwks=kit.issuer.jwks(),
    )


class StaticVerifier:
    """A TokenVerifier that maps fixed token strings to access tokens."""

    def __init__(self, tokens: Mapping[str, AccessToken]) -> None:
        self._tokens = dict(tokens)

    async def verify_token(self, token: str) -> AccessToken | None:
        return self._tokens.get(token)


def access_token(
    token: str, *, subject: str, store: str = "demo", scopes: list[str], jti: str
) -> AccessToken:
    return AccessToken(
        token=token,
        client_id="test",
        scopes=scopes,
        subject=subject,
        claims={"store": store, "jti": jti, "sub": subject},
    )


def make_server(
    backend: StoreBackend,
    verifier: StaticVerifier,
    *register: Callable[[MCPServer, StoreBackend], None],
) -> MCPServer:
    server = MCPServer(
        "test",
        token_verifier=verifier,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl("http://issuer.test"),
            resource_server_url=AnyHttpUrl(MCP_URL),
            required_scopes=["catalog:read"],
            validate_token_resource=False,
        ),
    )
    for register_tools in register:
        register_tools(server, backend)
    return server


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


@asynccontextmanager
async def authed_client(server: MCPServer, token: str | None) -> AsyncIterator[Client]:
    """An MCP client over Streamable HTTP, in process, sending `token` as a bearer token."""
    app = server.streamable_http_app()
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        headers = _headers(token)
        async with (
            httpx2.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http,
            Client(streamable_http_client(MCP_URL, http_client=http)) as client,
        ):
            yield client


async def raw_status(server: MCPServer, token: str | None) -> int:
    """HTTP status of a plain tools/list request, for testing missing or invalid tokens."""
    app = server.streamable_http_app()
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url=BASE_URL) as http:
            response = await http.post(
                MCP_URL,
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={
                    **_headers(token),
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                },
            )
    return response.status_code


def customer_client(
    backend: StoreBackend, *, customer: str = "cus_0003", max_calls: int = 1000
) -> AbstractAsyncContextManager[Client]:
    """A client on the real server with a fresh customer ticket and a generous call cap."""
    kit = AuthKit.create()
    return authed_client(kit_server(backend, kit, max_calls=max_calls), kit.customer_ticket(customer))
