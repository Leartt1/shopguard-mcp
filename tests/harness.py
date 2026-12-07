"""Test harness: an in-process MCP server with ticket-style auth, and a client that talks to it."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

from shopguard.backends.base import StoreBackend

BASE_URL = "http://127.0.0.1:8000"
MCP_URL = f"{BASE_URL}/mcp"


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
        async with httpx2.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http:
            async with Client(streamable_http_client(MCP_URL, http_client=http)) as client:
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
