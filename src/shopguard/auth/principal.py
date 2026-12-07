"""The verified caller of a tool call, built from the ticket, never from tool arguments."""

from __future__ import annotations

from dataclasses import dataclass

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver.exceptions import ToolError

CATALOG_READ = "catalog:read"
ORDERS_READ_OWN = "orders:read:own"
ALL_SCOPES = frozenset({CATALOG_READ, ORDERS_READ_OWN})

GUEST_PREFIX = "guest_"
"""Subjects of guest tickets start with this. Guests never get ORDERS_READ_OWN."""


@dataclass(frozen=True)
class Principal:
    subject: str
    """Customer id, or a random guest id starting with GUEST_PREFIX."""
    store: str
    scopes: frozenset[str]
    ticket_id: str
    """The ticket's `jti`. Call limits and audit records are keyed by it."""

    @property
    def is_guest(self) -> bool:
        return self.subject.startswith(GUEST_PREFIX)


def current_principal() -> Principal:
    """The principal of the request being handled. Use as `Annotated[Principal, Resolve(current_principal)]`.

    Fails closed: no verified ticket, or a ticket without the claims Shopguard needs, means the tool
    does not run.
    """
    token = get_access_token()
    if token is None or not token.subject:
        raise ToolError("unauthenticated: no valid ticket")
    claims = token.claims or {}
    store = claims.get("store")
    ticket_id = claims.get("jti")
    if not isinstance(store, str) or not store or not isinstance(ticket_id, str) or not ticket_id:
        raise ToolError("unauthenticated: ticket is missing required claims")
    return Principal(
        subject=token.subject,
        store=store,
        scopes=frozenset(token.scopes),
        ticket_id=ticket_id,
    )
