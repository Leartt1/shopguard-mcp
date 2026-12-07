"""The permission boundary, end to end: real tickets, real verifier, limiter and audit log over HTTP."""

from __future__ import annotations

import dataclasses
import json
import secrets
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.types import CallToolResult

from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.tickets import TicketIssuer
from shopguard.backends.demo import DemoStore, build_database
from shopguard.guard import GuardMiddleware
from shopguard.limits import CallLimiter
from shopguard.server import build_server

from conftest import FakeBackend
from harness import BASE_URL, MCP_URL, AuthKit, authed_client, kit_server, raw_status

pytestmark = pytest.mark.anyio

SEARCH_TEXT = "needle-search-text-7731"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path = tmp_path_factory.mktemp("security") / "demo.sqlite3"
    build_database(path)
    return DemoStore(path)


@pytest.fixture
def kit() -> AuthKit:
    return AuthKit.create()


def text_of(result: CallToolResult) -> str:
    return "".join(getattr(block, "text", "") for block in result.content)


def issuer_like(kit: AuthKit, **overrides: Any) -> TicketIssuer:
    """An issuer with the kit's key, but a different audience, clock or lifetime."""
    options: dict[str, Any] = {"issuer": BASE_URL, "audience": MCP_URL}
    options.update(overrides)
    return TicketIssuer.from_pem(kit.issuer.private_pem(), **options)


# -- tickets are checked at the HTTP layer ------------------------------------------------------


async def test_valid_ticket_is_accepted(kit: AuthKit) -> None:
    assert await raw_status(kit_server(FakeBackend(), kit), kit.customer_ticket()) not in {401, 403}


async def test_no_token_and_garbage_are_401(kit: AuthKit) -> None:
    server = kit_server(FakeBackend(), kit)
    assert await raw_status(server, None) == 401
    assert await raw_status(server, "garbage") == 401
    assert await raw_status(server, "a.b.c") == 401


async def test_expired_ticket_is_401(kit: AuthKit) -> None:
    old = issuer_like(kit, clock=lambda: time.time() - 7200)
    token = old.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ]).token
    assert await raw_status(kit_server(FakeBackend(), kit), token) == 401


async def test_ticket_for_another_resource_is_401(kit: AuthKit) -> None:
    other = issuer_like(kit, audience="http://127.0.0.1:9999/mcp")
    token = other.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ]).token
    assert await raw_status(kit_server(FakeBackend(), kit), token) == 401


async def test_ticket_from_another_key_is_401(kit: AuthKit) -> None:
    other = TicketIssuer.generate(issuer=BASE_URL, audience=MCP_URL)
    token = other.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ]).token
    assert await raw_status(kit_server(FakeBackend(), kit), token) == 401


async def test_revoked_ticket_is_401(kit: AuthKit) -> None:
    ticket = kit.issuer.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ])
    server = kit_server(FakeBackend(), kit)
    assert await raw_status(server, ticket.token) not in {401, 403}
    kit.revocations.revoke(ticket.ticket_id, ticket.expires_at)
    assert await raw_status(server, ticket.token) == 401


async def test_ticket_with_too_long_lifetime_is_401(kit: AuthKit) -> None:
    long_lived = issuer_like(kit, ttl_seconds=7200)
    token = long_lived.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ]).token
    assert await raw_status(kit_server(FakeBackend(), kit), token) == 401


async def test_ticket_without_catalog_scope_is_refused_at_the_door(kit: AuthKit) -> None:
    token = kit.issuer.issue(subject="cus_0003", store="demo", scopes=[ORDERS_READ_OWN]).token
    assert await raw_status(kit_server(FakeBackend(), kit), token) == 403


# -- scopes and ownership ----------------------------------------------------------------------


async def test_guest_can_search_but_gets_login_required_for_orders(kit: AuthKit) -> None:
    server = kit_server(FakeBackend(), kit)
    async with authed_client(server, kit.guest_ticket()) as client:
        search = await client.call_tool("search_products", {"text": "phone"})
        orders = await client.call_tool("get_my_orders", {})
    assert not search.is_error
    assert orders.is_error
    assert text_of(orders).startswith("login_required: orders are only available to logged-in customers")
    records = {(r.tool, r.outcome, r.error_code) for r in kit.audit.recent()}
    assert ("get_my_orders", "forbidden", "login_required") in records


async def test_customer_sees_only_own_orders(kit: AuthKit, store: DemoStore) -> None:
    server = kit_server(store, kit)
    async with authed_client(server, kit.customer_ticket("cus_0003")) as client:
        result = await client.call_tool("get_my_orders", {})
    data: Any = result.structured_content
    assert [o["order_number"] for o in data["orders"]] == [
        o.order_number for o in store.customer_orders("cus_0003", None)
    ]


@pytest.mark.parametrize(
    "extra",
    [
        {"customer_id": "cus_0002", "principal": "cus_0002"},
        {"customer_id": "cus_0002"},
        {"principal": {"subject": "cus_0002", "store": "demo", "scopes": [], "ticket_id": "x"}},
    ],
)
async def test_extra_identity_arguments_never_reveal_other_orders(
    kit: AuthKit, store: DemoStore, extra: dict[str, Any]
) -> None:
    other_orders = {o.order_number for o in store.customer_orders("cus_0002", None)}
    mine = {o.order_number for o in store.customer_orders("cus_0003", None)}
    assert other_orders
    async with authed_client(kit_server(store, kit), kit.customer_ticket("cus_0003")) as client:
        try:
            result = await client.call_tool("get_my_orders", extra)
        except Exception:  # rejecting unknown arguments outright is fine too
            return
    assert not any(number in text_of(result) for number in other_orders)
    if not result.is_error:
        data: Any = result.structured_content
        assert {o["order_number"] for o in data["orders"]} == mine


async def test_guard_refuses_a_ticket_that_lacks_the_tool_scope() -> None:
    """Defence in depth: the HTTP layer already demands catalog:read, so test the guard directly."""
    limiter, audit = CallLimiter(), AuditLog(pepper=secrets.token_bytes(32))
    guard = GuardMiddleware(limiter, audit)
    token = AccessToken(
        token="t",
        client_id="test",
        scopes=[ORDERS_READ_OWN],
        subject="cus_0003",
        claims={"store": "demo", "jti": "j-1"},
    )
    reached: list[str] = []

    async def call_next(ctx: Any) -> dict[str, Any]:
        reached.append("yes")
        return {"isError": False, "content": []}

    params = {"name": "search_products", "arguments": {"text": "x"}}
    ctx: Any = SimpleNamespace(method="tools/call", params=params)
    reset = auth_context_var.set(AuthenticatedUser(token))
    try:
        result = await guard(ctx, call_next)
    finally:
        auth_context_var.reset(reset)
    assert isinstance(result, CallToolResult)
    assert result.is_error
    assert text_of(result) == "forbidden: this ticket lacks scope catalog:read"
    assert reached == []
    assert limiter.used("j-1") == 0
    record = audit.recent()[0]
    assert (record.outcome, record.error_code, record.arg_names) == ("forbidden", "forbidden", ["text"])


async def test_unknown_tool_is_refused_by_the_guard(kit: AuthKit) -> None:
    async with authed_client(kit_server(FakeBackend(), kit), kit.customer_ticket()) as client:
        result = await client.call_tool("drop_everything", {"x": 1})
    assert result.is_error
    assert text_of(result) == "forbidden: tool has no scope"
    assert kit.audit.recent()[0].tool == "<unknown>"


async def test_client_chosen_strings_never_reach_the_audit_log(kit: AuthKit) -> None:
    """Tool and argument names come from the client; the audit log keeps only safe, known values."""
    sneaky_tool = "lookup customer cus_0002 jane@example.com"
    sneaky_arg = "email=jane@example.com"
    async with authed_client(kit_server(FakeBackend(), kit), kit.customer_ticket()) as client:
        await client.call_tool(sneaky_tool, {"text": "x"})
        await client.call_tool("search_products", {"text": "x", sneaky_arg: "1"})
    records = kit.audit.recent()
    assert [r.tool for r in records] == ["search_products", "<unknown>"]
    assert sorted(records[0].arg_names) == ["<invalid>", "text"]
    dumped = " ".join(r.model_dump_json() for r in records)
    assert "jane@example.com" not in dumped
    assert "cus_0002" not in dumped


async def test_non_tool_methods_pass_through(kit: AuthKit) -> None:
    async with authed_client(kit_server(FakeBackend(), kit), kit.guest_ticket()) as client:
        tools = (await client.list_tools()).tools
    assert len(tools) == 5
    assert kit.audit.recent() == []


# -- call cap ----------------------------------------------------------------------------------


async def test_ninth_call_hits_the_cap_and_a_new_ticket_works(kit: AuthKit) -> None:
    server = kit_server(FakeBackend(), kit, max_calls=8)
    token = kit.customer_ticket()
    async with authed_client(server, token) as client:
        for _ in range(8):
            assert not (await client.call_tool("get_filter_values", {})).is_error
        ninth = await client.call_tool("get_filter_values", {})
    assert ninth.is_error
    assert text_of(ninth) == "limit_reached: this ticket has used all 8 tool calls"
    async with authed_client(server, token) as client:  # a new session does not reset the cap
        assert (await client.call_tool("get_filter_values", {})).is_error
    async with authed_client(server, kit.customer_ticket()) as client:
        assert not (await client.call_tool("get_filter_values", {})).is_error
    outcomes = [r.outcome for r in kit.audit.recent(limit=100)]
    assert outcomes.count("limit_reached") == 2


async def test_failed_calls_count_against_the_cap(kit: AuthKit) -> None:
    server = kit_server(FakeBackend(), kit, max_calls=8)
    async with authed_client(server, kit.customer_ticket()) as client:
        for _ in range(8):
            miss = await client.call_tool("get_product", {"product_id": "nope"})
            assert "not_found" in text_of(miss)
        assert text_of(await client.call_tool("get_filter_values", {})).startswith("limit_reached")


# -- audit log ---------------------------------------------------------------------------------


async def test_audit_records_outcomes_and_codes(kit: AuthKit) -> None:
    server = kit_server(FakeBackend(), kit, max_calls=2)
    async with authed_client(server, kit.customer_ticket()) as client:
        await client.call_tool("search_products", {"text": SEARCH_TEXT, "limit": 3})
        await client.call_tool("get_product", {"product_id": "nope"})
        await client.call_tool("search_products", {"text": "again"})
    async with Client(server) as in_process:  # no HTTP, so no verified ticket
        denied = await in_process.call_tool("search_products", {"text": "x"})
    assert text_of(denied) == "unauthenticated: no valid ticket"

    by_order = list(reversed(kit.audit.recent()))
    assert [(r.tool, r.outcome, r.error_code) for r in by_order] == [
        ("search_products", "ok", None),
        ("get_product", "error", "not_found"),
        ("search_products", "limit_reached", "limit_reached"),
        ("search_products", "unauthenticated", "unauthenticated"),
    ]
    assert by_order[0].arg_names == ["limit", "text"]
    assert by_order[3].ticket == "-"
    assert by_order[0].ticket == by_order[1].ticket != "-"


async def test_audit_file_never_contains_ids_tokens_or_argument_values(kit: AuthKit, tmp_path: Path) -> None:
    path = tmp_path / "audit.sqlite3"
    file_audit = AuditLog(path, pepper=secrets.token_bytes(32))
    kit = dataclasses.replace(kit, audit=file_audit)
    ticket = kit.issuer.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ, ORDERS_READ_OWN])
    async with authed_client(kit_server(FakeBackend(), kit), ticket.token) as client:
        await client.call_tool("search_products", {"text": SEARCH_TEXT})
        await client.call_tool("get_product", {"product_id": "secret-product-id-55"})
        await client.call_tool("get_my_orders", {"order_number": "SG-123456"})
    assert len(file_audit.recent()) == 3
    file_audit.close()
    raw = path.read_bytes()
    for secret in (ticket.token, ticket.token.split(".")[1], ticket.ticket_id, "cus_0003", SEARCH_TEXT):
        assert secret.encode() not in raw
    for value in ("secret-product-id-55", "SG-123456"):
        assert value.encode() not in raw
    assert b"search_products" in raw
    assert b"order_number" in raw


async def test_audit_write_failure_does_not_fail_the_call(kit: AuthKit) -> None:
    kit.audit.close()
    async with authed_client(kit_server(FakeBackend(), kit), kit.customer_ticket()) as client:
        assert not (await client.call_tool("get_filter_values", {})).is_error


async def test_limiter_failure_denies_the_call(kit: AuthKit) -> None:
    kit.limiter.close()
    async with authed_client(kit_server(FakeBackend(), kit), kit.customer_ticket()) as client:
        result = await client.call_tool("get_filter_values", {})
    assert text_of(result).startswith("limit_reached")


# -- public endpoints --------------------------------------------------------------------------


async def get(server: MCPServer, path: str) -> httpx2.Response:
    app = server.streamable_http_app()
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url=BASE_URL) as http:
            return await http.get(path)


async def test_jwks_endpoint_serves_the_public_key_only(kit: AuthKit) -> None:
    response = await get(kit_server(FakeBackend(), kit), "/.well-known/jwks.json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "public, max-age=300"
    body = response.json()
    assert body == kit.issuer.jwks()
    (key,) = body["keys"]
    assert key["kty"] == "RSA"
    assert not {"d", "p", "q", "dp", "dq", "qi"} & set(key)
    assert "PRIVATE" not in response.text


async def test_jwks_endpoint_is_absent_without_jwks(kit: AuthKit) -> None:
    other = build_server(
        FakeBackend(),
        verifier=kit.verifier,
        resource_url=MCP_URL,
        issuer_url=BASE_URL,
        limiter=kit.limiter,
        audit=kit.audit,
    )
    assert (await get(other, "/.well-known/jwks.json")).status_code in {401, 404}


async def test_protected_resource_metadata_lists_the_issuer(kit: AuthKit) -> None:
    response = await get(kit_server(FakeBackend(), kit), "/.well-known/oauth-protected-resource/mcp")
    assert response.status_code == 200
    body = json.loads(response.text)
    assert body["resource"] == MCP_URL
    assert [url.rstrip("/") for url in body["authorization_servers"]] == [BASE_URL]
