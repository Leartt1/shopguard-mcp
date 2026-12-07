from __future__ import annotations

from typing import Any

import pytest
from mcp.server import MCPServer

from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.backends.base import MAX_ORDERS, StoreBackend
from shopguard.backends.demo import DemoStore, build_database
from shopguard.tools.orders import (
    NO_ORDERS_NOTE,
    NOT_LOGGED_IN_NOTE,
    ORDER_NOT_FOUND_NOTE,
    register_order_tools,
)

from conftest import FAKE_ORDERS, FakeBackend
from harness import StaticVerifier, access_token, authed_client, make_server, raw_status

FULL = [CATALOG_READ, ORDERS_READ_OWN]
VERIFIER = StaticVerifier(
    {
        "t-a": access_token("t-a", subject="cus_a", scopes=FULL, jti="j1"),
        "t-b": access_token("t-b", subject="cus_b", scopes=FULL, jti="j2"),
        "t-guest": access_token("t-guest", subject="guest_abc", scopes=[CATALOG_READ], jti="j3"),
        "t-noscope": access_token("t-noscope", subject="cus_a", scopes=[CATALOG_READ], jti="j4"),
        "t-d1": access_token("t-d1", subject="cus_0001", scopes=FULL, jti="j5"),
        "t-d2": access_token("t-d2", subject="cus_0002", scopes=FULL, jti="j6"),
        "t-d3": access_token("t-d3", subject="cus_0003", scopes=FULL, jti="j7"),
        "t-d4": access_token("t-d4", subject="cus_0004", scopes=FULL, jti="j8"),
    }
)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path = tmp_path_factory.mktemp("orders-tool") / "demo.db"
    build_database(path)
    return DemoStore(path)


def server_for(backend: StoreBackend) -> MCPServer:
    return make_server(backend, VERIFIER, register_order_tools)


async def call(backend: StoreBackend, token: str, arguments: dict[str, Any] | None = None) -> Any:
    async with authed_client(server_for(backend), token) as client:
        return await client.call_tool("get_my_orders", arguments or {})


@pytest.mark.anyio
async def test_customer_sees_own_orders() -> None:
    result = await call(FakeBackend(), "t-a")
    assert not result.is_error
    data: Any = result.structured_content
    assert data["login_required"] is False
    assert data["note"] is None
    assert [o["order_number"] for o in data["orders"]] == ["SG-900002", "SG-900001"]


@pytest.mark.anyio
async def test_order_number_is_case_insensitive_on_real_store(store: DemoStore) -> None:
    mine = store.customer_orders("cus_0003", None)[0]
    result = await call(store, "t-d3", {"order_number": mine.order_number.lower()})
    data: Any = result.structured_content
    assert [o["order_number"] for o in data["orders"]] == [mine.order_number]


@pytest.mark.anyio
async def test_foreign_order_looks_like_missing_order(store: DemoStore) -> None:
    foreign = store.customer_orders("cus_0004", None)[0].order_number
    foreign_result = await call(store, "t-d3", {"order_number": foreign})
    missing_result = await call(store, "t-d3", {"order_number": "SG-999999"})
    assert foreign_result.structured_content == missing_result.structured_content
    data: Any = foreign_result.structured_content
    assert data["orders"] == []
    assert data["note"] == ORDER_NOT_FOUND_NOTE
    assert data["login_required"] is False
    assert foreign not in str(foreign_result.structured_content)


@pytest.mark.anyio
async def test_foreign_order_with_fake_backend() -> None:
    result = await call(FakeBackend(), "t-a", {"order_number": "SG-900003"})
    data: Any = result.structured_content
    assert data["orders"] == []
    assert data["note"] == ORDER_NOT_FOUND_NOTE


@pytest.mark.anyio
async def test_customer_without_orders(store: DemoStore) -> None:
    result = await call(store, "t-d1")
    data: Any = result.structured_content
    assert data == {"orders": [], "login_required": False, "note": NO_ORDERS_NOTE}


@pytest.mark.anyio
async def test_guest_gets_login_required_without_backend_access() -> None:
    backend = FakeBackend()
    result = await call(backend, "t-guest")
    assert not result.is_error
    data: Any = result.structured_content
    assert data == {"orders": [], "login_required": True, "note": NOT_LOGGED_IN_NOTE}
    assert backend.order_calls == []


@pytest.mark.anyio
async def test_ticket_without_orders_scope_is_forbidden() -> None:
    backend = FakeBackend()
    result = await call(backend, "t-noscope")
    assert result.is_error
    assert "forbidden: this ticket cannot read orders" in str(result.content)
    assert backend.order_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("bad", ["SG 100001", "SG-1;DROP", "x" * 33, "", "SG_100001"])
async def test_invalid_order_number_is_rejected(bad: str) -> None:
    backend = FakeBackend()
    result = await call(backend, "t-a", {"order_number": bad})
    assert result.is_error
    assert backend.order_calls == []


@pytest.mark.anyio
async def test_principal_is_not_in_the_input_schema() -> None:
    async with authed_client(server_for(FakeBackend()), "t-a") as client:
        tools = (await client.list_tools()).tools
    schema = next(t for t in tools if t.name == "get_my_orders").input_schema
    assert set(schema["properties"]) == {"order_number"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "extra",
    [
        {"principal": {"subject": "cus_b", "store": "demo", "scopes": [], "ticket_id": "x"}},
        {"customer_id": "cus_b"},
        {"principal": "cus_b", "customer_id": "cus_b"},
    ],
)
async def test_identity_arguments_cannot_change_whose_orders_are_returned(extra: dict[str, Any]) -> None:
    backend = FakeBackend()
    try:
        result = await call(backend, "t-a", extra)
    except Exception:  # the SDK may reject unknown arguments outright; that is fine too
        result = None
    if result is not None and not result.is_error:
        data: Any = result.structured_content
        assert [o["order_number"] for o in data["orders"]] == [o.order_number for o in FAKE_ORDERS["cus_a"]]
    assert {customer for customer, _ in backend.order_calls} <= {"cus_a"}


@pytest.mark.anyio
async def test_each_ticket_sees_only_its_own_orders() -> None:
    backend = FakeBackend()
    a = (await call(backend, "t-a")).structured_content
    b = (await call(backend, "t-b")).structured_content
    assert {o["order_number"] for o in a["orders"]}.isdisjoint({o["order_number"] for o in b["orders"]})
    assert [c for c, _ in backend.order_calls] == ["cus_a", "cus_b"]


@pytest.mark.anyio
async def test_list_is_capped_at_max_orders(store: DemoStore) -> None:
    result = await call(store, "t-d2")
    data: Any = result.structured_content
    assert len(data["orders"]) == MAX_ORDERS
    placed = [(o["placed_on"], o["order_number"]) for o in data["orders"]]
    assert placed == sorted(placed, reverse=True)


@pytest.mark.anyio
async def test_missing_token_is_unauthorised() -> None:
    assert await raw_status(server_for(FakeBackend()), None) == 401
    assert await raw_status(server_for(FakeBackend()), "nope") == 401
    assert await raw_status(server_for(FakeBackend()), "t-a") != 401
