from __future__ import annotations

from typing import Any

import pytest
from mcp import Client

from shopguard.backends.base import InvalidFilter
from shopguard.server import INSTRUCTIONS, build_server

from conftest import PRODUCTS, FakeBackend


@pytest.mark.anyio
async def test_search_returns_structured_content() -> None:
    async with Client(build_server(FakeBackend())) as client:
        result = await client.call_tool("search_products", {"text": "phone"})
    assert not result.is_error
    data: Any = result.structured_content
    assert data["total"] == len(PRODUCTS)
    assert [p["id"] for p in data["products"]] == [p.id for p in PRODUCTS]
    assert data["applied_filters"]["text"] == "phone"


@pytest.mark.anyio
async def test_search_arguments_reach_backend() -> None:
    backend = FakeBackend()
    args = {
        "text": "phone",
        "category": "phones",
        "brands": ["Aero", "Stride"],
        "min_price": 10,
        "max_price": 500.5,
        "size": "M",
        "colour": "black",
        "storage": "128GB",
        "in_stock_only": True,
        "sort": "price_asc",
        "limit": 5,
        "offset": 2,
    }
    async with Client(build_server(backend)) as client:
        result = await client.call_tool("search_products", args)
    assert not result.is_error
    q = backend.last_query
    assert q is not None
    assert (q.text, q.category, q.brands) == ("phone", "phones", ("Aero", "Stride"))
    assert (q.min_price, q.max_price) == (10, 500.5)
    assert (q.size, q.colour, q.storage) == ("M", "black", "128GB")
    assert q.in_stock_only is True
    assert (q.sort, q.limit, q.offset) == ("price_asc", 5, 2)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "args",
    [
        {"text": "x", "limit": 25},
        {"text": "x", "limit": 0},
        {"text": "x", "min_price": -1},
        {"text": "x", "offset": 501},
        {"text": "x" * 201},
        {"text": "x", "sort": "random"},
    ],
)
async def test_invalid_arguments_rejected(args: dict[str, Any]) -> None:
    backend = FakeBackend()
    async with Client(build_server(backend)) as client:
        result = await client.call_tool("search_products", args)
    assert result.is_error
    assert backend.last_query is None


@pytest.mark.anyio
async def test_invalid_filter_maps_to_error_code() -> None:
    backend = FakeBackend()
    backend.search_error = InvalidFilter("min_price is above max_price")
    async with Client(build_server(backend)) as client:
        result = await client.call_tool("search_products", {"text": "x"})
    assert result.is_error
    text = result.content[0].text  # type: ignore[union-attr]
    assert "invalid_filter: min_price is above max_price" in text


@pytest.mark.anyio
async def test_get_product_hit() -> None:
    async with Client(build_server(FakeBackend())) as client:
        result = await client.call_tool("get_product", {"product_id": "p-001"})
    assert not result.is_error
    data: Any = result.structured_content
    assert data["id"] == "p-001"
    assert data["description"]["source"] == "catalog"
    assert data["variants"][0]["sku"] == "p-001-a"


@pytest.mark.anyio
async def test_get_product_miss() -> None:
    async with Client(build_server(FakeBackend())) as client:
        result = await client.call_tool("get_product", {"product_id": "nope"})
    assert result.is_error
    assert "not_found" in result.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
@pytest.mark.parametrize("bad", ["", "a b", "../x", "x" * 65, "p;DROP"])
async def test_bad_product_id_rejected(bad: str) -> None:
    async with Client(build_server(FakeBackend())) as client:
        result = await client.call_tool("get_product", {"product_id": bad})
    assert result.is_error
    assert "not_found" not in result.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_get_filter_values() -> None:
    async with Client(build_server(FakeBackend())) as client:
        result = await client.call_tool("get_filter_values", {"category": "phones"})
    assert not result.is_error
    data: Any = result.structured_content
    assert data["brands"][0] == {"value": "Aero", "count": 2}
    assert data["currency"] == "EUR"


@pytest.mark.anyio
async def test_unexpected_backend_error_is_hidden() -> None:
    backend = FakeBackend()
    backend.search_error = RuntimeError("secret database path /var/db")
    async with Client(build_server(backend)) as client:
        result = await client.call_tool("search_products", {"text": "x"})
    assert result.is_error
    text = result.content[0].text  # type: ignore[union-attr]
    assert "internal_error" in text
    assert "secret" not in text
    assert "/var/db" not in text


@pytest.mark.anyio
async def test_instructions_and_output_schemas() -> None:
    assert "UntrustedText" in INSTRUCTIONS
    async with Client(build_server(FakeBackend())) as client:
        tools = (await client.list_tools()).tools
    assert len(tools) == 3
    for tool in tools:
        assert tool.output_schema
