"""The real server on the real demo store, through an MCP client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from shopguard.backends.demo import DemoStore, build_database
from shopguard.server import build_server


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path = tmp_path_factory.mktemp("e2e") / "demo.sqlite3"
    build_database(path)
    return DemoStore(path)


@pytest.mark.anyio
async def test_search_then_product_keeps_variant_promise(store: DemoStore) -> None:
    """Every product a size + stock search returns really has that size in stock."""
    async with Client(build_server(store)) as client:
        search = await client.call_tool(
            "search_products", {"category": "këpucë", "size": "44", "in_stock_only": True, "limit": 24}
        )
        assert not search.is_error
        found: Any = search.structured_content
        assert found["applied_filters"]["category"] == "shoes"
        assert found["returned"] > 0
        for summary in found["products"]:
            detail = await client.call_tool("get_product", {"product_id": summary["id"]})
            assert not detail.is_error
            product: Any = detail.structured_content
            assert any(v["size"] == "44" and v["in_stock"] for v in product["variants"])
            assert product["description"]["source"] == "catalog"


@pytest.mark.anyio
async def test_unknown_brand_is_reported_not_broadened(store: DemoStore) -> None:
    async with Client(build_server(store)) as client:
        result = await client.call_tool("search_products", {"category": "shoes", "brands": ["Gucci"]})
    data: Any = result.structured_content
    assert data["total"] == 0
    assert data["applied_filters"]["notes"] == ["brand 'Gucci' is not sold in this store"]


@pytest.mark.anyio
async def test_filter_values_and_missing_product(store: DemoStore) -> None:
    async with Client(build_server(store)) as client:
        values = await client.call_tool("get_filter_values", {"category": "phones"})
        missing = await client.call_tool("get_product", {"product_id": "prd_9999"})
    data: Any = values.structured_content
    assert {b["value"] for b in data["brands"]} <= {"Samsung", "Apple", "Xiaomi", "Google", "Motorola"}
    assert data["storage"]
    assert data["sizes"] == []
    assert missing.is_error
    assert "not_found" in missing.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_tool_calls_never_write_the_database(store: DemoStore) -> None:
    before = Path(store.path).stat().st_mtime_ns
    async with Client(build_server(store)) as client:
        await client.call_tool("search_products", {"text": "'; DROP TABLE products; --"})
        await client.call_tool("search_products", {"text": "laptop", "sort": "price_desc"})
        await client.call_tool("get_filter_values", {})
    assert Path(store.path).stat().st_mtime_ns == before
