from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp.server import MCPServer

from shopguard.auth.principal import CATALOG_READ
from shopguard.backends.base import SearchQuery, StoreBackend
from shopguard.backends.demo import DemoStore, build_database
from shopguard.tools.compare import register_compare_tools

from conftest import FakeBackend
from harness import StaticVerifier, access_token, authed_client, make_server

VERIFIER = StaticVerifier({"t": access_token("t", subject="guest_x", scopes=[CATALOG_READ], jti="j1")})


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path: Path = tmp_path_factory.mktemp("compare-tool") / "demo.db"
    build_database(path)
    return DemoStore(path)


def server_for(backend: StoreBackend) -> MCPServer:
    return make_server(backend, VERIFIER, register_compare_tools)


async def compare(backend: StoreBackend, ids: list[str]) -> Any:
    async with authed_client(server_for(backend), "t") as client:
        return await client.call_tool("compare_products", {"product_ids": ids})


def row(data: Any, label: str) -> list[str | None]:
    return next(r["values"] for r in data["rows"] if r["label"] == label)


@pytest.mark.anyio
async def test_happy_path_fake_backend() -> None:
    result = await compare(FakeBackend(), ["p-002", "p-001"])
    assert not result.is_error
    data: Any = result.structured_content
    assert [p["id"] for p in data["products"]] == ["p-002", "p-001"]
    assert [r["label"] for r in data["rows"]] == ["weight", "colours", "price", "in stock"]
    assert row(data, "weight") == ["180 g", "180 g"]
    assert row(data, "colours") == ["black", "black"]
    assert row(data, "price") == ["699.00 EUR", "499.00 EUR"]
    assert row(data, "in stock") == ["yes", "yes"]


def first_ids(store: DemoStore, category: str, count: int) -> list[str]:
    result = store.search(SearchQuery(category=category, limit=count, sort="name"))
    return [p.id for p in result.products]


@pytest.mark.anyio
async def test_real_store_rows_are_union_of_specs_then_variants_then_price(store: DemoStore) -> None:
    phone, shoe = first_ids(store, "phones", 1)[0], first_ids(store, "shoes", 1)[0]
    result = await compare(store, [phone, shoe])
    assert not result.is_error
    data: Any = result.structured_content
    labels = [r["label"] for r in data["rows"]]
    spec_labels = [x for x in labels if x not in {"sizes", "colours", "storage", "price", "in stock"}]
    assert spec_labels == sorted(spec_labels)
    assert {"battery", "camera", "screen", "sole", "upper"} <= set(spec_labels)
    assert labels[-2:] == ["price", "in stock"]
    assert row(data, "upper")[0] is None
    assert row(data, "sole")[1] is not None
    assert all(len(r["values"]) == 2 for r in data["rows"])
    assert row(data, "storage")[1] is None


@pytest.mark.anyio
async def test_variant_rows_list_only_in_stock_values(store: DemoStore) -> None:
    ids = first_ids(store, "shoes", 2)
    data: Any = (await compare(store, ids)).structured_content
    for index, product_id in enumerate(ids):
        detail = store.get_product(product_id)
        assert detail is not None
        in_stock = {v.size for v in detail.variants if v.in_stock and v.size}
        cell = row(data, "sizes")[index]
        assert set(cell.split(", ")) == in_stock if cell else not in_stock


@pytest.mark.anyio
async def test_no_description_text_in_output(store: DemoStore) -> None:
    ids = first_ids(store, "laptops", 3)
    result = await compare(store, ids)
    text = str(result.structured_content) + str(result.content)
    for product_id in ids:
        detail = store.get_product(product_id)
        assert detail is not None
        assert detail.description.text not in text
    assert "description" not in text
    assert "UntrustedText" not in text


@pytest.mark.anyio
async def test_no_description_text_with_fake_backend() -> None:
    result = await compare(FakeBackend(), ["p-001", "p-002"])
    assert "A fine product." not in str(result.structured_content) + str(result.content)


@pytest.mark.anyio
async def test_duplicates_rejected() -> None:
    result = await compare(FakeBackend(), ["p-001", "p-001"])
    assert result.is_error
    assert "invalid_filter: duplicate product ids" in str(result.content)


@pytest.mark.anyio
async def test_missing_ids_are_listed() -> None:
    result = await compare(FakeBackend(), ["p-001", "nope-1", "nope-2"])
    assert result.is_error
    assert "not_found: nope-1, nope-2" in str(result.content)


@pytest.mark.anyio
async def test_invalid_id_characters_rejected() -> None:
    result = await compare(FakeBackend(), ["p-001", "p 002; DROP"])
    assert result.is_error
    assert "invalid_filter" in str(result.content)


@pytest.mark.anyio
@pytest.mark.parametrize("ids", [["p-001"], ["p-001", "p-002", "p-003", "p-004", "p-005"], []])
async def test_wrong_number_of_ids_rejected(ids: list[str]) -> None:
    result = await compare(FakeBackend(), ids)
    assert result.is_error


@pytest.mark.anyio
async def test_four_ids_are_allowed(store: DemoStore) -> None:
    result = await compare(store, first_ids(store, "tvs", 4))
    assert not result.is_error
    data: Any = result.structured_content
    assert len(data["products"]) == 4
