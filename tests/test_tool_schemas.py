"""The security invariant: no tool takes identity (customer, store, ticket, token...) as input."""

from __future__ import annotations

import re
from typing import Any

import pytest
from mcp import Client

from shopguard.auth.principal import ALL_SCOPES
from shopguard.server import build_server
from shopguard.tools.catalog import register_catalog_tools
from shopguard.tools.compare import register_compare_tools
from shopguard.tools.orders import register_order_tools

from conftest import FakeBackend
from harness import StaticVerifier, access_token, authed_client, make_server

FORBIDDEN = {
    "customer",
    "customerid",
    "user",
    "userid",
    "account",
    "accountid",
    "store",
    "storeid",
    "saleschannel",
    "saleschannelid",
    "ticket",
    "token",
    "accesstoken",
    "auth",
    "authorization",
    "apikey",
    "session",
    "sessionid",
    "email",
}

EXPECTED_TOOLS = {"search_products", "get_product", "get_filter_values"}


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def property_names(node: Any) -> list[str]:
    """Every property name anywhere in a JSON schema, including nested objects, items and $defs."""
    names: list[str] = []
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            names.extend(props)
        for value in node.values():
            names.extend(property_names(value))
    elif isinstance(node, list):
        for item in node:
            names.extend(property_names(item))
    return names


@pytest.mark.anyio
async def test_no_identity_parameters() -> None:
    async with Client(build_server(FakeBackend())) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        for name in property_names(tool.input_schema):
            assert normalise(name) not in FORBIDDEN, f"{tool.name} takes forbidden parameter {name!r}"


def test_checker_catches_nested_names() -> None:
    schema = {"properties": {"a": {"items": {"properties": {"Customer_ID": {}}}}}, "$defs": {"X": {}}}
    assert [normalise(n) for n in property_names(schema)] == ["a", "customerid"]


@pytest.mark.anyio
async def test_tools_are_read_only_and_described() -> None:
    async with Client(build_server(FakeBackend())) as client:
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.description
        assert tool.description.strip()


ALL_TOOLS = EXPECTED_TOOLS | {"get_my_orders", "compare_products"}


@pytest.mark.anyio
async def test_no_identity_parameters_across_all_tool_modules() -> None:
    verifier = StaticVerifier({"t": access_token("t", subject="cus_a", scopes=sorted(ALL_SCOPES), jti="j1")})
    server = make_server(
        FakeBackend(), verifier, register_catalog_tools, register_order_tools, register_compare_tools
    )
    async with authed_client(server, "t") as client:
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == ALL_TOOLS
    for tool in tools:
        for name in property_names(tool.input_schema):
            assert normalise(name) not in FORBIDDEN, f"{tool.name} takes forbidden parameter {name!r}"
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.description
