"""The security invariant: no tool takes identity (customer, store, ticket, token...) as input."""

from __future__ import annotations

import re
from typing import Any

import pytest
from mcp.types import Tool

from shopguard.auth.principal import ALL_SCOPES
from shopguard.guard import TOOL_SCOPES

from conftest import FakeBackend
from harness import customer_client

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


async def list_real_tools() -> list[Tool]:
    async with customer_client(FakeBackend()) as client:
        return (await client.list_tools()).tools


@pytest.mark.anyio
async def test_no_identity_parameters() -> None:
    for tool in await list_real_tools():
        for name in property_names(tool.input_schema):
            assert normalise(name) not in FORBIDDEN, f"{tool.name} takes forbidden parameter {name!r}"


def test_checker_catches_nested_names() -> None:
    schema = {"properties": {"a": {"items": {"properties": {"Customer_ID": {}}}}}, "$defs": {"X": {}}}
    assert [normalise(n) for n in property_names(schema)] == ["a", "customerid"]


ALL_TOOLS = {"search_products", "get_product", "get_filter_values", "get_my_orders", "compare_products"}


@pytest.mark.anyio
async def test_tools_are_read_only_and_described() -> None:
    tools = await list_real_tools()
    assert {t.name for t in tools} == ALL_TOOLS
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.description
        assert tool.description.strip()


@pytest.mark.anyio
async def test_no_identity_parameters_across_all_tool_modules() -> None:
    tools = await list_real_tools()
    assert {t.name for t in tools} == ALL_TOOLS
    for tool in tools:
        for name in property_names(tool.input_schema):
            assert normalise(name) not in FORBIDDEN, f"{tool.name} takes forbidden parameter {name!r}"
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.description


@pytest.mark.anyio
async def test_every_registered_tool_has_a_scope() -> None:
    tools = await list_real_tools()
    assert {t.name for t in tools} <= set(TOOL_SCOPES)
    assert set(TOOL_SCOPES) <= {t.name for t in tools}
    assert set(TOOL_SCOPES.values()) <= ALL_SCOPES
