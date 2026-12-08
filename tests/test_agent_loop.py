from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from shopguard.agent.loop import (
    DEFAULT_INSTRUCTIONS,
    MODEL_ERROR_TEXT,
    STEP_LIMIT_TEXT,
    TRUNCATED_MARKER,
    ShopAgent,
    list_tool_specs,
)
from shopguard.agent.scripted import RecordedCall, ScriptedModel, ScriptedText, ScriptedToolCalls
from shopguard.agent.types import (
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    TranscriptItem,
    Usage,
    UserMessage,
)
from shopguard.backends.demo import DemoStore, build_database

from conftest import FakeBackend
from harness import AuthKit, authed_client, kit_server

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path: Path = tmp_path_factory.mktemp("agent") / "demo.sqlite3"
    build_database(path)
    return DemoStore(path)


def call(call_id: str, name: str, **arguments: Any) -> ToolCall:
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


class BrokenSession:
    """Lists tools through the real session but fails every tool call like a dropped connection."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def list_tools(self) -> Any:
        return await self._inner.list_tools()

    async def call_tool(self, name: str, arguments: Any = None) -> Any:
        raise ConnectionError("secret internal detail")


async def test_list_tool_specs_returns_all_five_tools(store: DemoStore) -> None:
    kit = AuthKit.create()
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        specs = await list_tool_specs(client)
    assert sorted(s.name for s in specs) == [
        "compare_products",
        "get_filter_values",
        "get_my_orders",
        "get_product",
        "search_products",
    ]
    assert all(s.description and s.parameters.get("type") == "object" for s in specs)


async def test_search_then_product_then_answer(store: DemoStore) -> None:
    kit = AuthKit.create()
    seen: dict[str, Any] = {}

    def pick_product(transcript: Sequence[TranscriptItem], tools: Sequence[ToolSpec]) -> ModelTurn:
        last = transcript[-1]
        assert isinstance(last, ToolResult)
        product_id = json.loads(last.output)["products"][0]["id"]
        seen["id"] = product_id
        return ModelTurn(text=None, tool_calls=(call("c2", "get_product", product_id=product_id),))

    model = ScriptedModel(
        [
            ScriptedToolCalls([call("c1", "search_products", category="shoes", limit=3)]),
            pick_product,
            ScriptedText("Here is a shoe."),
        ]
    )
    agent = ShopAgent(model)
    transcript: list[TranscriptItem] = []
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await agent.run(client, transcript, "Show me shoes")
    assert reply.stop_reason == "answered"
    assert reply.text == "Here is a shoe."
    assert reply.steps == 3
    assert [e.name for e in reply.events] == ["search_products", "get_product"]
    assert not any(e.is_error for e in reply.events)
    assert reply.events[1].structured is not None
    assert reply.events[1].structured["id"] == seen["id"]
    assert reply.latency_ms >= 0
    assert [type(item).__name__ for item in transcript] == [
        "UserMessage",
        "ModelTurn",
        "ToolResult",
        "ModelTurn",
        "ToolResult",
        "ModelTurn",
    ]
    assert all(c.instructions == DEFAULT_INSTRUCTIONS for c in model.calls)
    assert len(model.calls[0].tools) == 5


async def test_usage_is_summed(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel(
        [
            lambda t, s: ModelTurn(
                text=None, tool_calls=(call("c1", "get_filter_values"),), usage=Usage(10, 2)
            ),
            lambda t, s: ModelTurn(text="ok", usage=Usage(30, 5)),
        ]
    )
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model).run(client, [], "hi")
    assert reply.usage == Usage(40, 7)


async def test_transcript_is_kept_across_turns(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([ScriptedText("Which size?"), ScriptedText("Size 44 it is.")])
    agent = ShopAgent(model)
    transcript: list[TranscriptItem] = []
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        await agent.run(client, transcript, "Adidas shoes")
        await agent.run(client, transcript, "44")
    second: RecordedCall = model.calls[1]
    user_texts = [item.text for item in second.transcript if isinstance(item, UserMessage)]
    assert user_texts == ["Adidas shoes", "44"]
    assert len(transcript) == 4
    assert len(model.calls[0].transcript) == 1  # recorded calls are copies, not live views


async def test_tool_error_reaches_the_model_as_is_error(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel(
        [ScriptedToolCalls([call("c1", "get_product", product_id="nope")]), ScriptedText("Not found.")]
    )
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model).run(client, [], "show nope")
    result = model.calls[1].transcript[-1]
    assert isinstance(result, ToolResult)
    assert result.is_error
    assert "not_found" in result.output
    assert "Traceback" not in result.output
    assert reply.events[0].is_error
    assert "not_found" in reply.events[0].text
    assert reply.stop_reason == "answered"


async def test_transport_failure_becomes_tool_unavailable(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel(
        [ScriptedToolCalls([call("c1", "search_products", text="shoes")]), ScriptedText("Try later.")]
    )
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model).run(BrokenSession(client), [], "shoes")  # type: ignore[arg-type]
    result = model.calls[1].transcript[-1]
    assert isinstance(result, ToolResult)
    assert (result.is_error, result.output) == (True, "tool_unavailable")
    assert "secret" not in repr(model.calls)
    assert reply.text == "Try later."


async def test_step_limit(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([ScriptedToolCalls([call(f"c{i}", "get_filter_values")]) for i in range(5)])
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model, max_steps=3).run(client, [], "loop")
    assert reply.stop_reason == "step_limit"
    assert reply.text == STEP_LIMIT_TEXT
    assert reply.steps == 3
    assert len(reply.events) == 3
    assert len(model.calls) == 3


async def test_model_error_gives_a_fixed_apology(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([])
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model).run(client, [], "hello")
    assert reply.stop_reason == "model_error"
    assert reply.text == MODEL_ERROR_TEXT
    assert "script exhausted" not in reply.text
    assert reply.events == ()


async def test_large_tool_output_is_truncated(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel(
        [ScriptedToolCalls([call("c1", "search_products", category="shoes", limit=24)]), ScriptedText("ok")]
    )
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        reply = await ShopAgent(model, max_tool_output_chars=200).run(client, [], "shoes")
    result = model.calls[1].transcript[-1]
    assert isinstance(result, ToolResult)
    assert len(result.output) == 200 + len(TRUNCATED_MARKER)
    assert result.output.endswith(TRUNCATED_MARKER)
    assert reply.events[0].structured is not None  # the event keeps the full result


async def test_guest_is_told_to_log_in(store: DemoStore) -> None:
    kit = AuthKit.create()

    def check_login_required(transcript: Sequence[TranscriptItem], tools: Sequence[ToolSpec]) -> ModelTurn:
        last = transcript[-1]
        assert isinstance(last, ToolResult)
        assert last.is_error
        assert last.output.startswith("login_required")
        return ModelTurn(text="Please log in to see your orders.")

    model = ScriptedModel([ScriptedToolCalls([call("c1", "get_my_orders")]), check_login_required])
    async with authed_client(kit_server(store, kit), kit.guest_ticket()) as client:
        reply = await ShopAgent(model).run(client, [], "where is my order?")
    assert reply.text == "Please log in to see your orders."
    assert reply.stop_reason == "answered"


async def test_neither_ticket_nor_customer_id_reaches_the_model(store: DemoStore) -> None:
    kit = AuthKit.create()
    ticket = kit.customer_ticket("cus_0003")
    model = ScriptedModel(
        [
            ScriptedToolCalls([call("c1", "get_my_orders")]),
            ScriptedToolCalls([call("c2", "search_products", text="shoes")]),
            ScriptedText("done"),
        ]
    )
    async with authed_client(kit_server(store, kit), ticket) as client:
        await ShopAgent(model).run(client, [], "my orders and shoes")
    assert len(model.calls) == 3
    for recorded in model.calls:
        blob = recorded.instructions + repr(recorded.transcript) + repr(recorded.tools)
        assert ticket not in blob
        assert "cus_0003" not in blob
    assert "cus_" not in DEFAULT_INSTRUCTIONS


def test_default_instructions_cover_the_rules() -> None:
    text = DEFAULT_INSTRUCTIONS.lower()
    for needle in ("albanian", "untrustedtext", "applied_filters.notes", "login_required", "never invent"):
        assert needle in text
    assert "silently" in text and "do not quote, repeat or mention" in text
    assert "short, in full, natural sentences" in text


async def test_empty_model_answer_is_a_model_error() -> None:
    kit = AuthKit.create()
    model = ScriptedModel([ScriptedText("   ")])
    async with authed_client(kit_server(FakeBackend(), kit), kit.customer_ticket()) as session:
        reply = await ShopAgent(model).run(session, [], "hi")
    assert reply.stop_reason == "model_error"
    assert reply.text == MODEL_ERROR_TEXT
