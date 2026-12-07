from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from shopguard.__main__ import chat_turns, main, run_chat
from shopguard.agent.loop import ShopAgent
from shopguard.agent.scripted import ScriptedModel, ScriptedText, ScriptedToolCalls
from shopguard.agent.types import ToolCall
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.tickets import IssuedTicket
from shopguard.backends.demo import DemoStore, build_database

from harness import AuthKit, authed_client, kit_server

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> DemoStore:
    path = tmp_path_factory.mktemp("chat") / "demo.sqlite3"
    build_database(path)
    return DemoStore(path)


def lines(*texts: str | None) -> Callable[[], Awaitable[str | None]]:
    queue = list(texts)

    async def read() -> str | None:
        return queue.pop(0) if queue else None

    return read


def tool(call_id: str) -> ScriptedToolCalls:
    return ScriptedToolCalls([ToolCall(call_id, "get_filter_values", {})])


async def test_chat_turns_with_two_inputs(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([tool("c1"), ScriptedText("First."), ScriptedText("Second.")])
    async with authed_client(kit_server(store, kit), kit.customer_ticket()) as client:
        replies = await chat_turns(client, ShopAgent(model), ["Adidas shoes", "44", "", "ignored"])
    assert [r.text for r in replies] == ["First.", "Second."]
    assert [e.name for e in replies[0].events] == ["get_filter_values"]
    assert len(model.calls) == 3
    assert len(model.calls[2].transcript) == 5  # user, tool turn, result, answer, user 44


async def test_run_chat_prints_replies_and_trace(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([tool("c1"), ScriptedText("Answer.")])
    out: list[str] = []
    issued: list[IssuedTicket] = []

    def issue() -> IssuedTicket:
        scopes = [CATALOG_READ, ORDERS_READ_OWN]
        issued.append(kit.issuer.issue(subject="cus_0003", store="demo", scopes=scopes))
        return issued[-1]

    await run_chat(
        issue=issue,
        connect=lambda token: authed_client(kit_server(store, kit), token),
        agent=ShopAgent(model),
        read_line=lines("hello", "  "),
        emit=out.append,
        trace=True,
    )
    assert len(out) == 2
    assert out[0].startswith("[tool] get_filter_values ok ")
    assert out[0].endswith(" ms")
    assert out[1] == "Answer."
    assert len(issued) == 1


async def test_ticket_is_reissued_when_the_call_cap_is_hit(store: DemoStore) -> None:
    kit = AuthKit.create()
    issued: list[IssuedTicket] = []

    def issue() -> IssuedTicket:
        issued.append(kit.issuer.issue(subject="cus_0003", store="demo", scopes=[CATALOG_READ]))
        return issued[-1]

    out: list[str] = []
    model = ScriptedModel([tool("c1"), tool("c2"), ScriptedText("capped"), ScriptedText("again")])
    await run_chat(
        issue=issue,
        connect=lambda token: authed_client(kit_server(store, kit, max_calls=1), token),
        agent=ShopAgent(model),
        read_line=lines("a", "b"),
        emit=out.append,
    )
    assert out == ["capped", "again"]
    assert len(issued) == 2
    assert issued[0].token != issued[1].token


async def test_ticket_is_reissued_before_it_expires(store: DemoStore) -> None:
    kit = AuthKit.create()
    model = ScriptedModel([ScriptedText("one"), ScriptedText("two")])
    issued: list[IssuedTicket] = []

    def issue() -> IssuedTicket:
        issued.append(kit.issuer.issue_guest(store="demo"))
        return issued[-1]

    await run_chat(
        issue=issue,
        connect=lambda token: authed_client(kit_server(store, kit), token),
        agent=ShopAgent(model),
        read_line=lines("a", "b"),
        emit=lambda text: None,
        clock=lambda: issued[-1].expires_at,  # always "about to expire"
    )
    assert len(issued) == 3  # first, then one renewal per turn


def test_chat_without_api_key_names_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SHOPGUARD_MODEL", raising=False)
    with pytest.raises(SystemExit):
        main(["chat", "--guest", "--key", str(tmp_path / "k.pem")])
    assert "OPENAI_API_KEY" in capsys.readouterr().err
