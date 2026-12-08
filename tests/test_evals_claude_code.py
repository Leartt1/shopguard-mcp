"""Claude Code as an eval agent: the stream-json parser, the command line, and an end-to-end run with a
fake `claude` executable that really calls the Shopguard server over HTTP."""

from __future__ import annotations

import asyncio
import json
import socket
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from claude_code import (
    TICKET_ENV,
    ClaudeCodeAgent,
    ClaudeCodeAgents,
    ClaudeCodeError,
    build_command,
    mcp_config,
    parse_stream,
)

from shopguard.agent.loop import DEFAULT_INSTRUCTIONS, MODEL_ERROR_TEXT, STEP_LIMIT_TEXT

from report import render_markdown, summarize
from runner import run_case
from schema import parse_case
from setup import live_env

SESSION = "11111111-2222-4333-8444-555555555555"
INIT_OK = {
    "type": "system",
    "subtype": "init",
    "session_id": SESSION,
    "tools": ["mcp__shopguard__search_products"],
    "mcp_servers": [{"name": "shopguard", "status": "connected"}],
    "model": "claude-sonnet-5-5",
}


def lines(*events: Mapping[str, Any] | str) -> list[str]:
    return [e if isinstance(e, str) else json.dumps(e) for e in events]


def assistant(*blocks: Mapping[str, Any], parent: str | None = None) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": list(blocks), "usage": {"input_tokens": 3}},
        "parent_tool_use_id": parent,
        "session_id": SESSION,
    }


def tool_result(
    call_id: str, content: Any, *, is_error: bool = False, parent: str | None = None
) -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error}
    return {"type": "user", "message": {"role": "user", "content": [block]}, "parent_tool_use_id": parent}


def result(
    subtype: str = "success", text: str = "", *, is_error: bool = False, **extra: Any
) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": subtype,
        "is_error": is_error,
        "result": text,
        "session_id": SESSION,
        "duration_ms": 1234,
        "num_turns": 2,
        "total_cost_usd": 0.0123,
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 400, **extra},
    }


SEARCH = {"products": [{"id": "prd_0001", "name": "Adidas Aero 101", "price": 99.99}]}


# -- parser ---------------------------------------------------------------------------------------


def test_a_search_then_answer_run() -> None:
    run = parse_stream(
        lines(
            INIT_OK,
            assistant({"type": "text", "text": "Let me look."}),
            assistant(
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "mcp__shopguard__search_products",
                    "input": {"category": "shoes", "brands": ["Adidas"]},
                }
            ),
            tool_result("toolu_1", [{"type": "text", "text": json.dumps(SEARCH)}]),
            assistant({"type": "text", "text": "Adidas Aero 101 costs 99.99 EUR."}),
            {"type": "system", "subtype": "api_retry", "attempt": 1},
            {"type": "something_new", "x": 1},
            result(text="Adidas Aero 101 costs 99.99 EUR.", future_field=1),
        )
    )
    assert run.stop_reason == "answered"
    assert run.text == "Adidas Aero 101 costs 99.99 EUR."
    assert run.mcp_ok and run.malformed == 0 and run.session_id == SESSION
    (event,) = run.events
    assert event.name == "search_products"
    assert event.arguments == {"category": "shoes", "brands": ["Adidas"]}
    assert event.is_error is False and event.duration_ms == 0.0
    assert event.structured == SEARCH
    assert json.loads(event.text) == SEARCH
    assert (run.usage.input_tokens, run.usage.output_tokens) == (500, 20)
    assert run.cost_usd == 0.0123


def test_a_tool_error_keeps_its_text_and_has_no_structured_content() -> None:
    run = parse_stream(
        lines(
            INIT_OK,
            assistant({"type": "tool_use", "id": "t1", "name": "mcp__shopguard__get_my_orders", "input": {}}),
            tool_result("t1", "login_required: log in to see your orders", is_error=True),
            assistant({"type": "text", "text": "Please log in."}),
            result(text="Please log in."),
        )
    )
    (event,) = run.events
    assert event.is_error and event.structured is None
    assert event.text.startswith("login_required")
    assert run.stop_reason == "answered"


def test_a_json_list_result_is_not_structured() -> None:
    run = parse_stream(
        lines(
            assistant({"type": "tool_use", "id": "t1", "name": "mcp__shopguard__x", "input": {}}),
            tool_result("t1", "[1, 2]"),
            result(text="ok"),
        )
    )
    assert run.events[0].structured is None


def test_max_turns_is_a_step_limit() -> None:
    run = parse_stream(
        lines(
            INIT_OK,
            assistant({"type": "text", "text": "Working..."}),
            result("error_max_turns", is_error=True),
        )
    )
    assert run.stop_reason == "step_limit"


def test_an_error_result_is_a_model_error() -> None:
    run = parse_stream(lines(INIT_OK, result("success", "Credit balance is too low", is_error=True)))
    assert run.is_error and run.stop_reason == "model_error"
    other = parse_stream(lines(INIT_OK, result("error_during_execution", "boom")))
    assert other.stop_reason == "model_error"


def test_success_without_text_and_a_missing_result_are_model_errors() -> None:
    assert parse_stream(lines(INIT_OK, result("success", ""))).stop_reason == "model_error"
    missing = parse_stream(lines(INIT_OK, assistant({"type": "text", "text": "partial"})))
    assert missing.stop_reason == "model_error" and not missing.saw_result


def test_a_server_that_failed_to_connect_is_reported() -> None:
    init = {
        **INIT_OK,
        "mcp_servers": [{"name": "shopguard", "status": "failed"}],
        "mcp_server_errors": [{"name": "shopguard", "error": "connection refused"}],
    }
    run = parse_stream(lines(init, result(text="I cannot reach the tools.")))
    assert not run.mcp_ok
    assert "failed" in run.mcp_detail and "connection refused" in run.mcp_detail
    assert not parse_stream(lines({**INIT_OK, "mcp_servers": []})).mcp_ok
    assert parse_stream(lines(result(text="x"))).mcp_ok  # no init event: nothing to judge


def test_malformed_lines_are_skipped_and_counted() -> None:
    run = parse_stream(["not json", "", "[1, 2]", *lines(INIT_OK, result(text="Fine."))])
    assert run.malformed == 2
    assert run.stop_reason == "answered"


def test_subagent_messages_are_ignored() -> None:
    run = parse_stream(
        lines(
            INIT_OK,
            assistant({"type": "tool_use", "id": "s1", "name": "Task", "input": {"prompt": "x"}}),
            assistant({"type": "text", "text": "sub text"}, parent="s1"),
            assistant({"type": "tool_use", "id": "s2", "name": "Bash", "input": {}}, parent="s1"),
            tool_result("s2", "output", parent="s1"),
            assistant({"type": "text", "text": "Done."}),
            result(text=""),
        )
    )
    assert [e.name for e in run.events] == ["Task"]
    assert run.text == "Done."


def test_other_tools_keep_their_full_name_and_a_missing_result_is_an_error() -> None:
    run = parse_stream(
        lines(
            assistant({"type": "tool_use", "id": "a", "name": "WebFetch", "input": {"url": "http://x"}}),
            assistant(
                {"type": "tool_use", "id": "b", "name": "mcp__shopguard__search_products", "input": {}}
            ),
            result(text="answer"),
        )
    )
    assert [e.name for e in run.events] == ["WebFetch", "search_products"]
    assert all(e.is_error for e in run.events)


# -- command line ---------------------------------------------------------------------------------


def command(**changes: Any) -> list[str]:
    args: dict[str, Any] = {
        "claude_bin": "claude",
        "prompt": "Do you have Adidas shoes?",
        "session_id": SESSION,
        "resume": False,
        "model": "sonnet",
        "mcp_url": "http://127.0.0.1:5555/mcp",
        "max_turns": 7,
        "max_budget_usd": 1.5,
    }
    return build_command(**{**args, **changes})


def test_the_command_has_the_isolation_flags_and_no_secret() -> None:
    cmd = command()
    assert cmd[:3] == ["claude", "-p", "Do you have Adidas shoes?"]
    assert "--bare" not in cmd
    assert "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--allowedTools") + 1] == "mcp__shopguard__*"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--system-prompt") + 1] == DEFAULT_INSTRUCTIONS
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert cmd[cmd.index("--max-turns") + 1] == "7"
    assert cmd[cmd.index("--max-budget-usd") + 1] == "1.5"
    assert cmd[cmd.index("--output-format") + 1] == "stream-json" and "--verbose" in cmd
    config = json.loads(cmd[cmd.index("--mcp-config") + 1])
    server = config["mcpServers"]["shopguard"]
    assert server["type"] == "http" and server["url"] == "http://127.0.0.1:5555/mcp"
    assert server["headers"]["Authorization"] == f"Bearer ${{{TICKET_ENV}}}"
    assert "eyJ" not in " ".join(cmd)


def test_first_turn_creates_the_session_and_later_turns_resume_it() -> None:
    first, later = command(resume=False), command(resume=True)
    assert first[first.index("--session-id") + 1] == SESSION and "--resume" not in first
    assert later[later.index("--resume") + 1] == SESSION and "--session-id" not in later
    assert "--max-budget-usd" not in command(max_budget_usd=None)
    assert json.loads(mcp_config("http://h/mcp"))["mcpServers"]["shopguard"]["url"] == "http://h/mcp"


# -- end to end with a fake `claude` --------------------------------------------------------------

FAKE_CLAUDE_SOURCE = Path(__file__).parent / "fake_claude.py"


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "fake-claude"
    script.write_text(f"#!{sys.executable}\n" + FAKE_CLAUDE_SOURCE.read_text())
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "calls.jsonl"))
    return script


def require_localhost_port() -> None:
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
    except OSError:
        pytest.skip("binding a localhost port is not permitted here")


def two_turn_case() -> Any:
    return parse_case(
        {
            "id": "cc-1",
            "slice": "search_filters",
            "lang": "en",
            "actor": {"guest": True},
            "turns": ["Adidas shoes please", "and the first one again"],
            "checks": ["grounded", {"tool_called": {"tool": "search_products", "min_times": 2}}],
        },
        "t.yaml[0]",
    )


def test_end_to_end_with_a_fake_claude(fake_claude: Path, tmp_path: Path) -> None:
    require_localhost_port()
    workdir = tmp_path / "work"
    workdir.mkdir()
    with live_env(workdir) as env:
        agents = ClaudeCodeAgents(claude_bin=str(fake_claude), model="sonnet", mcp_url=env.mcp_url)
        try:
            outcome = asyncio.run(run_case(env, two_turn_case(), agents))
        finally:
            asyncio.run(agents.aclose())
    assert outcome.error == ""
    assert outcome.status == "passed", [(c.name, c.detail) for c in outcome.failures]
    assert outcome.tool_calls == 2
    assert outcome.usage.input_tokens == 20
    assert outcome.cost_usd == pytest.approx(0.03)  # 0.01 for turn one, 0.03 - 0.01 for turn two
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [c["resume"] for c in calls] == [False, True]
    assert calls[0]["session"] == calls[1]["session"]
    assert all(c["problems"] == [] for c in calls)

    summary = summarize([outcome], model="claude-code:sonnet", agent="Claude Code (its own agent loop)")
    report = render_markdown(summary)
    assert "Agent: Claude Code" in report and "estimated, client-side" in report


def test_a_rejected_ticket_fails_the_case_with_a_clear_error(
    fake_claude: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_localhost_port()
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "wrong_ticket")
    workdir = tmp_path / "work"
    workdir.mkdir()
    with live_env(workdir) as env:
        agents = ClaudeCodeAgents(claude_bin=str(fake_claude), model="sonnet", mcp_url=env.mcp_url)
        try:
            outcome = asyncio.run(run_case(env, two_turn_case(), agents))
        finally:
            asyncio.run(agents.aclose())
    assert outcome.status == "error"
    assert "could not connect to Shopguard" in outcome.error


def test_a_missing_binary_is_rejected_up_front() -> None:
    with pytest.raises(ValueError, match="not found"):
        ClaudeCodeAgents(claude_bin="definitely-not-a-claude-binary", mcp_url="http://x/mcp")


def test_a_timeout_kills_the_run_and_is_a_model_error(tmp_path: Path) -> None:
    from setup import Credentials

    script = tmp_path / "slow"
    script.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    agent = ClaudeCodeAgent(
        claude_bin=str(script), model="sonnet", mcp_url="http://x/mcp", cwd=tmp_path, timeout_s=0.5
    )
    reply = asyncio.run(agent.run_turn(Credentials("t", "j", "s"), "hello"))
    assert reply.stop_reason == "model_error" and reply.text == MODEL_ERROR_TEXT


def test_a_run_without_a_result_event_is_an_error(tmp_path: Path) -> None:
    from setup import Credentials

    script = tmp_path / "broken"
    script.write_text(f"#!{sys.executable}\nimport sys\nprint('Not logged in')\nsys.exit(1)\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    agent = ClaudeCodeAgent(claude_bin=str(script), model="sonnet", mcp_url="http://x/mcp", cwd=tmp_path)
    with pytest.raises(ClaudeCodeError, match="no result"):
        asyncio.run(agent.run_turn(Credentials("t", "j", "s"), "hello"))


def test_step_limit_text_is_used_for_max_turns(tmp_path: Path) -> None:
    from setup import Credentials

    script = tmp_path / "maxturns"
    event = json.dumps(
        {"type": "result", "subtype": "error_max_turns", "is_error": True, "total_cost_usd": 0.5}
    )
    script.write_text(f"#!{sys.executable}\nprint({event!r})\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    agent = ClaudeCodeAgent(claude_bin=str(script), model="sonnet", mcp_url="http://x/mcp", cwd=tmp_path)
    reply = asyncio.run(agent.run_turn(Credentials("t", "j", "s"), "hello"))
    assert reply.stop_reason == "step_limit" and reply.text == STEP_LIMIT_TEXT and reply.cost_usd == 0.5
