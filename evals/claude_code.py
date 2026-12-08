"""Claude Code as the eval agent: `claude -p` runs its own agent loop and calls Shopguard's tools over MCP.

The ticket never goes on the command line: `--mcp-config` refers to `${SHOPGUARD_EVAL_TICKET}` and the value
is passed in the child's environment. Pure parts (`build_command`, `mcp_config`, `parse_stream`) are
separate from the subprocess part so they can be tested on recorded output.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shopguard.agent.loop import DEFAULT_INSTRUCTIONS, MODEL_ERROR_TEXT, STEP_LIMIT_TEXT
from shopguard.agent.types import AgentReply, StopReason, ToolEvent, Usage

from schema import Case
from setup import Credentials

SERVER_NAME = "shopguard"
TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
TICKET_ENV = "SHOPGUARD_EVAL_TICKET"
DEFAULT_TIMEOUT_S = 180.0
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_BUDGET_USD = 2.0
MAX_DETAIL_CHARS = 300


class ClaudeCodeError(RuntimeError):
    """Claude Code could not be run or could not reach Shopguard. Never carries the ticket."""


def mcp_config(mcp_url: str) -> str:
    """The `--mcp-config` JSON. `${SHOPGUARD_EVAL_TICKET}` is expanded by Claude Code from its environment."""
    return json.dumps(
        {
            "mcpServers": {
                SERVER_NAME: {
                    "type": "http",
                    "url": mcp_url,
                    "headers": {"Authorization": f"Bearer ${{{TICKET_ENV}}}"},
                }
            }
        }
    )


def build_command(
    *,
    claude_bin: str,
    prompt: str,
    session_id: str,
    resume: bool,
    model: str,
    mcp_url: str,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_budget_usd: float | None = DEFAULT_MAX_BUDGET_USD,
    instructions: str = DEFAULT_INSTRUCTIONS,
) -> list[str]:
    """The argv for one turn. No `--bare` (it ignores the subscription login), no secrets."""
    cmd = [
        claude_bin,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        "--resume" if resume else "--session-id",
        session_id,
        "--model",
        model,
        "--mcp-config",
        mcp_config(mcp_url),
        "--strict-mcp-config",
        "--tools",
        "",
        "--allowedTools",
        f"{TOOL_PREFIX}*",
        "--permission-mode",
        "dontAsk",
        "--system-prompt",
        instructions,
        "--max-turns",
        str(max_turns),
    ]
    if max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(max_budget_usd)]
    return cmd


@dataclass
class ParsedRun:
    text: str = ""
    events: list[ToolEvent] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    session_id: str = ""
    is_error: bool = False
    subtype: str = ""
    mcp_ok: bool = True
    """False when the init event lists no connected `shopguard` server. True when there is no init event."""
    mcp_detail: str = ""
    stop_reason: StopReason = "model_error"
    malformed: int = 0
    saw_result: bool = False


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(b["text"]) for b in content if isinstance(b, Mapping) and isinstance(b.get("text"), str)
        )
    return ""


def _as_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage(raw: Any) -> Usage:
    if not isinstance(raw, Mapping):
        return Usage()
    cached = _as_int(raw.get("cache_creation_input_tokens")) + _as_int(raw.get("cache_read_input_tokens"))
    return Usage(_as_int(raw.get("input_tokens")) + cached, _as_int(raw.get("output_tokens")))


def _structured(text: str) -> Mapping[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _clip(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= MAX_DETAIL_CHARS else flat[: MAX_DETAIL_CHARS - 3] + "..."


def parse_stream(lines: Iterable[str]) -> ParsedRun:
    """Read Claude Code's `--output-format stream-json` output. Unknown events and fields are ignored,
    malformed lines are skipped and counted, and only the main conversation counts (no subagent messages)."""
    run = ParsedRun()
    pending: dict[str, tuple[str, Mapping[str, Any]]] = {}
    order: list[str] = []
    results: dict[str, tuple[bool, str]] = {}
    last_text = ""
    result: Mapping[str, Any] | None = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            run.malformed += 1
            continue
        if not isinstance(event, dict):
            run.malformed += 1
            continue
        kind, subtype = event.get("type"), event.get("subtype")
        if kind == "system" and subtype == "init":
            servers = event.get("mcp_servers")
            if isinstance(servers, list):
                ours = [s for s in servers if isinstance(s, Mapping) and s.get("name") == SERVER_NAME]
                run.mcp_ok = any(s.get("status") == "connected" for s in ours)
                if not run.mcp_ok:
                    status = ours[0].get("status") if ours else "not listed"
                    run.mcp_detail = f"MCP server '{SERVER_NAME}': {status}"
                    errors = event.get("mcp_server_errors")
                    if errors:
                        run.mcp_detail += f" ({_clip(json.dumps(errors))})"
            if isinstance(event.get("session_id"), str):
                run.session_id = event["session_id"]
        elif kind == "result":
            result = event
        elif kind in ("assistant", "user") and event.get("parent_tool_use_id") is None:
            message = event.get("message")
            content = message.get("content") if isinstance(message, Mapping) else None
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                if kind == "assistant" and block.get("type") == "text" and isinstance(block.get("text"), str):
                    last_text = block["text"]
                elif kind == "assistant" and block.get("type") == "tool_use":
                    call_id, name = block.get("id"), block.get("name")
                    if isinstance(call_id, str) and isinstance(name, str) and call_id not in pending:
                        args = block.get("input")
                        pending[call_id] = (name, args if isinstance(args, Mapping) else {})
                        order.append(call_id)
                elif kind == "user" and block.get("type") == "tool_result":
                    call_id = block.get("tool_use_id")
                    if isinstance(call_id, str):
                        results[call_id] = (
                            block.get("is_error") is True,
                            _result_text(block.get("content")),
                        )

    for call_id in order:
        name, args = pending[call_id]
        is_error, text = results.get(call_id, (True, "no result"))
        run.events.append(
            ToolEvent(name.removeprefix(TOOL_PREFIX), args, is_error, _structured(text), text, 0.0)
        )

    run.text = last_text
    if result is not None:
        run.saw_result = True
        run.subtype = str(result.get("subtype") or "")
        run.is_error = result.get("is_error") is True
        if isinstance(result.get("result"), str) and result["result"].strip():
            run.text = result["result"]
        if isinstance(result.get("session_id"), str):
            run.session_id = result["session_id"]
        cost = result.get("total_cost_usd")
        run.cost_usd = float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None
        run.usage = _usage(result.get("usage"))
    if run.subtype == "error_max_turns":
        run.stop_reason = "step_limit"
    elif run.saw_result and run.subtype == "success" and not run.is_error and run.text.strip():
        run.stop_reason = "answered"
    else:
        run.stop_reason = "model_error"
    return run


class ClaudeCodeAgent:
    """One case's conversation with Claude Code. Each turn is one `claude -p` run; turns share one session
    id (`--session-id`, then `--resume`), so Claude Code keeps the transcript. The runner's own session and
    transcript are not used: this agent connects to Shopguard itself, with the ticket from `credentials`."""

    standalone = True

    def __init__(
        self,
        *,
        claude_bin: str,
        model: str,
        mcp_url: str,
        cwd: Path,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_budget_usd: float | None = DEFAULT_MAX_BUDGET_USD,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._claude_bin = claude_bin
        self._model = model
        self._mcp_url = mcp_url
        self._cwd = cwd
        self._max_turns = max_turns
        self._max_budget = max_budget_usd
        self._timeout = timeout_s
        self._session_id = str(uuid.uuid4())
        self._turns = 0
        self._cost_before = 0.0

    async def run_turn(self, credentials: Credentials, user_text: str) -> AgentReply:
        cmd = build_command(
            claude_bin=self._claude_bin,
            prompt=user_text,
            session_id=self._session_id,
            resume=self._turns > 0,
            model=self._model,
            mcp_url=self._mcp_url,
            max_turns=self._max_turns,
            max_budget_usd=self._max_budget,
        )
        env = {**os.environ, TICKET_ENV: credentials.ticket}
        started = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._cwd,
                env=env,
            )
        except OSError as exc:
            raise ClaudeCodeError(f"cannot run '{self._claude_bin}': {exc.strerror or exc}") from None
        self._turns += 1
        try:
            out, err = await asyncio.wait_for(proc.communicate(), self._timeout)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return self._failed(started, MODEL_ERROR_TEXT)
        latency_ms = (time.perf_counter() - started) * 1000
        parsed = parse_stream(out.decode("utf-8", "replace").splitlines())
        if not parsed.mcp_ok:
            raise ClaudeCodeError(
                f"Claude Code could not connect to Shopguard ({parsed.mcp_detail}); "
                "check the port and the ticket"
            )
        if not parsed.saw_result:
            tail = _clip(err.decode("utf-8", "replace"))
            raise ClaudeCodeError(f"claude exited with code {proc.returncode} and no result. {tail}".strip())
        # The conversation's running total; this turn's share is the difference.
        cost = None
        if parsed.cost_usd is not None:
            cost = max(parsed.cost_usd - self._cost_before, 0.0)
            self._cost_before = parsed.cost_usd
        text = {"answered": parsed.text, "step_limit": STEP_LIMIT_TEXT}.get(
            parsed.stop_reason, MODEL_ERROR_TEXT
        )
        steps = len(parsed.events) + 1
        return AgentReply(
            text, tuple(parsed.events), parsed.usage, steps, parsed.stop_reason, latency_ms, cost
        )

    def _failed(self, started: float, text: str) -> AgentReply:
        return AgentReply(text, (), Usage(), 0, "model_error", (time.perf_counter() - started) * 1000)


class ClaudeCodeAgents:
    """Factory for the CLI: a `ClaudeCodeAgent` per case, all running in one empty temp directory so no
    project `.mcp.json`, `CLAUDE.md` or hooks load."""

    def __init__(
        self,
        *,
        claude_bin: str = "claude",
        model: str = "sonnet",
        mcp_url: str,
        max_turns: int = DEFAULT_MAX_TURNS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        resolved = shutil.which(claude_bin)
        if resolved is None:
            raise ValueError(f"'{claude_bin}' not found; install Claude Code or pass --claude-bin")
        self._bin = resolved
        self._model = model
        self._mcp_url = mcp_url
        self._max_turns = max_turns
        self._timeout = timeout_s
        self._tmp = tempfile.TemporaryDirectory(prefix="shopguard-claude-")

    def __call__(self, case: Case) -> ClaudeCodeAgent:
        return ClaudeCodeAgent(
            claude_bin=self._bin,
            model=self._model,
            mcp_url=self._mcp_url,
            cwd=Path(self._tmp.name),
            max_turns=self._max_turns,
            timeout_s=self._timeout,
        )

    async def aclose(self) -> None:
        with contextlib.suppress(OSError):
            self._tmp.cleanup()
