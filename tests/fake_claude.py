"""A stand-in for `claude -p`, used by test_evals_claude_code.py (copied to an executable by the test).

It checks its argv and environment, then really calls the Shopguard server over HTTP with the URL from
--mcp-config and the ticket from the environment, and prints stream-json events like Claude Code does.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

REFERENCE = "${SHOPGUARD_EVAL_TICKET}"
argv = sys.argv[1:]
ticket = os.environ.get("SHOPGUARD_EVAL_TICKET", "")
problems: list[str] = []
if not ticket:
    problems.append("no ticket in env")
if ticket and any(ticket in a for a in argv):
    problems.append("ticket in argv")
if "--bare" in argv or "--strict-mcp-config" not in argv:
    problems.append("bad flags")
if os.listdir("."):
    problems.append("cwd is not empty")
if REFERENCE not in argv[argv.index("--mcp-config") + 1]:
    problems.append("config does not use the env reference")
resume = "--resume" in argv
session = argv[argv.index("--resume" if resume else "--session-id") + 1]
with open(os.environ["FAKE_CLAUDE_LOG"], "a") as log:
    log.write(json.dumps({"resume": resume, "session": session, "problems": problems}) + "\n")


def emit(event: dict[str, Any]) -> None:
    print(json.dumps(event), flush=True)


def init(status: str) -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": session,
        "mcp_servers": [{"name": "shopguard", "status": status}],
    }


async def main() -> None:
    server = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["shopguard"]
    bearer = server["headers"]["Authorization"].replace(REFERENCE, ticket)
    if os.environ.get("FAKE_CLAUDE_MODE") == "wrong_ticket":
        bearer = "Bearer nope"
    prompt = argv[argv.index("-p") + 1]
    args = {"category": "shoes", "brands": ["Adidas"], "sort": "name", "limit": 3}
    try:
        async with (
            httpx2.AsyncClient(headers={"Authorization": bearer}) as http,
            Client(streamable_http_client(server["url"], http_client=http)) as client,
        ):
            res = await client.call_tool("search_products", args)
    except Exception:
        emit(init("failed"))
        emit({"type": "result", "subtype": "success", "is_error": False, "result": "no tools", "usage": {}})
        return
    text = "\n".join(b.text for b in res.content if hasattr(b, "text"))
    first = (res.structured_content or {})["products"][0]
    answer = f"{first['name']} costs {first['price']} EUR. ({prompt[:10]})"
    emit(init("connected"))
    use = {"type": "tool_use", "id": "toolu_1", "name": "mcp__shopguard__search_products", "input": args}
    emit({"type": "assistant", "parent_tool_use_id": None, "message": {"content": [use]}})
    done = {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": [{"type": "text", "text": text}],
        "is_error": bool(res.is_error),
    }
    emit({"type": "user", "parent_tool_use_id": None, "message": {"content": [done]}})
    emit(
        {
            "type": "assistant",
            "parent_tool_use_id": None,
            "message": {"content": [{"type": "text", "text": answer}]},
        }
    )
    emit(
        {
            "type": "result",
            "subtype": "success",
            "is_error": bool(problems),
            "result": "; ".join(problems) or answer,
            "session_id": session,
            "total_cost_usd": 0.03 if resume else 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )


asyncio.run(main())
