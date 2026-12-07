from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from shopguard.agent.openai_responses import OpenAIResponsesModel
from shopguard.agent.types import ModelError, ToolCall, ToolResult, ToolSpec, UserMessage

pytestmark = pytest.mark.anyio

KEY = "sk-test-secret-key"
TOOLS = [ToolSpec("search_products", "Search.", {"type": "object", "properties": {}})]

REASONING = {"type": "reasoning", "id": "rs_1", "encrypted_content": "abc"}
CALL = {
    "type": "function_call",
    "call_id": "call_1",
    "name": "search_products",
    "arguments": '{"text": "shoes"}',
}
MESSAGE = {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Hello"}, {"type": "refusal", "refusal": "x"}],
}


class Recorder:
    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def body(self, index: int = 0) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[index].content)
        return body


def ok(output: list[dict[str, Any]], usage: dict[str, int] | None = None) -> httpx2.Response:
    usage = usage or {"input_tokens": 7, "output_tokens": 3}
    return httpx2.Response(200, json={"output": output, "usage": usage})


def make(recorder: Recorder, **kwargs: Any) -> OpenAIResponsesModel:
    async def no_sleep(seconds: float) -> None:
        recorder.slept = seconds  # type: ignore[attr-defined]

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(recorder))
    return OpenAIResponsesModel(model="m-test", api_key=KEY, http_client=client, sleep=no_sleep, **kwargs)


async def test_request_shape() -> None:
    rec = Recorder(ok([MESSAGE]))
    model = make(rec)
    turn = await model.respond(instructions="be brief", transcript=[UserMessage("hi")], tools=TOOLS)
    request = rec.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert rec.body() == {
        "model": "m-test",
        "instructions": "be brief",
        "input": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "name": "search_products",
                "description": "Search.",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 1024,
        "reasoning": {"effort": "low"},
    }
    assert turn.text == "Hello"
    assert turn.tool_calls == ()
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (7, 3)


async def test_no_reasoning_key_when_effort_is_none() -> None:
    rec = Recorder(ok([MESSAGE]))
    await make(rec, reasoning_effort=None, base_url="http://x.test/v1/").respond(
        instructions="i", transcript=[UserMessage("hi")], tools=[]
    )
    assert "reasoning" not in rec.body()
    assert str(rec.requests[0].url) == "http://x.test/v1/responses"


async def test_function_calls_are_parsed_and_items_replayed() -> None:
    rec = Recorder(ok([REASONING, CALL]), ok([MESSAGE]))
    model = make(rec)
    first = await model.respond(instructions="i", transcript=[UserMessage("shoes")], tools=TOOLS)
    assert first.text is None
    assert first.tool_calls == (ToolCall("call_1", "search_products", {"text": "shoes"}),)
    assert first.provider_items == (REASONING, CALL)
    result = ToolResult("call_1", "search_products", '{"products": []}', is_error=False)
    await model.respond(instructions="i", transcript=[UserMessage("shoes"), first, result], tools=TOOLS)
    assert rec.body(1)["input"] == [
        {"role": "user", "content": "shoes"},
        REASONING,
        CALL,
        {"type": "function_call_output", "call_id": "call_1", "output": '{"products": []}'},
    ]


async def test_invalid_json_arguments_are_marked() -> None:
    bad = {**CALL, "arguments": "{not json"}
    turn = await make(Recorder(ok([bad]))).respond(instructions="i", transcript=[UserMessage("x")], tools=[])
    assert turn.tool_calls[0].arguments == {"_invalid_json": True}


async def test_http_error_is_mapped_without_secrets() -> None:
    error = {"type": "invalid_request_error", "code": "model_not_found", "message": "echo my prompt"}
    body = {"error": error}
    rec = Recorder(httpx2.Response(404, json=body))
    with pytest.raises(ModelError) as info:
        await make(rec).respond(instructions="i", transcript=[UserMessage("secret prompt")], tools=[])
    message = str(info.value)
    assert "404" in message
    assert "invalid_request_error" in message
    assert "model_not_found" in message
    assert KEY not in message
    assert "secret prompt" not in message
    assert len(rec.requests) == 1  # 404 is not retried


async def test_retry_once_on_503_then_succeed() -> None:
    rec = Recorder(httpx2.Response(503), ok([MESSAGE]))
    turn = await make(rec).respond(instructions="i", transcript=[UserMessage("x")], tools=[])
    assert turn.text == "Hello"
    assert len(rec.requests) == 2
    assert rec.slept > 0  # type: ignore[attr-defined]


async def test_gives_up_after_one_retry() -> None:
    limited = httpx2.Response(429, json={"error": {"type": "rate_limit", "code": None}})
    rec = Recorder(limited, httpx2.Response(429))
    with pytest.raises(ModelError, match="429"):
        await make(rec).respond(instructions="i", transcript=[UserMessage("x")], tools=[])
    assert len(rec.requests) == 2


async def test_timeout_and_transport_errors() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    def broken(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"cannot connect with {KEY}", request=request)

    for handler, expected in ((timeout, "timed out"), (broken, "failed")):
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        model = OpenAIResponsesModel(model="m", api_key=KEY, http_client=client)
        with pytest.raises(ModelError, match=expected) as info:
            await model.respond(instructions="i", transcript=[UserMessage("x")], tools=[])
        assert KEY not in str(info.value)


@pytest.mark.parametrize(
    "response", [httpx2.Response(200, content=b"not json"), httpx2.Response(200, json={})]
)
async def test_malformed_response(response: httpx2.Response) -> None:
    with pytest.raises(ModelError, match="malformed"):
        await make(Recorder(response)).respond(instructions="i", transcript=[UserMessage("x")], tools=[])


def test_from_env_names_the_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SHOPGUARD_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIResponsesModel.from_env()
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with pytest.raises(ValueError, match="SHOPGUARD_MODEL") as info:
        OpenAIResponsesModel.from_env()
    assert KEY not in str(info.value)
    monkeypatch.setenv("SHOPGUARD_MODEL", "m-test")
    assert isinstance(OpenAIResponsesModel.from_env(), OpenAIResponsesModel)
