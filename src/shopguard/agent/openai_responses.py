"""A ModelClient over the OpenAI Responses API, using plain HTTP (no `openai` package)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx2

from shopguard.agent.types import (
    ModelError,
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    TranscriptItem,
    Usage,
    UserMessage,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_DELAY_SECONDS = 1.0
INVALID_JSON_ARGUMENTS: Mapping[str, Any] = {"_invalid_json": True}


def _input_items(transcript: Sequence[TranscriptItem]) -> list[Mapping[str, Any]]:
    items: list[Mapping[str, Any]] = []
    for entry in transcript:
        if isinstance(entry, UserMessage):
            items.append({"role": "user", "content": entry.text})
        elif isinstance(entry, ModelTurn):
            items.extend(entry.provider_items)
        elif isinstance(entry, ToolResult):
            items.append({"type": "function_call_output", "call_id": entry.call_id, "output": entry.output})
    return items


def _parse_arguments(raw: Any) -> Mapping[str, Any]:
    if raw in (None, ""):
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return INVALID_JSON_ARGUMENTS
    return parsed if isinstance(parsed, dict) else INVALID_JSON_ARGUMENTS


def _error_detail(response: httpx2.Response) -> str:
    """OpenAI's error type and code, if the body has them. Never the message or the request."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return ""
    if not isinstance(error, dict):
        return ""
    parts = [str(error[key]) for key in ("type", "code") if isinstance(error.get(key), str)]
    return f" ({', '.join(parts)})" if parts else ""


class OpenAIResponsesModel:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        reasoning_effort: str | None = "low",
        max_output_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        http_client: httpx2.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/responses"
        self._effort = reasoning_effort
        self._max_output_tokens = max_output_tokens
        self._client = http_client or httpx2.AsyncClient(timeout=timeout_seconds)
        self._owns_client = http_client is None
        self._sleep = sleep

    @classmethod
    def from_env(cls) -> OpenAIResponsesModel:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        model = os.environ.get("SHOPGUARD_MODEL", "")
        if not model:
            raise ValueError("SHOPGUARD_MODEL is not set (the model name to use)")
        base_url = os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        return cls(model=model, api_key=api_key, base_url=base_url)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _payload(
        self, instructions: str, transcript: Sequence[TranscriptItem], tools: Sequence[ToolSpec]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "instructions": instructions,
            "input": _input_items(transcript),
            "tools": [
                {
                    "type": "function",
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                    "strict": False,
                }
                for spec in tools
            ],
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": self._max_output_tokens,
        }
        if self._effort is not None:
            payload["reasoning"] = {"effort": self._effort}
        return payload

    async def _post(self, payload: dict[str, Any]) -> httpx2.Response:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        for attempt in (1, 2):
            try:
                response = await self._client.post(self._url, json=payload, headers=headers)
            except httpx2.TimeoutException as exc:
                raise ModelError("model request timed out") from exc
            except httpx2.HTTPError as exc:
                raise ModelError(f"model request failed ({type(exc).__name__})") from exc
            if response.status_code in RETRY_STATUSES and attempt == 1:
                await self._sleep(RETRY_DELAY_SECONDS)
                continue
            return response
        raise AssertionError("unreachable")  # pragma: no cover

    async def respond(
        self,
        *,
        instructions: str,
        transcript: Sequence[TranscriptItem],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn:
        response = await self._post(self._payload(instructions, transcript, tools))
        if not 200 <= response.status_code < 300:
            raise ModelError(f"model request failed: HTTP {response.status_code}{_error_detail(response)}")
        try:
            body = response.json()
            return self._parse(body)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ModelError("model response was malformed") from exc

    @staticmethod
    def _parse(body: Mapping[str, Any]) -> ModelTurn:
        output: list[Mapping[str, Any]] = list(body["output"])
        calls: list[ToolCall] = []
        texts: list[str] = []
        for item in output:
            kind = item.get("type")
            if kind == "function_call":
                calls.append(
                    ToolCall(
                        call_id=item["call_id"],
                        name=item["name"],
                        arguments=_parse_arguments(item.get("arguments")),
                    )
                )
            elif kind == "message":
                parts = [p["text"] for p in item.get("content", []) if p.get("type") == "output_text"]
                if parts:
                    texts.append("".join(parts))
        raw_usage = body.get("usage") or {}
        usage = Usage(int(raw_usage.get("input_tokens", 0)), int(raw_usage.get("output_tokens", 0)))
        return ModelTurn(
            text="\n".join(texts) if texts else None,
            tool_calls=tuple(calls),
            usage=usage,
            provider_items=tuple(output),
        )
