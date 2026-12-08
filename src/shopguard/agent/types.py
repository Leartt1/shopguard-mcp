"""Provider-neutral types for the reference agent.

The agent loop, the model adapters and the eval runner all speak these types, so a model provider can be
swapped without touching the loop or the evals. Nothing here knows about tickets: the agent receives an
already-authenticated MCP session from its caller (the "chat backend"), so the model never sees one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ToolSpec:
    """A tool as the model sees it: name, description and JSON-schema parameters."""

    name: str
    description: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens)


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class ModelTurn:
    """One model response: final text, tool calls, or both."""

    text: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    provider_items: tuple[Mapping[str, Any], ...] = ()
    """Opaque items the provider needs replayed on the next request (e.g. reasoning items)."""


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    output: str
    """What the model reads: the tool's JSON (structured content) or its error text."""
    is_error: bool


TranscriptItem = UserMessage | ModelTurn | ToolResult


class ModelError(RuntimeError):
    """The model provider failed (network, HTTP error, malformed response). Never carries secrets."""


class ModelClient(Protocol):
    async def respond(
        self,
        *,
        instructions: str,
        transcript: Sequence[TranscriptItem],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn: ...


@dataclass(frozen=True)
class ToolEvent:
    """One tool call as it happened, for traces and evals."""

    name: str
    arguments: Mapping[str, Any]
    is_error: bool
    structured: Mapping[str, Any] | None
    text: str
    duration_ms: float


StopReason = Literal["answered", "step_limit", "model_error"]


@dataclass(frozen=True)
class AgentReply:
    text: str
    events: tuple[ToolEvent, ...]
    usage: Usage
    steps: int
    stop_reason: StopReason
    latency_ms: float
    cost_usd: float | None = None
    """Estimated cost of this reply, when the agent knows it (Claude Code reports one). Not a bill."""
