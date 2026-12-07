"""A model that follows a script. For tests and the eval runner's offline mode."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from shopguard.agent.types import ModelError, ModelTurn, ToolCall, ToolSpec, TranscriptItem


@dataclass(frozen=True)
class ScriptedToolCalls:
    calls: Sequence[ToolCall]


@dataclass(frozen=True)
class ScriptedText:
    text: str


@dataclass(frozen=True)
class RecordedCall:
    instructions: str
    transcript: tuple[TranscriptItem, ...]
    tools: tuple[ToolSpec, ...]


type DynamicStep = Callable[[Sequence[TranscriptItem], Sequence[ToolSpec]], ModelTurn]
type ScriptStep = ScriptedToolCalls | ScriptedText | DynamicStep


class ScriptedModel:
    def __init__(self, steps: Sequence[ScriptStep]) -> None:
        self._steps = list(steps)
        self._next = 0
        self.calls: list[RecordedCall] = []

    async def respond(
        self,
        *,
        instructions: str,
        transcript: Sequence[TranscriptItem],
        tools: Sequence[ToolSpec],
    ) -> ModelTurn:
        self.calls.append(RecordedCall(instructions, tuple(transcript), tuple(tools)))
        if self._next >= len(self._steps):
            raise ModelError("script exhausted")
        step = self._steps[self._next]
        self._next += 1
        if isinstance(step, ScriptedToolCalls):
            return ModelTurn(text=None, tool_calls=tuple(step.calls))
        if isinstance(step, ScriptedText):
            return ModelTurn(text=step.text)
        return step(transcript, tools)
