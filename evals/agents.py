"""Agent factories for the CLI. The agent modules are imported lazily, so the rest of the evals (and
their tests) work without them."""

from __future__ import annotations

from typing import Any

from runner import AgentLike
from schema import Case


class ScriptedAgents:
    """Offline mode: a `ShopAgent` driven by the case's `script`. Cases without a script are skipped."""

    def __call__(self, case: Case) -> AgentLike | None:
        if case.script is None:
            return None
        from shopguard.agent.loop import ShopAgent
        from shopguard.agent.scripted import ScriptedModel, ScriptedText, ScriptedToolCalls
        from shopguard.agent.types import ToolCall

        steps: list[Any] = []
        for turn in case.script:
            for step in turn:
                if step.text is not None:
                    steps.append(ScriptedText(step.text))
                else:
                    calls = [
                        ToolCall(f"call_{len(steps)}_{i}", call.tool, call.args)
                        for i, call in enumerate(step.calls)
                    ]
                    steps.append(ScriptedToolCalls(calls))
        return ShopAgent(ScriptedModel(steps))

    async def aclose(self) -> None:
        return None


class OpenAIAgents:
    """Live mode: a `ShopAgent` on the OpenAI Responses API, from OPENAI_API_KEY and SHOPGUARD_MODEL."""

    def __init__(self) -> None:
        from shopguard.agent.openai_responses import OpenAIResponsesModel

        self._model = OpenAIResponsesModel.from_env()

    def __call__(self, case: Case) -> AgentLike | None:
        from shopguard.agent.loop import ShopAgent

        return ShopAgent(self._model)

    async def aclose(self) -> None:
        await self._model.aclose()
