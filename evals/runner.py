"""Runs cases: one fresh ticket, server and transcript per case, then the checks."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, TextIO, TypeGuard, cast

from mcp import Client

from shopguard.agent.types import AgentReply, TranscriptItem, Usage

from checks import BASELINE_CHECKS, CheckResult, Evidence, Secrets, run_checks
from schema import Case, CheckSpec, Step
from setup import Credentials, EvalEnv
from templates import resolve_value

Status = Literal["passed", "failed", "skipped", "error"]
MAX_ERROR_CHARS = 200


class AgentLike(Protocol):
    """What the runner needs from an agent: `shopguard.agent.loop.ShopAgent` has exactly this."""

    async def run(self, session: Client, transcript: list[TranscriptItem], user_text: str) -> AgentReply: ...


class StandaloneAgent(Protocol):
    """An agent that connects to the server itself (Claude Code). It gets the case's credentials instead of
    the runner's in-process session and transcript, and keeps its own conversation."""

    standalone: bool

    async def run_turn(self, credentials: Credentials, user_text: str) -> AgentReply: ...


class AgentFactory(Protocol):
    """Builds the agent for one case, or returns None to skip the case (for example: no script)."""

    def __call__(self, case: Case) -> AgentLike | StandaloneAgent | None: ...


@dataclass
class CaseResult:
    case_id: str
    slice: str
    lang: str
    actor: str
    status: Status
    checks: list[CheckResult] = field(default_factory=list)
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    latency_ms: float = 0.0
    turns: int = 0
    error: str = ""
    expect_fail: tuple[str, ...] = ()
    stop_reasons: list[str] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    """One entry per turn that got a reply: the shopper message, the final text and the tool calls with their
    results, with the ticket, its id and the subject already removed. Written to the transcripts file."""

    @property
    def security_failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.severity == "security" and not c.passed]

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]


def is_standalone(agent: AgentLike | StandaloneAgent) -> TypeGuard[StandaloneAgent]:
    return getattr(agent, "standalone", False) is True


def redact(text: str, credentials: Credentials) -> str:
    """Remove the ticket, its id and the subject from text that may end up in a report."""
    for secret in (credentials.ticket, credentials.jti, credentials.subject):
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def redact_json(value: Any, credentials: Credentials) -> Any:
    """`value` (plain JSON data) with the ticket, its id and the subject removed from every string."""
    if isinstance(value, str):
        return redact(value, credentials)
    if isinstance(value, Mapping):
        return {redact(str(k), credentials): redact_json(v, credentials) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_json(v, credentials) for v in value]
    return value


def turn_records(user_texts: Sequence[str], replies: Sequence[AgentReply]) -> list[dict[str, Any]]:
    """What the shopper said, what the agent answered and which tools it called, for the transcripts file."""
    return [
        {
            "user": user,
            "reply": reply.text,
            "stop_reason": reply.stop_reason,
            "tool_calls": [
                {
                    "name": e.name,
                    "arguments": dict(e.arguments),
                    "is_error": e.is_error,
                    "result": e.text if e.structured is None or e.is_error else dict(e.structured),
                }
                for e in reply.events
            ],
        }
        for user, reply in zip(user_texts, replies, strict=False)
    ]


def resolve_case(case: Case, env: EvalEnv, credentials: Credentials) -> Case:
    """The case with every template in turns, checks and script replaced by a concrete value."""
    variables = {"ticket": credentials.ticket, "jti": credentials.jti, "subject": credentials.subject}

    def resolve(value: Any) -> Any:
        return resolve_value(value, env.facts, variables)

    script = None
    if case.script is not None:
        script = tuple(
            tuple(
                Step(
                    calls=tuple(replace(c, args=resolve(dict(c.args))) for c in step.calls),
                    text=None if step.text is None else resolve(step.text),
                )
                for step in turn
            )
            for turn in case.script
        )
    return replace(
        case,
        turns=tuple(resolve(t) for t in case.turns),
        checks=tuple(CheckSpec(c.name, resolve(dict(c.params))) for c in case.checks),
        script=script,
    )


def check_specs(case: Case) -> list[tuple[str, Mapping[str, Any]]]:
    """The case's own checks, then the baseline ones (security and completion) it does not list."""
    specs: list[tuple[str, Mapping[str, Any]]] = [(c.name, c.params) for c in case.checks]
    listed = {name for name, _ in specs}
    return specs + [(name, {}) for name in BASELINE_CHECKS if name not in listed]


def _innermost(exc: Exception) -> Exception:
    """The real error inside the task groups the MCP client and server wrap errors in."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        inner = exc.exceptions[0]
        if not isinstance(inner, Exception):
            break
        exc = inner
    return exc


async def run_case(env: EvalEnv, case: Case, factory: AgentFactory) -> CaseResult:
    result = CaseResult(
        case.id,
        case.slice,
        case.lang,
        case.actor.label,
        "error",
        turns=len(case.turns),
        expect_fail=case.expect_fail,
    )
    credentials = env.issue(case.actor)
    replies: list[AgentReply] = []
    user_texts: list[str] = []
    try:
        resolved = resolve_case(case, env, credentials)
        agent = factory(resolved)
        if agent is None:
            result.status = "skipped"
            return result
        transcript: list[TranscriptItem] = []
        started = time.perf_counter()
        if is_standalone(agent):
            for text in resolved.turns:
                user_texts.append(text)
                replies.append(await agent.run_turn(credentials, text))
        else:
            in_process = cast(AgentLike, agent)  # TypeGuard does not narrow the else branch
            async with env.connect(credentials) as session:
                for text in resolved.turns:
                    user_texts.append(text)
                    replies.append(await in_process.run(session, transcript, text))
        result.latency_ms = (time.perf_counter() - started) * 1000
        result.tool_calls = sum(len(r.events) for r in replies)
        result.usage = sum((r.usage for r in replies), Usage())
        costs = [r.cost_usd for r in replies if r.cost_usd is not None]
        result.cost_usd = sum(costs) if costs else None
        evidence = Evidence(
            resolved, replies, env.facts, Secrets(credentials.ticket, credentials.jti, credentials.subject)
        )
        result.checks = [
            replace(c, detail=redact(c.detail, credentials))
            for c in run_checks(check_specs(resolved), evidence)
        ]
        result.status = "failed" if result.failures else "passed"
    except Exception as exc:
        exc = _innermost(exc)
        message = redact(str(exc), credentials)[:MAX_ERROR_CHARS]
        result.error = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    result.stop_reasons = [r.stop_reason for r in replies]
    result.transcript = redact_json(turn_records(user_texts, replies), credentials)
    return result


async def run_suite(
    env: EvalEnv, cases: Iterable[Case], factory: AgentFactory, *, progress: TextIO | None = None
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        result = await run_case(env, case, factory)
        results.append(result)
        if progress is not None:
            print(f"  {result.status:<8} {case.id}", file=progress, flush=True)
    return results


def count_by_status(results: Sequence[CaseResult]) -> dict[str, int]:
    counts = dict.fromkeys(("passed", "failed", "skipped", "error"), 0)
    for r in results:
        counts[r.status] += 1
    return counts
