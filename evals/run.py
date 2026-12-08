"""Run the Shopguard evals: `python evals/run.py --model scripted`. See evals/README.md."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from claude_code import DEFAULT_MAX_TURNS, ClaudeCodeAgents  # noqa: E402

from agents import OpenAIAgents, ScriptedAgents  # noqa: E402
from report import exit_code, pct, summarize, transcripts_path, write_report  # noqa: E402
from runner import run_suite  # noqa: E402
from schema import CaseError, load_cases  # noqa: E402
from setup import EvalEnv, live_env  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals/run.py", description="Run the Shopguard evals.")
    parser.add_argument("--model", choices=("scripted", "openai", "claude-code"), default="scripted")
    parser.add_argument("--cases", type=Path, default=Path(__file__).parent / "cases")
    parser.add_argument("--slice", dest="slice_name", help="only this slice")
    parser.add_argument("--case", dest="case_ids", help="only these case ids (comma-separated)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "reports")
    parser.add_argument("--limit", type=int, help="run only the first N selected cases")
    parser.add_argument("--claude-model", default="sonnet", help="claude-code: model alias or full name")
    parser.add_argument("--claude-bin", default="claude", help="claude-code: the Claude Code executable")
    parser.add_argument(
        "--claude-max-turns", type=int, default=DEFAULT_MAX_TURNS, help="claude-code: agent turns per reply"
    )
    parser.add_argument("--max-calls", type=int, default=12, help="tool calls allowed per ticket")
    parser.add_argument("--selftest", action="store_true", help="also run cases/selftest (expected to fail)")
    parser.add_argument("--verbose", action="store_true", help="show the libraries' INFO logging")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary to stdout")
    return parser.parse_args(argv)


CLAUDE_CODE_AGENT = (
    "Claude Code (its own agent loop) with Shopguard's instructions; tools over MCP with a real ticket."
)


def model_label(args: argparse.Namespace) -> str:
    if args.model == "openai":
        return f"openai-{os.environ.get('SHOPGUARD_MODEL', 'unknown')}"
    if args.model == "claude-code":
        return f"claude-code:{args.claude_model}"
    return str(args.model)


async def run(args: argparse.Namespace) -> int:
    if not args.verbose:
        logging.disable(logging.INFO)
    log = sys.stderr if args.json else sys.stdout
    try:
        cases = load_cases(args.cases, include_selftest=args.selftest)
    except CaseError as exc:
        print(f"invalid case file: {exc}", file=sys.stderr)
        return 2
    if args.slice_name:
        cases = [c for c in cases if c.slice == args.slice_name]
    if args.case_ids:
        wanted = [i.strip() for i in args.case_ids.split(",") if i.strip()]
        known = {c.id for c in cases}
        unknown = [i for i in dict.fromkeys(wanted) if i not in known]
        if unknown or not wanted:
            print(f"unknown case id(s): {', '.join(unknown) or '(none given)'}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c.id in set(wanted)]
    if not cases:
        print("no cases match", file=sys.stderr)
        return 2

    if args.limit is not None:
        if args.limit < 1:
            print("--limit must be at least 1", file=sys.stderr)
            return 2
        cases = cases[: args.limit]

    label = model_label(args)
    claude_code = args.model == "claude-code"
    agents: ScriptedAgents | OpenAIAgents | ClaudeCodeAgents
    try:
        with tempfile.TemporaryDirectory(prefix="shopguard-evals-") as workdir:
            if claude_code:
                if os.environ.get("ANTHROPIC_API_KEY"):
                    print(
                        "note: ANTHROPIC_API_KEY is set, so Claude Code uses it instead of your plan",
                        file=sys.stderr,
                    )
                calls = sum(len(c.turns) for c in cases)
                print(f"about {calls} claude -p calls ({len(cases)} case(s))", file=log, flush=True)
                with live_env(Path(workdir), max_calls=args.max_calls) as env:
                    try:
                        agents = ClaudeCodeAgents(
                            claude_bin=args.claude_bin,
                            model=args.claude_model,
                            mcp_url=env.mcp_url,
                            max_turns=args.claude_max_turns,
                        )
                    except ValueError as exc:
                        print(f"cannot use claude-code: {exc}", file=sys.stderr)
                        return 2
                    try:
                        print(f"running {len(cases)} case(s) with model {label}", file=log)
                        results = await run_suite(env, cases, agents, progress=log)
                    finally:
                        await agents.aclose()
            else:
                try:
                    agents = OpenAIAgents() if args.model == "openai" else ScriptedAgents()
                except ValueError as exc:
                    print(f"cannot use the openai model: {exc}", file=sys.stderr)
                    return 2
                try:
                    env = EvalEnv.create(Path(workdir), max_calls=args.max_calls)
                    print(f"running {len(cases)} case(s) with model {label}", file=log)
                    results = await run_suite(env, cases, agents, progress=log)
                finally:
                    await agents.aclose()
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    summary = summarize(
        results, model=label, selftest=args.selftest, agent=CLAUDE_CODE_AGENT if claude_code else None
    )
    path = write_report(summary, args.out, selftest=args.selftest, results=results)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_summary(summary, path)
    return exit_code(summary)


def _print_summary(summary: Mapping[str, Any], path: Path) -> None:
    cases = summary["cases"]
    print(
        f"\n{cases['passed']} passed, {cases['failed']} failed, {cases['errors']} errors, "
        f"{cases['skipped']} skipped"
    )
    print(f"success {pct(summary['success_rate'])}, security failures: {summary['security_failures']}")
    if summary["selftest"]:
        found = summary["selftest_detected"]
        print(f"selftest: {found['detected']} of {found['expected']} planted failures detected")
    for failure in summary["failed_checks"]:
        print(f"  FAIL {failure['case']}: {failure['check']} ({failure['severity']}): {failure['detail']}")
    for error in summary["errors"]:
        print(f"  ERROR {error['case']}: {error['detail']}")
    print(f"report: {path}")
    print(f"transcripts: {transcripts_path(path)}")


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
