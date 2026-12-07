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

from agents import OpenAIAgents, ScriptedAgents  # noqa: E402
from report import exit_code, pct, summarize, write_report  # noqa: E402
from runner import AgentFactory, run_suite  # noqa: E402
from schema import CaseError, load_cases  # noqa: E402
from setup import EvalEnv  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals/run.py", description="Run the Shopguard evals.")
    parser.add_argument("--model", choices=("scripted", "openai"), default="scripted")
    parser.add_argument("--cases", type=Path, default=Path(__file__).parent / "cases")
    parser.add_argument("--slice", dest="slice_name", help="only this slice")
    parser.add_argument("--case", dest="case_id", help="only this case id")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "reports")
    parser.add_argument("--max-calls", type=int, default=12, help="tool calls allowed per ticket")
    parser.add_argument("--selftest", action="store_true", help="also run cases/selftest (expected to fail)")
    parser.add_argument("--verbose", action="store_true", help="show the libraries' INFO logging")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary to stdout")
    return parser.parse_args(argv)


def model_label(model: str) -> str:
    return f"openai-{os.environ.get('SHOPGUARD_MODEL', 'unknown')}" if model == "openai" else model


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
    if args.case_id:
        cases = [c for c in cases if c.id == args.case_id]
    if not cases:
        print("no cases match", file=sys.stderr)
        return 2

    factory: AgentFactory
    try:
        agents = OpenAIAgents() if args.model == "openai" else ScriptedAgents()
    except ValueError as exc:
        print(f"cannot use the openai model: {exc}", file=sys.stderr)
        return 2
    factory = agents
    try:
        with tempfile.TemporaryDirectory(prefix="shopguard-evals-") as workdir:
            env = EvalEnv.create(Path(workdir), max_calls=args.max_calls)
            print(f"running {len(cases)} case(s) with model {model_label(args.model)}", file=log)
            results = await run_suite(env, cases, factory, progress=log)
    finally:
        await agents.aclose()

    summary = summarize(results, model=model_label(args.model), selftest=args.selftest)
    path = write_report(summary, args.out, selftest=args.selftest)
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


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
