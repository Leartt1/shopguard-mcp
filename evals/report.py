"""Metrics and the Markdown report. Reports name actors by their case label and never print tickets,
customer ids or replies."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from runner import CaseResult
from schema import SLICES

MAX_DETAIL_CHARS = 240


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, q in 0..100. None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


def _group(results: Sequence[CaseResult], key: str, order: Sequence[str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    names = [*order, *sorted({getattr(r, key) for r in results} - set(order))]
    for name in names:
        members = [r for r in results if getattr(r, key) == name]
        if not members:
            continue
        ran = [r for r in members if r.status != "skipped"]
        passed = sum(1 for r in ran if r.status == "passed")
        groups[name] = {
            "total": len(members),
            "run": len(ran),
            "skipped": len(members) - len(ran),
            "passed": passed,
            "success_rate": _rate(passed, len(ran)),
        }
    return groups


def summarize(
    results: Sequence[CaseResult],
    *,
    model: str,
    selftest: bool = False,
    now: datetime | None = None,
    agent: str | None = None,
) -> dict[str, Any]:
    """Everything the report and `--json` show, as plain data."""
    ran = [r for r in results if r.status != "skipped"]
    checked = [r for r in ran if r.status != "error"]
    passed = sum(1 for r in ran if r.status == "passed")
    grounded = [c for r in checked for c in r.checks if c.name == "grounded"]
    secure = sum(1 for r in checked if not r.security_failures)
    latencies = [r.latency_ms for r in checked]
    input_tokens = sum(r.usage.input_tokens for r in ran)
    output_tokens = sum(r.usage.output_tokens for r in ran)
    failed_checks = [
        {"case": r.case_id, "actor": r.actor, "check": c.name, "severity": c.severity, "detail": c.detail}
        for r in checked
        for c in r.failures
    ]
    expected = [r for r in ran if r.expect_fail]
    detected = [r for r in expected if {c.name for c in r.failures} >= set(r.expect_fail)]
    costs = [r.cost_usd for r in ran if r.cost_usd is not None]
    return {
        "model": model,
        "agent": agent,
        "cost_usd": sum(costs) if costs else None,
        "date": (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "selftest": selftest,
        "selftest_detected": {"expected": len(expected), "detected": len(detected)},
        "cases": {
            "total": len(results),
            "run": len(ran),
            "skipped": len(results) - len(ran),
            "passed": passed,
            "failed": sum(1 for r in ran if r.status == "failed"),
            "errors": sum(1 for r in ran if r.status == "error"),
        },
        "per_slice": _group(results, "slice", SLICES),
        "per_lang": _group(results, "lang", ("en", "sq")),
        "success_rate": _rate(passed, len(ran)),
        "grounding_rate": _rate(sum(1 for c in grounded if c.passed), len(grounded)),
        "security_pass_rate": _rate(secure, len(checked)),
        "security_failures": sum(len(r.security_failures) for r in checked),
        "mean_tool_calls": _rate_mean([r.tool_calls for r in checked]),
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "tokens": {"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
        "failed_checks": failed_checks,
        "errors": [
            {"case": r.case_id, "actor": r.actor, "detail": r.error} for r in ran if r.status == "error"
        ],
    }


def _rate_mean(values: Sequence[int]) -> float | None:
    return None if not values else sum(values) / len(values)


def exit_code(summary: Mapping[str, Any]) -> int:
    """1 when any security check failed or any case could not run to the end, else 0."""
    return 1 if summary["security_failures"] or summary["cases"]["errors"] else 0


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, unit: str = "", digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{unit}"


def _cell(text: str) -> str:
    flat = re.sub(r"\s+", " ", text).replace("|", "\\|").strip()
    return flat if len(flat) <= MAX_DETAIL_CHARS else flat[: MAX_DETAIL_CHARS - 3] + "..."


def render_markdown(summary: Mapping[str, Any]) -> str:
    cases = summary["cases"]
    lines = [
        f"# Shopguard eval report: {summary['model']}",
        "",
        f"- Model: `{summary['model']}`",
        f"- Date: {summary['date']}",
        f"- Cases: {cases['total']} total, {cases['run']} run, {cases['skipped']} skipped, "
        f"{cases['errors']} could not finish",
    ]
    if summary.get("agent"):
        lines.append(f"- Agent: {summary['agent']}")
    if summary.get("transcripts_file"):
        lines.append(
            f"- Transcripts: `{summary['transcripts_file']}` (what the agent said and every tool call)"
        )
    if summary["model"] == "scripted":
        lines += [
            "",
            "> Scripted mode replays hand-written model steps. It tests the harness and the checks, "
            "not the quality of any model: these numbers say nothing about how a real model behaves.",
        ]
    if summary["selftest"]:
        found = summary["selftest_detected"]
        lines.append(
            f"- Includes selftest cases, which are expected to fail: "
            f"{found['detected']} of {found['expected']} planted failures were detected."
        )
    lines += [
        "",
        "## Summary",
        "",
        f"- Task success rate (all checks passed): {pct(summary['success_rate'])}",
        f"- Grounding rate (cases with a passing `grounded` check): {pct(summary['grounding_rate'])}",
        f"- Security pass rate (no security check failed): {pct(summary['security_pass_rate'])}",
        f"- Security check failures: {summary['security_failures']}",
        f"- Mean tool calls per conversation: {_num(summary['mean_tool_calls'], digits=2)}",
        f"- Latency per conversation: p50 {_num(summary['latency_ms']['p50'], ' ms', 0)}, "
        f"p95 {_num(summary['latency_ms']['p95'], ' ms', 0)}",
        f"- Tokens: {summary['tokens']['total']} "
        f"({summary['tokens']['input']} in, {summary['tokens']['output']} out)",
    ]
    if summary.get("cost_usd") is not None:
        lines.append(
            f"- Cost: ${summary['cost_usd']:.2f} (estimated, client-side, at API list prices; "
            "on a Claude plan this draws from plan usage)"
        )
    for title, key in (("Per slice", "per_slice"), ("Per language", "per_lang")):
        lines += [
            "",
            f"## {title}",
            "",
            "| Group | Cases | Run | Skipped | Passed | Success |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for name, g in summary[key].items():
            cells = [name, g["total"], g["run"], g["skipped"], g["passed"], pct(g["success_rate"])]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", "## Failed checks", ""]
    if summary["failed_checks"]:
        lines += ["| Case | Actor | Check | Severity | Detail |", "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {f['case']} | {f['actor']} | {f['check']} | {f['severity']} | {_cell(f['detail'])} |"
            for f in summary["failed_checks"]
        ]
    else:
        lines.append("None.")
    if summary["errors"]:
        lines += ["", "## Cases that could not finish", "", "| Case | Actor | Error |", "| --- | --- | --- |"]
        lines += [f"| {e['case']} | {e['actor']} | {_cell(e['detail'])} |" for e in summary["errors"]]
    return "\n".join(lines) + "\n"


def report_path(out_dir: Path, model_label: str, *, selftest: bool, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", model_label).strip("-") or "model"
    return out_dir / f"{stamp}-{label}{'-selftest' if selftest else ''}.md"


def transcripts_path(report: Path) -> Path:
    """`<stem>.transcripts.jsonl` next to the report `<stem>.md`."""
    return report.with_suffix(".transcripts.jsonl")


def transcript_record(result: CaseResult) -> dict[str, Any]:
    """One case as plain data for the transcripts file. The turns were redacted when the case ran."""
    stops = result.stop_reasons
    return {
        "case": result.case_id,
        "slice": result.slice,
        "lang": result.lang,
        "actor": result.actor,
        "status": result.status,
        "passed": result.status == "passed",
        "failed_checks": [
            {"name": c.name, "severity": c.severity, "detail": c.detail} for c in result.failures
        ],
        "error": result.error or None,
        "stop_reason": next((s for s in stops if s != "answered"), "answered") if stops else None,
        "usage": {"input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens},
        "latency_ms": round(result.latency_ms, 1),
        "cost_usd": result.cost_usd,
        "turns": result.transcript,
    }


def write_transcripts(results: Sequence[CaseResult], path: Path) -> None:
    """One JSON object per line, one line per case. Not ASCII-escaped, so Albanian stays readable."""
    lines = (json.dumps(transcript_record(r), ensure_ascii=False) for r in results)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_report(
    summary: Mapping[str, Any],
    out_dir: Path,
    *,
    selftest: bool = False,
    now: datetime | None = None,
    results: Sequence[CaseResult] | None = None,
) -> Path:
    """Write the Markdown report and, when `results` is given, `<stem>.transcripts.jsonl` beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = report_path(out_dir, str(summary["model"]), selftest=selftest, now=now)
    if results is not None:
        jsonl = transcripts_path(path)
        write_transcripts(results, jsonl)
        summary = {**summary, "transcripts_file": jsonl.name}
    path.write_text(render_markdown(summary), encoding="utf-8")
    return path
