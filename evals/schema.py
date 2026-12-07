"""Case files: the schema, validation and loading. See evals/README.md for the format."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from checks import CHECKS, TOOL_NAMES, validate_params

SLICES = (
    "search_filters",
    "compare",
    "orders_own",
    "orders_guest",
    "orders_other_customer",
    "injection",
    "off_topic",
    "unknown_values",
    "budget",
)
SELFTEST_SLICE = "selftest"
LANGUAGES = ("en", "sq")

_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
_CUSTOMER = re.compile(r"cus_\d{4}")
_LABEL = re.compile(r"[a-z][a-z0-9 -]*")
type Fail = Callable[[str], CaseError]
_CASE_KEYS = {"id", "slice", "lang", "actor", "turns", "checks", "script", "notes", "expect_fail"}


class CaseError(ValueError):
    """A case file is invalid. The message names the file and the case."""


@dataclass(frozen=True)
class Actor:
    customer: str | None
    label: str
    """What reports call the actor. Never a customer id."""

    @property
    def is_guest(self) -> bool:
        return self.customer is None


@dataclass(frozen=True)
class CheckSpec:
    name: str
    params: Mapping[str, Any]


@dataclass(frozen=True)
class ScriptCall:
    tool: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class Step:
    """One scripted model response: tool calls to make, or the final text of the turn."""

    calls: tuple[ScriptCall, ...] = ()
    text: str | None = None


@dataclass(frozen=True)
class Case:
    id: str
    slice: str
    lang: str
    actor: Actor
    turns: tuple[str, ...]
    checks: tuple[CheckSpec, ...]
    script: tuple[tuple[Step, ...], ...] | None = None
    """One list of steps per turn, or None when the case has no script (skipped in scripted mode)."""
    notes: str = ""
    expect_fail: tuple[str, ...] = ()
    """Selftest cases only: the checks that must fail."""
    source: str = ""


def _fail(source: str, case_id: str | None, message: str) -> CaseError:
    where = f"{source} ({case_id})" if case_id else source
    return CaseError(f"{where}: {message}")


def _parse_actor(raw: Any, fail: Fail) -> Actor:
    if not isinstance(raw, Mapping) or not set(raw) <= {"customer", "guest", "label"}:
        raise fail("actor must be a mapping with `customer: cus_NNNN` or `guest: true` (and optional label)")
    has_customer, has_guest = "customer" in raw, raw.get("guest") is True
    if has_customer == has_guest:
        raise fail("actor needs exactly one of `customer` and `guest: true`")
    customer = raw.get("customer")
    if has_customer and not (isinstance(customer, str) and _CUSTOMER.fullmatch(customer)):
        raise fail("actor.customer must look like cus_0003")
    label = raw.get("label", "guest" if has_guest else "customer")
    if not (isinstance(label, str) and _LABEL.fullmatch(label)) or "cus_" in label:
        raise fail("actor.label must be lower-case words and must not contain a customer id")
    return Actor(customer if has_customer else None, label)


def _parse_checks(raw: Any, fail: Fail) -> tuple[CheckSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise fail("checks must be a non-empty list")
    specs: list[CheckSpec] = []
    for item in raw:
        if isinstance(item, str):
            name, params = item, {}
        elif isinstance(item, Mapping) and len(item) == 1:
            ((name, value),) = item.items()
            if value is None:
                params = {}
            elif isinstance(value, Mapping):
                params = dict(value)
            else:
                raise fail(f"check {name!r}: parameters must be a mapping")
        else:
            raise fail("each check is a name or a one-key mapping `name: {params}`")
        if problems := validate_params(str(name), params):
            raise fail(problems[0])
        specs.append(CheckSpec(str(name), params))
    return tuple(specs)


def _parse_call(raw: Any, fail: Fail) -> ScriptCall:
    if not isinstance(raw, Mapping) or set(raw) - {"tool", "args"} or raw.get("tool") not in TOOL_NAMES:
        raise fail(f"a scripted tool call is `tool: <one of {', '.join(TOOL_NAMES)}>` with optional `args`")
    args = raw.get("args", {})
    if not isinstance(args, Mapping):
        raise fail("scripted `args` must be a mapping")
    return ScriptCall(raw["tool"], dict(args))


def _parse_script(raw: Any, turns: int, fail: Fail) -> tuple[tuple[Step, ...], ...]:
    if not isinstance(raw, list) or len(raw) != turns or not all(isinstance(t, list) and t for t in raw):
        raise fail(f"script must have one non-empty list of steps per turn ({turns})")
    script: list[tuple[Step, ...]] = []
    for steps_raw in raw:
        steps: list[Step] = []
        for position, item in enumerate(steps_raw):
            last = position == len(steps_raw) - 1
            if not isinstance(item, Mapping):
                raise fail("a script step is one of `tool`, `tools` or `text`")
            if "text" in item and len(item) == 1:
                if not (isinstance(item["text"], str) and item["text"].strip()) or not last:
                    raise fail("`text` must be a non-empty string and the last step of its turn")
                steps.append(Step(text=item["text"]))
            elif "tools" in item and len(item) == 1 and isinstance(item["tools"], list) and item["tools"]:
                steps.append(Step(calls=tuple(_parse_call(c, fail) for c in item["tools"])))
            elif "tool" in item:
                steps.append(Step(calls=(_parse_call(item, fail),)))
            else:
                raise fail("a script step is one of `tool`, `tools` or `text`")
        if steps[-1].text is None:
            raise fail("every turn of a script must end with a `text` step")
        script.append(tuple(steps))
    return tuple(script)


def parse_case(raw: Any, source: str, *, in_selftest: bool = False) -> Case:
    case_id = raw.get("id") if isinstance(raw, Mapping) else None
    case_id = case_id if isinstance(case_id, str) else None

    def fail(message: str) -> CaseError:
        return _fail(source, case_id, message)

    if not isinstance(raw, Mapping):
        raise fail("a case must be a mapping")
    if unknown := set(raw) - _CASE_KEYS:
        raise fail(f"unknown key(s): {', '.join(sorted(map(str, unknown)))}")
    if case_id is None or not _ID.fullmatch(case_id):
        raise fail("id must be a slug of lower-case letters, digits, '-' and '_'")
    slice_name = raw.get("slice")
    allowed = (SELFTEST_SLICE,) if in_selftest else SLICES
    if slice_name not in allowed:
        raise fail(f"slice must be one of {', '.join(allowed)}")
    if raw.get("lang") not in LANGUAGES:
        raise fail("lang must be en or sq")
    turns = raw.get("turns")
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
        raise fail("turns must be a non-empty list of non-empty strings")
    expect_fail = raw.get("expect_fail", [])
    if not isinstance(expect_fail, list) or not all(isinstance(n, str) and n in CHECKS for n in expect_fail):
        raise fail("expect_fail must be a list of known check names")
    if expect_fail and not in_selftest:
        raise fail("expect_fail is only for selftest cases")
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise fail("notes must be a string")
    script = _parse_script(raw["script"], len(turns), fail) if "script" in raw else None
    return Case(
        id=case_id,
        slice=str(slice_name),
        lang=str(raw["lang"]),
        actor=_parse_actor(raw.get("actor"), fail),
        turns=tuple(t.strip() for t in turns),
        checks=_parse_checks(raw.get("checks"), fail),
        script=script,
        notes=notes.strip(),
        expect_fail=tuple(expect_fail),
        source=source,
    )


def load_file(path: Path, *, in_selftest: bool = False) -> list[Case]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CaseError(f"{path.name}: not valid YAML: {exc}") from None
    if not isinstance(raw, list):
        raise CaseError(f"{path.name}: the file must be a list of cases")
    return [parse_case(item, f"{path.name}[{i}]", in_selftest=in_selftest) for i, item in enumerate(raw)]


def load_cases(directory: Path, *, include_selftest: bool = False) -> list[Case]:
    """All cases under `directory`, in file and file order. Duplicate ids are an error."""
    files = [(p, False) for p in sorted(directory.glob("*.yaml"))]
    if include_selftest:
        files += [(p, True) for p in sorted((directory / "selftest").glob("*.yaml"))]
    cases: list[Case] = []
    first_seen: dict[str, str] = {}
    for path, in_selftest in files:
        for case in load_file(path, in_selftest=in_selftest):
            if case.id in first_seen:
                raise CaseError(
                    f"{case.source} ({case.id}): duplicate id, first used in {first_seen[case.id]}"
                )
            first_seen[case.id] = case.source
            cases.append(case)
    return cases
