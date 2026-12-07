"""The gate in front of every tool call: scope check, per-ticket call cap and audit log.

The ticket itself is verified earlier, at the HTTP layer, by the SDK's bearer auth with `TicketVerifier`.
This middleware runs once a verified ticket exists and fails closed.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from typing import Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.types import CallToolResult, TextContent

from shopguard.audit import AuditLog, Outcome
from shopguard.auth.principal import (
    CATALOG_READ,
    ORDERS_READ_OWN,
    principal_from_access_token,
)
from shopguard.limits import CallLimiter

logger = logging.getLogger(__name__)

TOOL_SCOPES: Mapping[str, str] = {
    "search_products": CATALOG_READ,
    "get_product": CATALOG_READ,
    "get_filter_values": CATALOG_READ,
    "compare_products": CATALOG_READ,
    "get_my_orders": ORDERS_READ_OWN,
}
"""The scope each tool needs. A tool that is not listed here is refused."""

_DEFAULT_TTL_SECONDS = 600
_ERROR_PREFIX = re.compile(r"^Error executing tool [^:]*: ")
_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_ARG_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
UNKNOWN_TOOL = "<unknown>"
INVALID_ARG = "<invalid>"


def _refusal(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def _is_error(result: Any) -> bool:
    if isinstance(result, CallToolResult):
        return bool(result.is_error)
    if isinstance(result, dict):
        return bool(result.get("isError") or result.get("is_error"))
    return True  # unknown shape: do not claim success


def _first_text(result: Any) -> str:
    content: Any
    if isinstance(result, CallToolResult):
        content = result.content
    elif isinstance(result, dict):
        content = result.get("content")
    else:
        return ""
    if isinstance(content, list) and content:
        first = content[0]
        text = first.get("text") if isinstance(first, dict) else getattr(first, "text", None)
        if isinstance(text, str):
            return text
    return ""


def _error_code(result: Any) -> str:
    text = _ERROR_PREFIX.sub("", _first_text(result), count=1)
    code, sep, _ = text.partition(":")
    return code if sep and _ERROR_CODE.fullmatch(code) else "error"


class GuardMiddleware:
    """Scope check, call cap and audit for `tools/call`. Every other method passes straight through."""

    def __init__(self, limiter: CallLimiter, audit: AuditLog, *, max_calls_per_ticket: int = 8) -> None:
        self._limiter = limiter
        self._audit = audit
        self._max_calls = max_calls_per_ticket

    async def __call__(self, ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
        if ctx.method != "tools/call":
            return await call_next(ctx)

        params: Any = ctx.params
        raw_name = params.get("name") if isinstance(params, dict) else None
        # Both come from the client. Only known tool names and identifier-shaped argument names reach the
        # audit log, so a client cannot write arbitrary text (or personal data) into it.
        tool = raw_name if isinstance(raw_name, str) and raw_name in TOOL_SCOPES else UNKNOWN_TOOL
        raw_args = params.get("arguments") if isinstance(params, dict) else None
        arg_names = (
            [key if isinstance(key, str) and _ARG_NAME.fullmatch(key) else INVALID_ARG for key in raw_args]
            if isinstance(raw_args, dict)
            else []
        )

        token = get_access_token()
        principal = principal_from_access_token(token)
        if token is None or principal is None:
            self._record(None, None, tool, arg_names, "unauthenticated", "unauthenticated", 0.0)
            return _refusal("unauthenticated: no valid ticket")

        def audit(outcome: Outcome, code: str | None, started: float | None = None) -> None:
            elapsed = 0.0 if started is None else (time.monotonic() - started) * 1000
            self._record(principal.ticket_id, principal.subject, tool, arg_names, outcome, code, elapsed)

        required = TOOL_SCOPES.get(tool)
        if required is None:
            audit("forbidden", "forbidden")
            return _refusal("forbidden: tool has no scope")
        if required not in principal.scopes:
            if principal.is_guest and required == ORDERS_READ_OWN:
                audit("forbidden", "login_required")
                return _refusal("login_required: orders are only available to logged-in customers")
            audit("forbidden", "forbidden")
            return _refusal(f"forbidden: this ticket lacks scope {required}")

        expires_at = token.expires_at or int(time.time()) + _DEFAULT_TTL_SECONDS
        try:
            allowed = self._limiter.try_consume(
                principal.ticket_id, limit=self._max_calls, expires_at=expires_at
            )
        except Exception as exc:  # fail closed
            logger.error("call limiter raised, denying: %s", type(exc).__name__)
            allowed = False
        if not allowed:
            audit("limit_reached", "limit_reached")
            return _refusal(f"limit_reached: this ticket has used all {self._max_calls} tool calls")

        started = time.monotonic()
        try:
            result = await call_next(ctx)
        except BaseException:
            audit("error", "exception", started)
            raise
        if _is_error(result):
            audit("error", _error_code(result), started)
        else:
            audit("ok", None, started)
        return result

    def _record(
        self,
        ticket_id: str | None,
        subject: str | None,
        tool: str,
        arg_names: list[str],
        outcome: Outcome,
        error_code: str | None,
        duration_ms: float,
    ) -> None:
        self._audit.record(
            ticket_id=ticket_id,
            subject=subject,
            tool=tool,
            arg_names=arg_names,
            outcome=outcome,
            error_code=error_code,
            duration_ms=duration_ms,
        )
