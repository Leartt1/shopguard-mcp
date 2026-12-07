"""Helpers shared by the tool modules.

Like the tool modules, this file does not use `from __future__ import annotations`.
"""

import logging
from collections.abc import Callable

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from shopguard.backends.base import InvalidFilter

logger = logging.getLogger(__name__)

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def guarded[T](call: Callable[[], T]) -> T:
    """Run a backend call. Unexpected failures become a generic error without internal detail."""
    try:
        return call()
    except (ToolError, InvalidFilter):
        raise
    except Exception as exc:
        logger.error("backend call failed: %s", type(exc).__name__)
        raise ToolError("internal_error") from None
