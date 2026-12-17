"""Argument hygiene for every tool (D-C7, docs/VID_MCP_TOOLS.md "unknown parameters are rejected").

The MCP SDK validates arguments with pydantic, and pydantic silently ignores keys it does not know, so a call such as
library_search(path="C:\\x") used to succeed with the path dropped. install_strict_arguments() wraps the server's
call_tool: a call whose argument names are not in the tool's declared input schema is refused before the tool runs
(the backend is not called) with a typed error that names the unknown keys, never their values. A value of the wrong
type, which the SDK reports as a validation error, is returned as a typed INVALID_INPUT naming the field instead of a
raw exception text.
"""
from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent
from pydantic import ValidationError

from .redact import clean_text

MAX_NAMED = 20


def _typed(code: str, message: str, details: dict[str, Any], hint: str) -> CallToolResult:
    """The same error shape as the other tools (ok/error/code/message/details/retryable/hint). The details are set
    directly: the shared scrub() drops keys that look like paths, and the names are exactly what the caller must see."""
    payload = {"ok": False, "error": {"code": code, "message": clean_text(message, 300), "details": details,
                                      "retryable": False, "hint": clean_text(hint, 300)}}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))], structured_content=payload,
                          is_error=True)


async def _allowed_parameters(mcp: Any, name: str) -> set[str] | None:
    for tool in await mcp.list_tools():
        if tool.name == name:
            return set((tool.input_schema or {}).get("properties") or {})
    return None  # unknown tool: the SDK answers with its own "Unknown tool" error


def install_strict_arguments(mcp: Any) -> None:
    """Make `mcp.call_tool` refuse unknown argument names and report wrong types as typed errors."""
    inner = mcp.call_tool

    async def call_tool(name: str, arguments: dict[str, Any] | None = None, context: Any = None) -> Any:
        args = dict(arguments or {})
        allowed = await _allowed_parameters(mcp, name)
        if allowed is not None:
            unknown = sorted(str(k)[:60] for k in args if k not in allowed)
            if unknown:
                shown = unknown[:MAX_NAMED]
                return _typed(
                    "UNKNOWN_PARAMETER", f"unknown parameter(s) refused: {', '.join(shown)}",
                    {"unknown_parameters": shown, "accepted_parameters": sorted(allowed)[:MAX_NAMED]},
                    "Remove the unknown parameter(s). The tool's input schema lists the accepted ones; no tool takes "
                    "file paths, URLs, shell commands or model names.")
        try:
            return await inner(name, args, context)
        except ToolError as exc:
            if isinstance(exc.__cause__, ValidationError):
                fields = sorted({".".join(str(p) for p in err.get("loc", ())) or "arguments"
                                 for err in exc.__cause__.errors()})[:MAX_NAMED]
                return _typed(
                    "INVALID_INPUT", f"wrong type or value for: {', '.join(fields)}", {"fields": fields},
                    "Check the type and range of the named parameter(s) against the tool's input schema.")
            raise

    mcp.call_tool = call_tool
