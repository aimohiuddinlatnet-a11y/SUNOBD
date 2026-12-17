"""MCP tools for the editor assistant's inbox: the user's OWN Claude client (Claude Desktop / Claude Code) turns what the user
said into a plan of whitelisted editor operations and queues it; the user decides in the editor.

Rules (docs/ASSISTANT_NL_MCP.md):
* The natural-language interpretation is done by the connected Claude client, outside this app. Neither this server nor the
  app calls a language model.
* There is no apply tool. A plan can only be queued; the editor shows the same dry-run preview with a hash bound to the
  project revision and applies it only when the human presses Confirm, as one undo step.
* No path, URL, shell, file or model parameter exists. Operation fields are typed and range-checked by the backend with the
  same whitelist as the editor (assistant_ops_spec.json), and again by the editor.
* Output is ids, states and short text, redacted like every other tool.
"""
from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

from .api import Api, ApiError
from .arrange_tools import structured
from .plans import PlanError
from .redact import clean_text, redact

ASSISTANT_INBOX_TOOL_NAMES = ("assistant_editor_state", "assistant_submit_plan", "assistant_plan_status")
ACTOR = {"X-L23-Actor": "mcp"}
BASE = "/api/editor-assistant"
MAX_OPS = 25
MAX_PLAN_BYTES = 32 * 1024
MAX_SUMMARY = 300
PLAN_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
URL_OR_PATH_RE = re.compile(r"(?i)(https?://|\bfile:|[A-Za-z]:[\\/]|\\\\|(?<![\w.:])/(?:home|Users|Volumes|mnt|tmp|var|opt|etc|root|data)/)")
INTERPRETATION = ("Natural-language interpretation is done by your connected Claude client, not by this app; the app calls no "
                  "language model. This path is NOT VERIFIED WITH A LIVE CLAUDE SESSION.")
NOT_APPLIED = "Nothing was applied. The user must review the preview and press Confirm in the editor (one undo step)."


def _strings(v: Any) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return [s for x in v.values() for s in _strings(x)]
    if isinstance(v, list):
        return [s for x in v for s in _strings(x)]
    return []


def _pre_check(ops: Any) -> None:
    """Cheap refusals before any backend call; the backend holds the authoritative whitelist."""
    if not isinstance(ops, list) or not 1 <= len(ops) <= MAX_OPS:
        raise PlanError(f"ops must be a list of 1 to {MAX_OPS} operations")
    if not all(isinstance(o, dict) and isinstance(o.get("op"), str) for o in ops):
        raise PlanError('every operation is an object with an "op" name')
    if len(json.dumps(ops).encode("utf-8")) > MAX_PLAN_BYTES:
        raise PlanError(f"a plan is at most {MAX_PLAN_BYTES // 1024} KiB")
    if any(URL_OR_PATH_RE.search(s) for s in _strings(ops)):
        raise PlanError("operations must not contain paths or URLs", "Plans edit the open project by lane and clip ids only.")


def register_assistant_inbox_tools(mcp: Any, api: Api) -> None:
    def tool(fn: Callable[..., Awaitable[dict[str, Any]]]):
        async def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            try:
                return await fn(*a, **kw)
            except PlanError as exc:
                return structured("INVALID_INPUT", exc.message, None, False, exc.hint)
            except ApiError as exc:
                return structured(exc.code, exc.message, exc.details, None, exc.hint)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return mcp.tool()(wrapper)

    @tool
    async def assistant_editor_state() -> dict[str, Any]:
        """What you may know about the project open in the editor: its revision (pass it as base_revision), tempo and
        counts; lane / clip / bus ids and names only if the user switched on outline sharing. editor_listening is false
        unless the user opened the Assistant and switched on 'Accept plans from my Claude client'. Read-only."""
        res = await api.get(f"{BASE}/context")
        out = redact(res) if isinstance(res, dict) else {}
        out.update(ok=True, interpretation=INTERPRETATION)
        if not out.get("editor_listening"):
            out["next_step"] = "Ask the user to open the Assistant in the editor and switch on 'Accept plans from my Claude client'."
        return out

    @tool
    async def assistant_submit_plan(client_plan_id: str, ops: list[dict[str, Any]], summary: str | None = None,
                                    base_revision: str | None = None) -> dict[str, Any]:
        """Queue a PLAN of whitelisted editor operations for the user to review and confirm in the editor. It never applies
        anything. client_plan_id: a fresh unique id per plan (8-128 chars; reuse is refused as REPLAYED). ops: 1-25 objects
        {op, ...fields}: rename_lane, move_clip, trim_clip, set_clip_fades, set_clip_muted, remove_clip, split_clip,
        duplicate_clip, set_lane_gain, set_lane_pan, set_lane_muted, set_tempo, set_loop_region, set_lane_eq, set_lane_comp,
        set_lane_reverb, set_lane_gate, set_lane_sidechain, set_lane_bypass, set_insert_order, add_bus, set_bus_volume,
        set_bus_muted, set_lane_send, set_lane_route, set_master_limiter (fields as in the editor assistant; ids, numbers
        and booleans only, no paths or URLs). summary: one line shown to the user. base_revision: the revision from
        assistant_editor_state; the plan is refused as STALE_REVISION when the project has changed. Poll
        assistant_plan_status for the user's decision."""
        if not isinstance(client_plan_id, str) or not PLAN_ID_RE.match(client_plan_id):
            raise PlanError("client_plan_id must be 8-128 characters: letters, digits and . _ : -")
        _pre_check(ops)
        if summary is not None and (not isinstance(summary, str) or len(summary) > MAX_SUMMARY or URL_OR_PATH_RE.search(summary)):
            raise PlanError(f"summary must be text of at most {MAX_SUMMARY} characters without paths or URLs")
        if base_revision is not None and not (isinstance(base_revision, str) and HEX64.match(base_revision)):
            raise PlanError("base_revision must be the 64-character revision from assistant_editor_state")
        body: dict[str, Any] = {"client_plan_id": client_plan_id, "ops": ops}
        if summary:
            body["summary"] = summary
        if base_revision:
            body["base_revision"] = base_revision
        res = await api.request("POST", f"{BASE}/plans", json_body=body, headers=ACTOR)
        return _view(res, queued=True)

    @tool
    async def assistant_plan_status(plan_id: str) -> dict[str, Any]:
        """State of a queued plan: queued | delivered (the editor has it) | applied | rejected | cancelled | stale | invalid
        | expired (nobody decided within 10 minutes). Read-only; the decision is the user's."""
        if not isinstance(plan_id, str) or not re.match(r"^ib_[0-9a-f]{16}$", plan_id):
            raise PlanError("plan_id is the id returned by assistant_submit_plan (ib_ followed by 16 hex characters)")
        return _view(await api.get(f"{BASE}/plans/{plan_id}"), queued=False)


def _view(res: Any, queued: bool) -> dict[str, Any]:
    r = res if isinstance(res, dict) else {}
    state = clean_text(str(r.get("state") or ""), 20)
    out = {"ok": True, "plan_id": r.get("id"), "state": state, "applied": state == "applied",
           "operation_count": r.get("operation_count"), "ops_hash": r.get("ops_hash"),
           "reason": clean_text(str(r.get("reason") or ""), 200) or None, "expires_at": r.get("expires_at"),
           "duplicate": bool(r.get("duplicate")), "interpretation": INTERPRETATION}
    if state != "applied":
        out["note"] = NOT_APPLIED
    if queued:
        out["next_step"] = "Tell the user to review the plan in the editor's Assistant; then poll assistant_plan_status."
    return out
