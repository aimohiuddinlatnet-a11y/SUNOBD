"""Routes of the editor assistant's inbox (app/assistant_inbox.py): a Claude client connected over MCP queues a plan of
whitelisted operations; the editor shows it and applies it only when the human confirms. Nothing here applies a plan.

Client side (MCP): GET context, POST plans, GET plans/{id}.
Editor side (the UI; an X-L23-Actor: mcp request is refused): PUT context, PUT listening, GET inbox, POST plans/{id}/resolve.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse

from ..assistant_inbox import MAX_BODY_BYTES, InboxError, inbox

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/editor-assistant", tags=["editor-assistant"])


def _err(exc: InboxError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message, "hint": exc.hint}})


def _is_mcp(actor: Optional[str]) -> bool:
    return (actor or "").strip().lower() == "mcp"


def _editor_only(actor: Optional[str]) -> None:
    if _is_mcp(actor):
        raise InboxError("EDITOR_ONLY", "this route belongs to the editor; a Claude client cannot use it", 403,
                         "A Claude client queues plans; the user decides in the editor.")


def _audit(actor: Optional[str], action: str, subject: str, details: dict[str, Any]) -> None:
    try:
        from ..l23.wiring import library_audit
        library_audit(actor, action, subject, details)
    except Exception:  # noqa: BLE001 - the audit chain must not make the inbox unusable, but the failure is logged
        log.exception("could not write the assistant inbox audit entry")


async def _json_body(request: Request, limit: int) -> tuple[Any, int]:
    raw = await request.body()
    if len(raw) > limit:
        raise InboxError("TOO_LARGE", f"the request is at most {limit // 1024} KiB", 413)
    try:
        return json.loads(raw.decode("utf-8")) if raw else None, len(raw)
    except (UnicodeDecodeError, ValueError):
        raise InboxError("INVALID_INPUT", "the body is not valid JSON", 400) from None


@router.get("/context")
async def get_context() -> dict[str, Any]:
    """What a connected Claude client may read about the open editor project (see Inbox.visible_context)."""
    return inbox.visible_context()


@router.put("/context")
async def put_context(request: Request, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    try:
        _editor_only(x_l23_actor)
        body, _ = await _json_body(request, 160 * 1024)
        ctx = inbox.set_context(body)
        return {"ok": True, "revision": ctx["revision"], "outline_shared": ctx["share_outline"]}
    except InboxError as exc:
        return _err(exc)


@router.put("/listening")
async def put_listening(request: Request, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """The editor says whether it accepts plans (heartbeat); `accepting: false` also clears the shared context."""
    try:
        _editor_only(x_l23_actor)
        body, _ = await _json_body(request, 1024)
        accepting = bool(body.get("accepting")) if isinstance(body, dict) else False
        inbox.heartbeat(accepting)
        return {"ok": True, "accepting": accepting}
    except InboxError as exc:
        return _err(exc)


@router.get("/inbox")
async def editor_inbox(x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """Plans waiting for the user (with their operations). Also the editor's heartbeat while it accepts plans."""
    try:
        _editor_only(x_l23_actor)
        if inbox.listening["accepting"]:
            inbox.heartbeat(True)
        return {"plans": inbox.pending_for_editor()}
    except InboxError as exc:
        return _err(exc)


@router.post("/plans")
async def submit_plan(request: Request, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    try:
        body, size = await _json_body(request, MAX_BODY_BYTES)
        actor = "mcp" if _is_mcp(x_l23_actor) else "api"
        view, created = inbox.submit(body, size, actor)
        if created:
            _audit(x_l23_actor, "editor_assistant.plan_queued", view["id"], {"ops_hash": view["ops_hash"], "operations": view["operation_count"], "actor": actor})
        return JSONResponse(status_code=201 if created else 200, content={**view, "duplicate": not created,
            "note": "Queued for the user. Nothing was applied: the user must press Confirm in the editor."})
    except InboxError as exc:
        return _err(exc)


@router.get("/plans/{plan_id}")
async def plan_status(plan_id: str):
    try:
        return inbox.status(plan_id)
    except InboxError as exc:
        return _err(exc)


@router.post("/plans/{plan_id}/resolve")
async def resolve_plan(plan_id: str, request: Request, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """The editor reports what the user decided (applied / rejected / cancelled) or why it refused (stale / invalid)."""
    try:
        _editor_only(x_l23_actor)
        body, _ = await _json_body(request, 4096)
        if not isinstance(body, dict):
            raise InboxError("INVALID_INPUT", "the body must be an object", 400)
        view = inbox.resolve(plan_id, str(body.get("state") or ""), str(body.get("reason") or ""))
        _audit(x_l23_actor, f"editor_assistant.plan_{view['state']}", plan_id, {"ops_hash": view["ops_hash"]})
        return view
    except InboxError as exc:
        return _err(exc)
