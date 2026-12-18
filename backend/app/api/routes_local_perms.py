"""Local roles / admin PIN / audit viewer (LIB-015): see app/local_perms.py."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request

from .. import local_perms as perms
from ..l23 import store

router = APIRouter(prefix="/api/local", tags=["local-permissions"])


@router.get("/permissions")
async def get_permissions(x_l23_admin_token: Optional[str] = Header(None, alias=perms.HEADER)):
    return {"role": perms.role(x_l23_admin_token), "pin_set": perms.pin_set(),
            "admin_actions": [{"id": k, "what": v} for k, v in perms.ADMIN_ACTIONS.items()]}


@router.post("/permissions/pin")
async def set_pin(request: Request, pin: str = Body(..., embed=True)):
    """Sets the admin PIN; once one exists, changing it needs an unlocked admin session."""
    if perms.pin_set():
        perms.enforce(request, "permissions.manage")
    try:
        perms.set_pin(pin)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    perms._audit("permission.pin_set", "admin")
    return {"pin_set": True, "role": "standard"}


@router.delete("/permissions/pin", dependencies=[Depends(perms.guard("permissions.manage"))])
async def remove_pin():
    perms.clear_pin()
    perms._audit("permission.pin_removed", "admin")
    return {"pin_set": False, "role": "open"}


@router.post("/permissions/unlock")
async def unlock(pin: str = Body(..., embed=True)):
    try:
        token = perms.unlock(pin)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail={"code": "BAD_PIN", "message": str(exc)}) from exc
    return {"token": token, "role": "admin", "expires_in_s": perms.SESSION_TTL_S}


@router.post("/permissions/lock")
async def lock(x_l23_admin_token: Optional[str] = Header(None, alias=perms.HEADER)):
    perms.lock(x_l23_admin_token)
    return {"role": perms.role(None)}


@router.get("/audit")
async def audit(limit: int = Query(100, ge=1, le=500), action_prefix: str = Query("", max_length=60),
                denied_only: bool = Query(False)):
    """Audit viewer: newest first, optionally only denied/permission events or one action prefix."""
    from ..l23.store import conn
    from .. import db
    prefix = "permission.denied" if denied_only else action_prefix
    with db._lock:
        rows = conn().execute(
            "SELECT * FROM audit_event WHERE action LIKE ? ORDER BY id DESC LIMIT ?", (prefix + "%", limit)).fetchall()
    import json
    return {"items": [{"id": r["id"], "ts": r["ts"], "actor": r["actor"], "action": r["action"], "subject": r["subject"],
                       "details": json.loads(r["details"])} for r in rows],
            "chain": store.verify_audit_chain()}
