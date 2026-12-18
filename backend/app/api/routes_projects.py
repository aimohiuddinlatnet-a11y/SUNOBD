"""CRUD for timeline-editor projects.

A project is an opaque JSON blob (lanes/clips/effect settings) the frontend
owns the shape of - unlike tracks, a project isn't tied to one generated
track's row, since its clips can reference audio from many different tracks/
stems at once, so it gets its own top-level table instead of living in a
column like stems_json/mix_settings_json do on `tracks`.
"""
from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Body, Header, HTTPException, Request

from .. import db, local_perms
from ..l23 import wiring as l23_wiring
from ..project_checks import ProjectInvalid, validate_project

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _row_to_dict(row) -> dict:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "name": row["name"],
        "data": json.loads(row["data_json"] or "{}"),
        "folder_id": row["folder_id"] if "folder_id" in row.keys() else None,
    }


@router.post("")
async def create_project(name: str = Body("Untitled project", embed=True), data: dict = Body({}, embed=True)):
    try:
        name, data = validate_project(name, data)
    except ProjectInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    project_id = db.insert_project(name=name, data=data)
    return _row_to_dict(db.get_project(project_id))


@router.get("")
async def list_projects():
    return {"data": [dict(id=r["id"], created_at=r["created_at"], updated_at=r["updated_at"], name=r["name"], folder_id=r["folder_id"]) for r in db.list_projects()]}


@router.get("/{project_id}")
async def get_project(project_id: int):
    row = db.get_project(project_id)
    if not row:
        raise HTTPException(status_code=404, detail="project not found")
    return _row_to_dict(row)


@router.put("/{project_id}")
async def update_project(project_id: int, name: str | None = Body(None, embed=True), data: dict | None = Body(None, embed=True)):
    if not db.get_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    try:  # LIB-003: an invalid project is refused, not stored
        if name is not None or data is not None:
            row = db.get_project(project_id)
            name2, _ = validate_project(name if name is not None else row["name"], data if data is not None else {})
            name = name2 if name is not None else None
    except ProjectInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    db.update_project(project_id, name=name, data=data)
    return _row_to_dict(db.get_project(project_id))


@router.delete("/{project_id}")
async def delete_project(project_id: int, request: Request, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    local_perms.enforce(request, "library.project_delete")
    if not db.delete_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    l23_wiring.library_audit(x_l23_actor, "library.project_delete", f"project:{project_id}", {"project_id": project_id})
    return {"deleted": True}
