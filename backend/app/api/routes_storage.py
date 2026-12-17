"""Storage locations API (app/storage.py, docs/STORAGE_API.md): read, validate, change and migrate the eight roles.

Changing a location never moves or deletes anything. Moving data is the explicit, audited POST /migrate (copy, verify,
leave the old copy). A changed location takes effect when the backend restarts (``restart_required``).
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import storage, storage_relink

router = APIRouter(prefix="/api/settings/storage", tags=["storage"])


class ChangeBody(BaseModel):
    # role -> absolute path, or null to go back to the default; roles left out stay as they are
    locations: dict[str, Optional[str]] = Field(default_factory=dict)
    allow_network: bool = False


class MigrateBody(BaseModel):
    role: str
    source: Optional[str] = None  # only the recorded previous location or the role's default is accepted
    dry_run: bool = False


class RelinkBody(BaseModel):
    role: str = "generated_music"
    dry_run: bool = True  # default is the plan; a real run must say dry_run: false


def _fail(exc: storage.StorageError) -> HTTPException:
    return HTTPException(exc.status, detail={"code": exc.code, "message": str(exc)})


@router.get("")
async def get_storage():
    return storage.get_state()


@router.post("/validate")
async def validate_storage(body: ChangeBody):
    """Checks a change without saving anything: the same answer PUT would give, or the same refusal."""
    try:
        return storage.apply_change(body.locations, storage.default_context(), allow_network=body.allow_network, dry_run=True)
    except storage.StorageError as exc:
        raise _fail(exc)


@router.put("")
async def put_storage(body: ChangeBody):
    ctx = storage.default_context()
    try:
        result = storage.apply_change(body.locations, ctx, allow_network=body.allow_network)
    except storage.StorageError as exc:
        raise _fail(exc)
    return {**result, "state": storage.get_state()}


@router.get("/audit")
async def get_audit(limit: int = 100):
    return {"entries": storage.read_audit(limit=max(1, min(limit, 1000)))}


_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _run(job_id: str, role: str, source: Optional[str]) -> None:
    ctx = storage.default_context()

    def progress(p: dict) -> None:
        with _jobs_lock:
            _jobs[job_id].update(p)

    try:
        result = storage.migrate(role, ctx, source=source, progress=progress)
        with _jobs_lock:
            _jobs[job_id].update({"state": "done" if result["complete"] else "incomplete", "result": result})
    except storage.StorageError as exc:
        with _jobs_lock:
            _jobs[job_id].update({"state": "failed", "error": {"code": exc.code, "message": str(exc)}})
    except Exception as exc:  # a copy job must always end in a state the UI can show
        with _jobs_lock:
            _jobs[job_id].update({"state": "failed", "error": {"code": "internal", "message": str(exc)}})


@router.post("/migrate")
async def migrate_storage(body: MigrateBody):
    """dry_run: the plan (file and byte counts, free space) at once. Otherwise starts a copy job and returns its id."""
    ctx = storage.default_context()
    try:
        if body.dry_run:
            return storage.migrate(body.role, ctx, source=body.source, dry_run=True)
        storage.migration_source(body.role, ctx, body.source)  # refuse early (unknown role, bad source)
    except storage.StorageError as exc:
        raise _fail(exc)
    with _jobs_lock:
        if any(j["role"] == body.role and j["state"] == "running" for j in _jobs.values()):
            raise HTTPException(409, detail={"code": "busy", "message": "a migration of this role is already running"})
        job_id = uuid.uuid4().hex[:12]
        _jobs[job_id] = {"job_id": job_id, "role": body.role, "state": "running", "files_done": 0, "files_total": 0,
                         "bytes_done": 0, "bytes_total": 0}
    threading.Thread(target=_run, args=(job_id, body.role, body.source), daemon=True, name=f"storage-migrate-{job_id}").start()
    return {"job_id": job_id, "state": "running"}


@router.get("/migrate/{job_id}")
async def migrate_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, detail={"code": "unknown_job", "message": "unknown migration job"})
        return dict(job)


@router.post("/relink")
async def relink_storage(body: RelinkBody):
    """After a finished, verified migrate: point library rows at the copy (only where it exists with the same SHA-256).
    dry_run lists the rows; a real run backs the database up into app_backups first and is one transaction."""
    from .. import db

    def work():
        with db._lock:
            return storage_relink.relink(body.role, storage.default_context(), db.get_db(), live_db_path=db.DB_PATH,
                                         dry_run=body.dry_run)
    try:
        return await asyncio.to_thread(work)
    except storage.StorageError as exc:
        raise _fail(exc)
