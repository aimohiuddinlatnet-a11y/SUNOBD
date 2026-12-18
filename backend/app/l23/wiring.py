"""Glue between the job queue (routes_jobs.py, gen_queue.py) and the L23 rights layer.

Job request fields (inside batch[i].request, stored in jobs.request_json): voice_profile_id (the switch; the revoke
query in rights.py reads $.voice_profile_id), purpose (default "render"), project_id, commercial. They are removed
from the request before it reaches an engine. Jobs without voice_profile_id are untouched.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from .. import db
from . import rights, source_rights, store
from .errors import ErrorCode, L23Error

VOICE_KEYS = ("voice_profile_id", "purpose", "project_id", "commercial", "source_rights")
DEFAULT_PURPOSE = "render"


def _check(request: dict) -> Optional[dict]:
    pid = request.get("voice_profile_id")
    if pid is None or pid == "":
        return None
    if not isinstance(pid, str):
        raise L23Error(ErrorCode.INVALID_INPUT, "voice_profile_id must be a string")
    return rights.check_voice_use(pid, str(request.get("purpose") or DEFAULT_PURPOSE), request.get("project_id"),
                                  commercial=bool(request.get("commercial", False)))


def _audit(action: str, subject: str, details: dict) -> None:
    store.append_audit("queue", action, subject, details)


def submit_gate(key: Optional[str], engine: str, entries: list[dict], audio: Optional[bytes],
                trusted: bool = False) -> Optional[list[int]]:
    """Run before jobs are inserted. Returns the original job ids on an idempotent replay, else None.
    Raises L23Error: INVALID_INPUT (key reused with another payload), RIGHTS_REQUIRED / CONSENT_REVOKED."""
    if key is not None:
        rec = store.check_idempotency(key, _payload(engine, entries, audio))
        if rec["status"] == "replay":
            if rec["job_id"]:
                return [int(x) for x in json.loads(rec["job_id"])]
            raise L23Error(ErrorCode.INVALID_INPUT, "a request with this idempotency key is still being created")
    for i, e in enumerate(entries):
        req = e["request"]
        try:
            _check(req)
        except L23Error as exc:
            if req.get("voice_profile_id"):
                _audit("job.submit_blocked", str(req.get("voice_profile_id")),
                       {"code": exc.code.value, "engine": engine, "batch_index": i})
            raise
        try:
            source_rights.refuse_own_claim_on_library_upload(req.get("source_rights"), audio)  # risk 3 hardening
            source_rights.resolve(req, audio is not None, trusted, e.get("save"))
        except L23Error as exc:
            _audit("job.submit_blocked", "source_rights", {"code": exc.code.value, "engine": engine, "batch_index": i,
                                                           "reason": exc.message})
            raise
    return None


def _payload(engine: str, entries: list[dict], audio: Optional[bytes]) -> dict:
    return {"engine": engine, "entries": entries, "audio_sha256": hashlib.sha256(audio).hexdigest() if audio else None}


def submit_done(key: Optional[str], engine: str, entries: list[dict], audio: Optional[bytes],
                ids: list[int]) -> list[int]:
    """Run after insert: record the key and the audit events. If another request claimed the key meanwhile, cancel
    these jobs and return the original ids."""
    if key is not None:
        rec = store.record_idempotency(key, _payload(engine, entries, audio), json.dumps(ids))
        if rec["status"] == "replay" and rec["job_id"] and json.loads(rec["job_id"]) != ids:
            for i in ids:
                db.cancel_queued_job(i)
            return [int(x) for x in json.loads(rec["job_id"])]
    sha = hashlib.sha256(audio).hexdigest() if audio else None
    for jid, e in zip(ids, entries):
        rec = source_rights.resolve(e["request"], audio is not None, True, e.get("save"))
        if rec is not None:  # D-002: every source-taking job leaves a rights record + audit event
            source_rights.record(rec, "job.submit", job_id=jid, sha256=sha)
        pid = e["request"].get("voice_profile_id")
        if pid:
            _audit("job.submit", str(pid), {"job_id": jid, "engine": engine,
                                            "purpose": str(e["request"].get("purpose") or DEFAULT_PURPOSE)})
    return ids


def start_gate(job_id: int, request: dict, has_audio: bool = False, save: Optional[dict] = None) -> dict:
    """Run right before the engine call. Returns the request without the voice rights fields. A failed check raises
    gen_queue.JobError whose text starts with the error code (CONSENT_REVOKED / RIGHTS_REQUIRED)."""
    try:
        rec = source_rights.resolve(request, has_audio, True, save)  # expiry / revocation / mismatch re-checked now
        if rec is not None and not source_rights.job_recorded(job_id):
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "no source-rights record exists for this job")
    except L23Error as exc:
        _audit("job.start_blocked", "source_rights", {"job_id": job_id, "code": exc.code.value, "reason": exc.message})
        from ..gen_queue import JobError
        raise JobError(f"{exc.code.value}: {exc.message}") from exc
    if not request.get("voice_profile_id"):
        return {k: v for k, v in request.items() if k != "source_rights"}
    try:
        _check(request)
    except L23Error as exc:
        _audit("job.start_blocked", str(request.get("voice_profile_id")), {"job_id": job_id, "code": exc.code.value})
        from ..gen_queue import JobError
        raise JobError(f"{exc.code.value}: {exc.message}") from exc
    return {k: v for k, v in request.items() if k not in VOICE_KEYS}


def library_audit(actor_header: Optional[str], action: str, subject: str, details: Optional[dict] = None) -> None:
    """D-C2: destructive library actions (trash, restore, purge, bulk, collection/project delete) in the audit chain.
    The actor is 'mcp' when the MCP server sent X-L23-Actor: mcp, else 'ui'."""
    store.append_audit("mcp" if (actor_header or "").strip().lower() == "mcp" else "ui", action, subject, details or {})


async def cancel_jobs(job_ids: list[int]) -> list[int]:
    """Cancel through the queue's own cancel (queued -> cancelled, running -> cancel requested)."""
    from ..gen_queue import queue
    done = []
    for jid in job_ids:
        row = await queue.cancel(jid)
        if row is not None:
            done.append(jid)
    return done
