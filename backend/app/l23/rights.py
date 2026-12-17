"""Rights checks for voice use. A checkbox is not consent: only a consent approved by a reviewer counts.

check_voice_use must be called again at use time (right before the engine call), not only at submit time, so a
revoke between the two is honoured.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from .. import db
from . import store
from .errors import ErrorCode, L23Error

ANY = "*"  # allowed_projects / allowed_purposes wildcard; an empty list permits nothing


def check_voice_use(voice_profile_id: str, purpose: str, project_id: Optional[str] = None,
                    now: Optional[datetime] = None, commercial: bool = False) -> dict:
    """Return the approved consent record or raise RIGHTS_REQUIRED / CONSENT_REVOKED."""
    now = now or datetime.now(timezone.utc)
    if not isinstance(voice_profile_id, str) or not voice_profile_id or not isinstance(purpose, str) or not purpose:
        raise L23Error(ErrorCode.INVALID_INPUT, "voice_profile_id and purpose are required")
    with db._lock:
        profile = store.get_voice_profile(voice_profile_id)
        consent = store.get_consent(profile["consent_id"]) if profile else None
    if profile is None or consent is None:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "voice profile has no recorded consent")
    if profile.get("deleted_at"):
        raise L23Error(ErrorCode.CONSENT_REVOKED, "this voice profile was deleted")
    if profile["status"] == "revoked" or consent["status"] == "revoked" or consent["revoked_at"]:
        raise L23Error(ErrorCode.CONSENT_REVOKED, "consent for this voice was revoked")
    if profile["status"] != "active":
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "voice profile is not active")
    if consent["status"] != "approved" or not consent["reviewer"] or not consent["granted_at"]:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "consent has not been approved by a reviewer")
    exp = store.parse_ts(consent["expires_at"])
    if exp is not None and exp <= now:
        raise L23Error(ErrorCode.CONSENT_REVOKED, "consent has expired")
    purposes = consent["allowed_purposes"]
    if purpose not in purposes and ANY not in purposes:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, f"consent does not allow purpose '{purpose}'")
    projects = consent["allowed_projects"]
    if ANY not in projects and (project_id is None or str(project_id) not in projects):
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "consent does not cover this project")
    if commercial and not consent["commercial"]:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "consent does not allow commercial use")
    return consent


def _jobs_for_profiles(c, profile_ids: list[str]) -> list[int]:
    """Queued or running jobs whose request_json names one of the profiles (read-only; the queue is not touched)."""
    if not profile_ids:
        return []
    marks = ",".join("?" * len(profile_ids))
    rows = c.execute(
        "SELECT id FROM jobs WHERE status IN ('queued','running') AND "
        f"json_extract(request_json, '$.voice_profile_id') IN ({marks}) ORDER BY id", profile_ids).fetchall()
    return [int(r["id"]) for r in rows]


def revoke(consent_id: str, actor: str = "ui") -> list[int]:
    """Revoke a consent and mark its voice profiles unusable.

    Returns the ids of queued/running jobs that reference an affected profile. The caller (job queue owner) is
    expected to cancel them; this function does not edit the queue. Revoking twice is harmless.
    """
    with db._lock:
        c = store.conn()
        r = c.execute("SELECT status FROM consent_record WHERE id=?", (consent_id,)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown consent id")
        ts = store.now_iso()
        c.execute("UPDATE consent_record SET status='revoked', revoked_at=COALESCE(revoked_at, ?) WHERE id=?",
                  (ts, consent_id))
        pids = [x["id"] for x in c.execute("SELECT id FROM voice_profile WHERE consent_id=?", (consent_id,))]
        c.execute("UPDATE voice_profile SET status='revoked' WHERE consent_id=?", (consent_id,))
        jobs = _jobs_for_profiles(c, pids)
        from . import voice  # voice jobs/outputs/models of the same profiles (VOX-011), same transaction
        vres = voice.on_revoke_locked(c, pids)
        store._append_audit(c, actor, "consent.revoke", consent_id,
                            {"previous_status": r["status"], "voice_profiles": pids, "jobs_to_cancel": jobs, **vres})
        c.commit()
    return jobs


def check_request(request: dict, now: Optional[datetime] = None) -> dict:
    """Dry-run of a job request dict: rights + idempotency, nothing executed or recorded."""
    if not isinstance(request, dict):
        raise L23Error(ErrorCode.INVALID_INPUT, "request must be an object")
    out: dict = {"rights": {"checked": False}, "idempotency": {"status": "none", "job_id": None}}
    pid = request.get("voice_profile_id")
    if pid:
        consent = check_voice_use(str(pid), str(request.get("purpose") or ""), request.get("project_id"), now,
                                  commercial=bool(request.get("commercial", False)))
        out["rights"] = {"checked": True, "consent_id": consent["id"], "expires_at": consent["expires_at"]}
    key = request.get("idempotency_key")
    if key is not None:
        body = {k: v for k, v in request.items() if k != "idempotency_key"}
        out["idempotency"] = store.check_idempotency(key, body)
    return out
