"""Minimal /api/l23 API. No endpoint grants consent without the review step."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Header, Query, Request
from pydantic import BaseModel

from . import rights, source_rights, store, trust, wiring
from .errors import SCHEMA_VERSION, ErrorCode, L23Error

router = APIRouter(prefix="/api/l23", tags=["l23"])
TRUSTED_UI_HEADER = trust.UI_SESSION_HEADER


def _wrap(**data: Any) -> dict:
    return {"schema_version": SCHEMA_VERSION, **data}


class ConsentIn(BaseModel):
    subject_name: str
    kind: str
    allowed_purposes: list[str]
    allowed_projects: list[str]
    commercial: bool = False
    expires_at: Optional[str] = None
    document_ref: Optional[str] = None


class ReviewIn(BaseModel):
    decision: str
    reviewer: str
    document_ref: Optional[str] = None


@router.post("/ui-session")
def ui_session(request: Request):
    """Bootstrap for the served UI / desktop shell only: loopback peer + loopback Origin. MCP never calls this."""
    client = request.client.host if request.client else None
    if not trust.bootstrap_allowed(client, request.headers.get("origin"), request.headers.get("host")):
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "the UI session secret is only issued to the served UI",
                       hint="Call from the app window (loopback origin).", status=403)
    return _wrap(header=trust.UI_SESSION_HEADER, secret=trust.session_secret())


@router.get("/audit")
def audit(limit: int = Query(50, ge=1, le=500), after_id: int = Query(0, ge=0)):
    page = store.list_audit(limit, after_id)
    return _wrap(**page, chain=store.verify_audit_chain())


class SourceRightsIn(BaseModel):
    track_id: int
    holder: str
    attested: bool


@router.post("/source-rights")
def attest_source_rights(body: SourceRightsIn,
                         x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    """Record that the person at the UI holds the rights to an uploaded track (needed before stems / export of it)."""
    trust.require_trusted(x_l23_trusted_ui, "source-rights attestation")
    if body.attested is not True:
        raise L23Error(ErrorCode.INVALID_INPUT, "attested must be true")
    return _wrap(source_rights=source_rights.attest_track(body.track_id, body.holder))


@router.post("/consents", status_code=201)
def create_consent(body: ConsentIn):
    c = store.create_consent(body.subject_name, body.kind, body.allowed_purposes, body.allowed_projects,
                             body.commercial, body.expires_at, body.document_ref)
    return _wrap(consent=c)


@router.post("/consents/{consent_id}/review")
def review_consent(consent_id: str, body: ReviewIn,
                   x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    trust.require_trusted(x_l23_trusted_ui, "consent review")
    return _wrap(consent=store.review_consent(consent_id, body.decision, body.reviewer, body.document_ref))


@router.post("/consents/{consent_id}/revoke")
async def revoke_consent(consent_id: str):
    ids = rights.revoke(consent_id)
    cancelled = await wiring.cancel_jobs(ids)  # the queue's own cancel: queued -> cancelled, running -> flagged
    if ids:
        store.append_audit("ui", "consent.revoke_cancel_jobs", consent_id, {"jobs": ids, "cancelled": cancelled})
    return _wrap(consent_id=consent_id, jobs_to_cancel=ids, jobs_cancelled=cancelled)


@router.get("/voice-profiles")
def voice_profiles():
    return _wrap(items=store.list_voice_profiles())


@router.post("/jobs/check")
def jobs_check(request: dict):
    return _wrap(ok=True, **rights.check_request(request))
