"""Minimal /api/l23 API. No endpoint grants consent without the review step."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Header, Query
from pydantic import BaseModel

from . import rights, store, wiring
from .errors import SCHEMA_VERSION, ErrorCode, L23Error

router = APIRouter(prefix="/api/l23", tags=["l23"])
TRUSTED_UI_HEADER = "X-L23-Trusted-UI"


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


@router.get("/audit")
def audit(limit: int = Query(50, ge=1, le=500), after_id: int = Query(0, ge=0)):
    page = store.list_audit(limit, after_id)
    return _wrap(**page, chain=store.verify_audit_chain())


@router.post("/consents", status_code=201)
def create_consent(body: ConsentIn):
    c = store.create_consent(body.subject_name, body.kind, body.allowed_purposes, body.allowed_projects,
                             body.commercial, body.expires_at, body.document_ref)
    return _wrap(consent=c)


@router.post("/consents/{consent_id}/review")
def review_consent(consent_id: str, body: ReviewIn,
                   x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    # TRUSTED-UI-ONLY: the header only proves the caller meant to act as the review UI. It is not authentication.
    # Real enforcement comes with the API token work (docs/audit/p3_followup.md, LocalOnlyMiddleware token mode).
    if not x_l23_trusted_ui:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "consent review is only available from the trusted review UI",
                       hint=f"Send the {TRUSTED_UI_HEADER} header from the review screen.", status=403)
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
