"""/api/l23/voice: voice profile lifecycle, assets, jobs, export gate. Decisions that grant or widen a voice's use
(challenge verification, activation, consent re-binding, model approval, export, deletion, private previews) need
the trusted-UI header, which the MCP client never sends. Responses carry metadata only: no paths, no audio bytes
except the explicit trusted preview endpoints."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from .. import db
from . import source_rights, trust, voice, voice_runtime, wiring
from .errors import SCHEMA_VERSION, ErrorCode, L23Error

router = APIRouter(prefix="/api/l23/voice", tags=["l23-voice"])
TRUSTED_UI_HEADER = trust.UI_SESSION_HEADER


def _wrap(**data: Any) -> dict:
    return {"schema_version": SCHEMA_VERSION, **data}


def _trusted_request(request: Request, what: str) -> None:
    """Trusted desktop UI only: the per-session secret AND not the MCP actor (X-L23-Actor: mcp), identically for
    direct API calls and MCP."""
    if not source_rights.is_trusted_request(request.headers):
        store_audit_denied(request, what)
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, f"{what} is only available from the trusted desktop UI",
                       hint=f"Use the desktop app; it sends the per-session {trust.UI_SESSION_HEADER} header.", status=403)


def store_audit_denied(request: Request, what: str) -> None:
    from . import store
    store.append_audit(source_rights.actor_of(request.headers), "voice.denied", what, {"reason": "not trusted"})


def _trusted(value: Optional[str], what: str) -> None:
    # per-session secret from POST /api/l23/ui-session (app/l23/trust.py); MCP never has it
    trust.require_trusted(value, what)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnrollIn(_Strict):
    name: str
    owner: str
    consent_id: str


class ChallengeIn(_Strict):
    language: str = "en"


class ReviewIn(_Strict):
    decision: str
    reviewer: str


class ActivateIn(_Strict):
    reviewer: str


class RebindIn(_Strict):
    consent_id: str
    reviewer: str


class SettingsIn(_Strict):
    pitch_shift: Optional[int] = None
    range_low_midi: Optional[int] = None
    range_high_midi: Optional[int] = None


class LibraryAssetIn(_Strict):
    track_id: int
    role: str
    stem: Optional[str] = None


class JobIn(_Strict):
    kind: str
    voice_profile_id: str
    purpose: str
    params: dict = {}
    project_id: Optional[str] = None
    commercial: bool = False
    source_rights: Optional[dict] = None  # rights declaration for an uploaded guide recording (voice_convert / voice_infer)


class ExportIn(_Strict):
    project_id: Optional[str] = None
    commercial: bool = False


@router.get("/runtimes")
async def runtimes():
    items = await asyncio.to_thread(lambda: [voice_runtime.availability(r) for r in voice_runtime.RUNTIMES])
    return _wrap(items=items, task_runtime=voice_runtime.TASK_RUNTIME)


@router.post("/profiles", status_code=201)
def enroll(body: EnrollIn):
    return _wrap(profile=voice.enroll(body.name, body.owner, body.consent_id))


@router.get("/profiles/{profile_id}")
def profile(profile_id: str):
    return _wrap(profile=voice.get_profile(profile_id))


@router.post("/profiles/{profile_id}/challenge", status_code=201)
def challenge(profile_id: str, body: ChallengeIn):
    return _wrap(challenge=voice.issue_challenge(profile_id, body.language))


@router.post("/profiles/{profile_id}/assets", status_code=201)
async def add_asset(profile_id: str, file: UploadFile = File(...), role: str = Form(...), source: str = Form(...),
                    take_id: Optional[str] = Form(None), challenge_id: Optional[str] = Form(None),
                    trim_start_s: float = Form(0.0), trim_end_s: Optional[float] = Form(None)):
    data = await file.read(voice.MAX_ASSET_BYTES + 1)
    if source == "library":
        raise L23Error(ErrorCode.INVALID_INPUT, "use /assets/from-library for library tracks")
    a = await asyncio.to_thread(voice.add_asset, profile_id, data, role, source, take_id, challenge_id, None,
                                trim_start_s, trim_end_s)
    return _wrap(asset=a)


@router.post("/profiles/{profile_id}/assets/from-library", status_code=201)
async def add_library_asset(profile_id: str, body: LibraryAssetIn, request: Request):
    _trusted_request(request, "using a library track as a voice recording")
    a = await asyncio.to_thread(voice.add_asset_from_library, profile_id, body.track_id, body.role, body.stem)
    return _wrap(asset=a)


@router.get("/profiles/{profile_id}/assets/{asset_id}/audio")
def asset_audio(profile_id: str, asset_id: str,
                x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "voice recording preview")
    return FileResponse(voice.asset_audio(profile_id, asset_id), media_type="audio/wav",
                        headers={"Cache-Control": "no-store"})


@router.post("/challenges/{challenge_id}/review")
def review_challenge(challenge_id: str, body: ReviewIn,
                     x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "challenge verification")
    return _wrap(challenge=voice.verify_challenge(challenge_id, body.decision, body.reviewer))


@router.post("/profiles/{profile_id}/activate")
def activate(profile_id: str, body: ActivateIn,
             x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "voice activation")
    return _wrap(profile=voice.activate(profile_id, body.reviewer))


@router.post("/profiles/{profile_id}/consent")
def rebind(profile_id: str, body: RebindIn, x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "consent re-binding")
    return _wrap(profile=voice.rebind_consent(profile_id, body.consent_id, body.reviewer))


@router.patch("/profiles/{profile_id}/settings")
def settings(profile_id: str, body: SettingsIn):
    return _wrap(profile=voice.update_settings(profile_id, body.pitch_shift, body.range_low_midi, body.range_high_midi))


@router.delete("/profiles/{profile_id}")
async def delete(profile_id: str, x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "voice deletion")
    res = await asyncio.to_thread(voice.delete_profile, profile_id, "ui")
    res["gen_jobs_cancelled"] = await wiring.cancel_jobs(res["gen_jobs_to_cancel"])
    return _wrap(**res)


@router.post("/jobs", status_code=201)
async def submit(body: JobIn, background: BackgroundTasks, request: Request):
    _trusted_request(request, "voice conversion / training")  # WP-03: never from MCP or a bare API client
    job = await asyncio.to_thread(voice.submit_job, body.kind, body.voice_profile_id, body.purpose, body.params,
                                  body.project_id, body.commercial, source_rights.actor_of(request.headers),
                                  body.source_rights, True)
    background.add_task(voice.run_job, job["id"])  # one at a time (voice._run_lock); rights re-checked at start
    return _wrap(job=job)


@router.get("/jobs/{job_id}")
def job(job_id: str):
    return _wrap(job=voice.get_job(job_id))


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str):
    return _wrap(job=voice.cancel_job(job_id))


@router.post("/models/{model_id}/review")
def review_model(model_id: str, body: ReviewIn,
                 x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "model approval")
    return _wrap(model=voice.review_model(model_id, body.decision, body.reviewer))


@router.get("/outputs/{output_id}/provenance")
def provenance(output_id: str):
    return _wrap(provenance=voice.output_provenance(output_id))


@router.get("/outputs/{output_id}/audio")
def output_audio(output_id: str, x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "voice output preview")
    return FileResponse(voice.output_audio(output_id), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.post("/outputs/{output_id}/export")
def export(output_id: str, body: ExportIn, x_l23_trusted_ui: Optional[str] = Header(None, alias=TRUSTED_UI_HEADER)):
    _trusted(x_l23_trusted_ui, "voice export")
    return _wrap(provenance=voice.export_output(output_id, body.project_id, body.commercial, "ui"))


@router.get("/export-check")
def export_check(track_id: int = Query(..., ge=1), project_id: Optional[str] = Query(None, max_length=64),
                 commercial: bool = Query(False)):
    """Dry run of the export gate for a library track (UI/API/MCP). Nothing is recorded or exported."""
    row = db.get_track(track_id)
    if row is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown track id", status=404)
    prov = voice.track_gate(row, "export", project_id, commercial)
    source_rights.require_track_usable_dry(row)  # W4: an uploaded track with no valid attestation is NOT exportable (same answer as the real download)
    return _wrap(ok=True, track_id=track_id, voice=prov is not None, provenance=prov)


def provenance_header(prov: dict) -> str:
    """Compact ASCII JSON for the X-L23-Provenance download header."""
    return json.dumps(prov, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
