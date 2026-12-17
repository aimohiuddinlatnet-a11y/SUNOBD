"""/api/style: reference analysis, style profiles, conditioning assembly, record upload. Local only, CPU only."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import analysis, profiles, recordings
from .profiles import StyleError

router = APIRouter(prefix="/api/style", tags=["style"])
SCHEMA = 1
MAX_UPLOAD = recordings.MAX_BYTES


def _ok(**d: Any) -> dict:
    return {"schema_version": SCHEMA, **d}


def _public(p: dict) -> dict:
    """Never leak anything but abstract data (there is nothing else in a profile, but be explicit)."""
    return {k: p.get(k) for k in ("id", "name", "kind", "revision", "traits", "analysis", "attestation", "source_sha256",
                                  "revisions", "created_at", "updated_at", "contains_audio", "voice_identity", "audit_id")
            } | {"reference_audio_allowed": profiles.reference_allowed(p), "attestation_state": profiles.attestation_state(p)}


def _err(e: StyleError) -> JSONResponse:
    return JSONResponse(status_code=e.status, content={"schema_version": SCHEMA, "ok": False, "error": {"code": e.code, "message": str(e)}})


def _guard(fn):
    import functools

    @functools.wraps(fn)
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except StyleError as e:
            return _err(e)
        except analysis.AnalysisError as e:
            return _err(StyleError("INVALID_AUDIO", str(e)))
    return w


def _require_ui(request: Request) -> None:
    """A reference attestation is a statement by the person at the desktop UI (WP09): the per-session secret is required;
    MCP and bare API clients are refused (RIGHTS_REQUIRED, 403) before any audio is decoded."""
    from ..l23 import source_rights
    from ..l23 import store as l23_store
    if not source_rights.is_trusted_request(request.headers):
        l23_store.append_audit(source_rights.actor_of(request.headers), "source.blocked", "style attestation",
                               {"kind": "style_attestation", "reason": "not the trusted UI session"})
        raise StyleError("RIGHTS_REQUIRED", "a reference attestation can only be made from the trusted desktop UI", 403)


def _analyze(data: bytes, name: str, start: Optional[float] = None, end: Optional[float] = None) -> tuple[dict, dict]:
    y, sr = analysis.decode_audio(data, "." + name.rsplit(".", 1)[-1].lower() if "." in name else ".bin")
    if start is not None or end is not None:
        a = int(max(0.0, start or 0.0) * sr)
        b = int((end if end is not None else y.size / sr) * sr)
        y = y[a:max(a, b)]
    a = analysis.analyze(y, sr)
    return a, analysis.traits_from_analysis(a)


class AttestIn(BaseModel):
    rights_holder: str = ""
    basis: str = ""
    document_ref: Optional[str] = None
    confirmed: bool = False
    expires_at: Optional[str] = None  # ISO-8601, optional (omitted = no expiry)


class FromRecordingIn(BaseModel):
    recording_id: str
    name: str
    attestation: AttestIn
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


class TraitsIn(BaseModel):
    name: str
    traits: dict


class ReviseIn(BaseModel):
    traits: dict = {}
    name: Optional[str] = None
    note: str = ""
    restore_revision: Optional[int] = None


class BlendItem(BaseModel):
    id: str
    weight: float = 1.0


class ConditioningIn(BaseModel):
    profiles: list[BlendItem]
    caption: str = ""
    overrides: dict = {}


class ArtistIn(BaseModel):
    text: str


class ArtistApproveIn(BaseModel):
    name: str
    traits: dict
    approved: bool = False


@router.post("/recordings", status_code=201)
@_guard
def upload_recording(audio: UploadFile = File(...), source: str = Form("mic")):
    data = audio.file.read(MAX_UPLOAD + 1)
    return _ok(recording=recordings.save(data, audio.filename or "", source))


@router.get("/recordings")
def list_recordings():
    return _ok(items=recordings.list_all())


@router.delete("/recordings/{rid}")
@_guard
def delete_recording(rid: str):
    recordings.delete(rid)
    return _ok(deleted=rid)


@router.post("/profiles/from-reference", status_code=201)
@_guard
def from_reference(request: Request, audio: UploadFile = File(...), name: str = Form(...), attestation: str = Form(...),
                   start_sec: Optional[float] = Form(None), end_sec: Optional[float] = Form(None)):
    _require_ui(request)
    try:
        att = json.loads(attestation)
    except ValueError:
        raise StyleError("INVALID_INPUT", "attestation must be a JSON object")
    profiles.validate_attestation(att)  # rights first, before decoding anything
    data = audio.file.read(MAX_UPLOAD + 1)
    if not data or len(data) > MAX_UPLOAD:
        raise StyleError("INVALID_INPUT", "audio is empty or larger than 100 MB")
    a, t = _analyze(data, audio.filename or "", start_sec, end_sec)
    p = profiles.create_from_analysis(name, a, t, att, hashlib.sha256(data).hexdigest())
    return _ok(profile=_public(p))


@router.post("/profiles/from-recording", status_code=201)
@_guard
def from_recording(request: Request, body: FromRecordingIn):
    _require_ui(request)
    profiles.validate_attestation(body.attestation.model_dump())
    data, m = recordings.read_bytes(body.recording_id)
    a, t = _analyze(data, "x" + m["suffix"], body.start_sec, body.end_sec)
    p = profiles.create_from_analysis(body.name, a, t, body.attestation.model_dump(), m["sha256"])
    return _ok(profile=_public(p))


@router.post("/profiles/from-traits", status_code=201)
@_guard
def from_traits(body: TraitsIn):
    return _ok(profile=_public(profiles.create_from_traits(body.name, body.traits)))


@router.post("/profiles/{pid}/revoke-attestation")
@_guard
def revoke_attestation(pid: str):
    """Restriction (like source-rights revoke): no UI session needed. Reference audio is refused afterwards."""
    return _ok(profile=_public(profiles.revoke_attestation(pid)))


@router.get("/profiles")
def list_profiles():
    return _ok(items=profiles.list_profiles())


@router.get("/profiles/{pid}")
@_guard
def get_profile(pid: str):
    return _ok(profile=_public(profiles.get(pid)))


@router.patch("/profiles/{pid}")
@_guard
def revise(pid: str, body: ReviseIn):
    if body.restore_revision is not None:
        return _ok(profile=_public(profiles.restore_revision(pid, body.restore_revision)))
    return _ok(profile=_public(profiles.update_traits(pid, body.traits, body.name, body.note)))


@router.delete("/profiles/{pid}")
@_guard
def delete_profile(pid: str):
    profiles.delete(pid)
    return _ok(deleted=pid)


@router.post("/profiles/{pid}/verify-reference")
@_guard
def verify_reference(pid: str, audio: UploadFile = File(...)):
    data = audio.file.read(MAX_UPLOAD + 1)
    return _ok(matches=profiles.verify_reference(pid, data), reference_audio_allowed=profiles.reference_allowed(profiles.get(pid)))


@router.post("/conditioning")
@_guard
def conditioning(body: ConditioningIn):
    return _ok(conditioning=profiles.build_conditioning([i.model_dump() for i in body.profiles], body.caption, body.overrides))


@router.post("/artist-descriptor")
@_guard
def artist_descriptor(body: ArtistIn):
    return _ok(**profiles.artist_descriptor(body.text))


@router.post("/artist-descriptor/approve", status_code=201)
@_guard
def artist_descriptor_approve(body: ArtistApproveIn):
    if not body.approved:
        raise StyleError("APPROVAL_REQUIRED", "the trait rewrite must be approved by the user", 403)
    return _ok(profile=_public(profiles.create_from_traits(body.name, body.traits, kind="artist_descriptor")))
