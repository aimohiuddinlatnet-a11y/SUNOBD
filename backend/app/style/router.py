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


@router.get("/recordings/{rid}/audio")
@_guard
def recording_audio(rid: str):
    """Audition a saved take (the person's own microphone recording or upload; never served to anyone else: loopback only)."""
    from fastapi.responses import Response
    data, m = recordings.read_bytes(rid)
    mt = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".webm": "audio/webm"}.get(m["suffix"], "application/octet-stream")
    return Response(content=data, media_type=mt)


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


# ------------------------------------------------------------------ REF-006 reference analysis of a library track
def _track_row(track_id: int):
    from .. import db
    row = db.get_track(track_id)
    if row is None:
        raise StyleError("NOT_FOUND", "track not found", 404)
    return row


@router.get("/tracks/{track_id}/analysis")
@_guard
def track_reference_analysis(track_id: int):
    """Tempo, key (with confidence), spectral / rhythm descriptors, structure, editable traits and estimated tags.
    An uploaded track needs a valid source-rights attestation (the same gate as stems / export)."""
    from pathlib import Path
    from ..l23 import source_rights
    row = _track_row(track_id)
    source_rights.gate_track(row, "reference_analysis")
    p = Path(row["audio_path"])
    if not p.exists():
        raise StyleError("NOT_FOUND", "audio file not found", 404)
    y, sr = analysis.decode_audio(p.read_bytes(), p.suffix.lower() or ".wav")
    a = analysis.analyze(y, sr)
    return _ok(track_id=track_id, analysis=a, traits=analysis.traits_from_analysis(a), tags=analysis.tags_from_analysis(a))


# ------------------------------------------------------------------ REF-011 originality review
class OriginalityIn(BaseModel):
    track_id: int
    against_track_ids: list[int] = []
    library: bool = False
    threshold: Optional[float] = None


class DecisionIn(BaseModel):
    decision: str
    note: str = ""


class ThresholdIn(BaseModel):
    threshold: float


def _sim_guard(fn):
    import functools
    from . import similarity

    @functools.wraps(fn)
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except similarity.SimilarityError as e:
            return _err(StyleError("INVALID_INPUT", str(e)))
    return w


@router.get("/originality/config")
def originality_config():
    from . import similarity
    return _ok(threshold=similarity.get_threshold(), default=similarity.DEFAULT_THRESHOLD)


@router.put("/originality/config")
@_sim_guard
def originality_set_config(body: ThresholdIn):
    from . import similarity
    return _ok(threshold=similarity.set_threshold(body.threshold))


@router.post("/originality/check", status_code=201)
@_guard
@_sim_guard
def originality_check(body: OriginalityIn):
    """Compare a generated take with chosen reference tracks and/or the library. Explicitly named references must pass
    the source-rights gate (an unattested upload is refused); library scanning silently skips tracks it may not read
    and lists them under `skipped`. The result is a persisted review that the user then accepts or sends back to regenerate."""
    from pathlib import Path
    from .. import db
    from ..l23 import source_rights
    from . import similarity
    cand = _track_row(body.track_id)
    source_rights.gate_track(cand, "originality_review")
    targets: dict[int, Any] = {}
    skipped: list[dict] = []
    for tid in body.against_track_ids:
        if tid == body.track_id:
            continue
        r = _track_row(tid)
        source_rights.gate_track(r, "originality_review")  # raises: an explicit reference must be authorised
        targets[tid] = r
    if body.library:
        for r in db.list_tracks()[:300]:
            tid = int(r["id"])
            if tid == body.track_id or tid in targets:
                continue
            try:
                source_rights.gate_track(r, "originality_review")
            except Exception as e:  # not authorised: skip, say so
                skipped.append({"track_id": tid, "reason": getattr(e, "code", None) and str(e.code.value) or "not authorised"})
                continue
            targets[tid] = r
    if not targets:
        raise StyleError("INVALID_INPUT", "choose at least one reference track or enable the library scan")
    thr = body.threshold if body.threshold is not None else similarity.get_threshold()
    if not 0.05 <= thr <= 0.99:
        raise StyleError("INVALID_INPUT", "threshold must be between 0.05 and 0.99")
    fc = similarity.fingerprint_file(Path(cand["audio_path"]))
    results = []
    for tid, r in targets.items():
        p = Path(r["audio_path"])
        if not p.exists():
            skipped.append({"track_id": tid, "reason": "audio file missing"})
            continue
        try:
            res = similarity.compare(fc, similarity.fingerprint_file(p))
        except similarity.SimilarityError as e:
            skipped.append({"track_id": tid, "reason": str(e)})
            continue
        results.append({"track_id": tid, "title": dict(r).get("title", ""), **res, "flagged": res["score"] >= thr})
    if not results:
        raise StyleError("INVALID_INPUT", "no reference could be compared: " + "; ".join(s["reason"] for s in skipped[:3]))
    return _ok(review=similarity.save_review(body.track_id, results, thr, skipped))


@router.get("/originality/reviews")
def originality_reviews(track_id: Optional[int] = None):
    from . import similarity
    return _ok(items=similarity.list_reviews(track_id))


@router.get("/originality/reviews/{rid}")
@_guard
@_sim_guard
def originality_review(rid: str):
    from . import similarity
    return _ok(review=similarity.get_review(rid))


@router.post("/originality/reviews/{rid}/decision")
@_guard
@_sim_guard
def originality_decision(rid: str, body: DecisionIn):
    from . import similarity
    from ..l23 import store as l23_store
    r = similarity.decide(rid, body.decision, body.note)
    l23_store.append_audit("ui", "style.originality.decision", f"track:{r['candidate_track_id']}",
                           {"review": rid, "decision": body.decision, "flagged": r["flagged"], "top_score": r["top_score"]})
    return _ok(review=r)


class FromTrackIn(BaseModel):
    track_id: int
    name: str


@router.post("/profiles/from-track", status_code=201)
@_guard
def profile_from_track(body: FromTrackIn):
    """REF-005: a library track (generated, or an upload with a valid attestation) becomes an editable trait profile.
    Only abstract traits are kept; the profile never carries reference audio (no source hash)."""
    from pathlib import Path
    from ..l23 import source_rights
    row = _track_row(body.track_id)
    source_rights.gate_track(row, "style_profile")
    p = Path(row["audio_path"])
    if not p.exists():
        raise StyleError("NOT_FOUND", "audio file not found", 404)
    y, sr = analysis.decode_audio(p.read_bytes(), p.suffix.lower() or ".wav")
    a = analysis.analyze(y, sr)
    t = analysis.traits_from_analysis(a)
    t["descriptors"] = t["descriptors"] + analysis.tags_from_analysis(a)["instruments"][:2]
    return _ok(profile=_public(profiles._new(body.name, "track", profiles._clean_traits(t), a)))


@router.get("/tracks/{track_id}/gate")
@_guard
def track_gate(track_id: int):
    """Cheap rights probe (no analysis): 200 if the track may be used as a reference, else the usual RIGHTS_REQUIRED 403."""
    from ..l23 import source_rights
    return _ok(**source_rights.gate_track(_track_row(track_id), "reference_gate"))
