"""POST /api/mashup: combine two library tracks (full mix or a stem each) into a new library track (REM-015).

Rights are enforced here, in the backend, for BOTH inputs before any audio is read: source_rights.gate_track (an
uploaded track needs a recorded attestation; RIGHTS_REQUIRED otherwise) and voice.track_gate(row, 'export') (a track
made with a voice needs a live, in-scope, unexpired consent; CONSENT_REVOKED / RIGHTS_REQUIRED otherwise). A mashup
cannot carry two voice consents, so mixing tracks of two different voice profiles is refused (POLICY_VIOLATION).
The new track is model 'editor' (a project mix); a voice meta of a source is carried into it so the same consent keeps
gating its playback and export. Provenance of both sources is stored in params.l23_mashup and the audit chain.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .. import db, mashup
from ..l23 import source_rights, store, voice
from ..l23.errors import ErrorCode, L23Error

router = APIRouter(prefix="/api/mashup", tags=["mashup"])


class Source(BaseModel):
    track_id: int = Field(ge=1)
    stem: Optional[str] = Field(None, max_length=32)
    start_s: float = Field(0.0, ge=0.0, le=36000.0)
    end_s: Optional[float] = Field(None, gt=0.0, le=36000.0)


class MashupIn(BaseModel):
    a: Source
    b: Source
    mode: str = Field("layer", max_length=16)
    reference: str = Field("a", max_length=1)
    crossfade_s: float = Field(4.0, ge=0.0, le=8.0)
    match_tempo: bool = True
    match_key: bool = True
    title: Optional[str] = Field(None, max_length=200)


def _resolve(src: Source, label: str) -> tuple[Any, Path, dict[str, Any]]:
    row = db.get_track(src.track_id)
    if row is None or not Path(row["audio_path"]).exists():
        raise L23Error(ErrorCode.INVALID_INPUT, f"source {label}: track {src.track_id} or its audio not found", status=404)
    # Rights first: nothing below reads the audio for a source that is not cleared.
    gate = source_rights.gate_track(row, "mashup")
    prov = voice.track_gate(row, "export")
    path = Path(row["audio_path"])
    if src.stem:
        from .. import stems as stems_mod

        if src.stem not in stems_mod.STEM_NAMES:
            raise L23Error(ErrorCode.INVALID_INPUT, f"source {label}: unknown stem '{src.stem}'")
        stem_paths = json.loads(row["stems_json"]) if row["stems_json"] else {}
        sp = stem_paths.get(src.stem)
        if not sp or not Path(sp).exists():
            raise L23Error(ErrorCode.INVALID_INPUT, f"source {label}: track {src.track_id} has no '{src.stem}' stem", status=404)
        path = Path(sp)
    meta = {"track_id": src.track_id, "stem": src.stem, "rights_basis": gate["basis"],
            "origin": source_rights.track_origin(row), "start_s": src.start_s, "end_s": src.end_s,
            "voice_profile_id": prov["voice_profile_id"] if prov else None}
    return row, path, meta


def _run(body: MashupIn, rows_paths) -> tuple[Path, dict[str, Any]]:
    import soundfile as sf

    (_, pa, _), (_, pb, _) = rows_paths
    out, plan = mashup.make_mashup(pa, pb, a_range=(body.a.start_s, body.a.end_s), b_range=(body.b.start_s, body.b.end_s),
                                   mode=body.mode, crossfade_s=body.crossfade_s, reference=body.reference,
                                   match_tempo=body.match_tempo, match_key=body.match_key)
    d = db.model_dir("editor") / "mashup"
    d.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(out.tobytes()).hexdigest()
    p = d / f"mashup_{h[:16]}.wav"
    sf.write(str(p), out.T, mashup.SR, subtype="PCM_16")
    return p, {**plan, "sha256_float32": h}


@router.post("")
async def create_mashup(body: MashupIn) -> dict[str, Any]:
    if body.a.track_id == body.b.track_id and body.a.stem == body.b.stem and body.a.start_s == body.b.start_s:
        raise L23Error(ErrorCode.INVALID_INPUT, "a mashup needs two different sources (different track, stem or section)")
    resolved = []
    try:
        for label, src in (("a", body.a), ("b", body.b)):
            resolved.append(await asyncio.to_thread(_resolve, src, label))
    except L23Error as exc:
        if exc.code in (ErrorCode.RIGHTS_REQUIRED, ErrorCode.CONSENT_REVOKED):
            store.append_audit("ui", "mashup.blocked", f"tracks:{body.a.track_id},{body.b.track_id}",
                               {"code": exc.code.value, "message": exc.message[:200]})
        raise
    voices = {m["voice_profile_id"] for _, _, m in resolved if m["voice_profile_id"]}
    if len(voices) > 1:
        raise L23Error(ErrorCode.POLICY_VIOLATION, "sources use two different voice profiles; a mashup cannot carry both consents",
                       status=409)
    try:
        path, plan = await asyncio.to_thread(_run, body, resolved)
    except mashup.MashupError as exc:
        raise L23Error(ErrorCode.INVALID_INPUT, str(exc)) from None
    sources = [m for _, _, m in resolved]
    params: dict[str, Any] = {"l23_mashup": {"sources": sources, "plan": plan, "ai_generated": False,
                                             "method": "deterministic DSP (librosa stretch/shift), no model"}}
    for row, _, _ in resolved:  # carry a voice consent so its gate keeps applying to the derived track
        vm = voice.track_voice_meta(row)
        if vm:
            params["l23_voice"] = vm
            break
    title = (body.title or "").strip() or f"Mashup {body.a.track_id} x {body.b.track_id}"
    tid = await asyncio.to_thread(lambda: db.insert_track(
        model="editor", title=title, lyrics="", seed=None, duration_ms=plan["duration_s"] * 1000, wall_ms=None,
        params=params, audio_path=path, abc_path=None))
    store.append_audit("ui", "mashup.created", f"track:{tid}", {"sources": sources, "mode": body.mode,
                                                                  "sha256_float32": plan["sha256_float32"]})
    return {"id": tid, "title": title, "audio_url": f"/api/tracks/{tid}/audio", "provenance": params["l23_mashup"]}
