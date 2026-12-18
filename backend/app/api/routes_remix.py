"""CPU-only remix tools over library tracks: remaster presets (REM-012), seamless loop export (REM-016), and the
objective checks the cover / repaint / extend panels show (REM-002/003/005/007: preservation, seam, onset alignment).

Every route that reads a track's audio passes the same rights gates as stems / mashup (source_rights.gate_track and
voice.track_gate) BEFORE reading audio. Outputs are new library tracks (model 'editor') whose params carry what was
done and measured; nothing is uploaded anywhere and no model runs. Nothing here is a listening verdict.
"""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import db, remaster, remix_metrics as rm
from ..l23 import source_rights, store, voice
from ..l23.errors import ErrorCode, L23Error

router = APIRouter(prefix="/api/remix", tags=["remix"])


def _audio_row(track_id: int, action: str):
    row = db.get_track(track_id)
    if row is None or not Path(row["audio_path"]).exists():
        raise L23Error(ErrorCode.INVALID_INPUT, f"track {track_id} or its audio not found", status=404)
    gate = source_rights.gate_track(row, action)
    voice.track_gate(row, "export")
    return row, gate


def _derived_params(row, body: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = dict(body)
    vm = voice.track_voice_meta(row)
    if vm:
        params["l23_voice"] = vm  # the consent that gated the source keeps gating the derived track
    return params


def _save_wav(kind: str, y, sr: int, subtype: str = "PCM_24") -> tuple[Path, str]:
    d = db.model_dir("editor") / kind
    h = hashlib.sha256(y.tobytes()).hexdigest()
    p = d / f"{kind}_{h[:16]}.wav"
    rm.write_wav(p, y, sr, subtype)
    return p, h


class RemasterIn(BaseModel):
    track_id: int = Field(ge=1)
    preset: str = Field("normal", max_length=12)
    title: Optional[str] = Field(None, max_length=200)


@router.get("/remaster/presets")
async def remaster_presets() -> dict[str, Any]:
    return {"presets": {k: {"target_lufs": v["target_lufs"], "ceiling_db": v["ceiling_db"]} for k, v in remaster.PRESETS.items()},
            "kind": "dsp", "generative": False,
            "note": "DSP mastering chain (EQ, 3-band compressor, loudness normalisation, peak limiter). A generative remaster "
                    "pass is not available and is never presented as this."}


def _remaster_run(body: RemasterIn, row) -> tuple[int, dict[str, Any]]:
    y, sr = rm.load_audio(row["audio_path"])
    out, rep = remaster.remaster(y, sr, body.preset)
    matched = rep.pop("_matched")
    p, h = _save_wav("remaster", out, sr)
    ab_path = None
    if matched is not None:
        ab_path, _ = _save_wav("remaster", matched, sr, subtype="FLOAT")  # float: a gain-raised original must not clip
    rep["sha256_float32"] = h
    rep["source_track_id"] = int(row["id"])
    rep["ab_original_file"] = str(ab_path) if ab_path else None
    title = (body.title or "").strip() or f"{row['title'] or 'Track ' + str(row['id'])} (remaster {body.preset})"
    tid = db.insert_track(model="editor", title=title, lyrics="", seed=None,
                          duration_ms=out.shape[1] * 1000.0 / sr, wall_ms=None,
                          params=_derived_params(row, {"l23_remaster": rep}), audio_path=p, abc_path=None)
    return tid, rep


@router.post("/remaster")
async def create_remaster(body: RemasterIn) -> dict[str, Any]:
    if body.preset not in remaster.PRESETS:
        raise L23Error(ErrorCode.INVALID_INPUT, "preset must be subtle, normal or high")
    row, _ = await asyncio.to_thread(_audio_row, body.track_id, "remaster")
    tid, rep = await asyncio.to_thread(_remaster_run, body, row)
    store.append_audit("ui", "remaster.created", f"track:{tid}", {"source": body.track_id, "preset": body.preset,
                                                                  "delta_lufs": rep["delta_lufs"]})
    shown = {k: v for k, v in rep.items() if k != "ab_original_file"}
    return {"id": tid, "audio_url": f"/api/tracks/{tid}/audio", "ab_original_url": f"/api/remix/remaster/{tid}/ab_original",
            "report": shown}


@router.get("/remaster/{track_id}/ab_original")
async def remaster_ab_original(track_id: int):
    """The source, gain-matched to the remaster's integrated loudness, for a level-fair A/B."""
    row, _ = await asyncio.to_thread(_audio_row, track_id, "remaster")
    import json as _json

    params = _json.loads(row["params_json"]) if row["params_json"] else {}
    f = (params.get("l23_remaster") or {}).get("ab_original_file")
    if not f or not Path(f).is_file():
        raise L23Error(ErrorCode.INVALID_INPUT, "this track has no level-matched original", status=404)
    return FileResponse(f, media_type="audio/wav")


class LoopIn(BaseModel):
    track_id: int = Field(ge=1)
    start_s: float = Field(0.0, ge=0.0, le=36000.0)
    end_s: Optional[float] = Field(None, gt=0.0, le=36000.0)
    crossfade_ms: float = Field(40.0, ge=5.0, le=2000.0)
    title: Optional[str] = Field(None, max_length=200)


def _loop_run(body: LoopIn, row) -> tuple[int, dict[str, Any]]:
    y, sr = rm.load_audio(row["audio_path"])
    a = int(body.start_s * sr)
    b = int((body.end_s if body.end_s else y.shape[1] / sr) * sr)
    if b - a < sr // 4:
        raise L23Error(ErrorCode.INVALID_INPUT, "a loop needs at least 0.25 s of audio")
    loop, rep = rm.make_seamless_loop(y[:, a:b], sr, body.crossfade_ms)
    rep["wrap_ratio"] = rm.loop_wrap_ratio(loop)
    rep["wrap_ratio_before"] = rm.loop_wrap_ratio(rm.to_stereo(y[:, a:b]))
    # REM-016: the join measured the way a looping player plays it (the loop twice, seam at the wrap) with the same click / spectral-jump metric as a repaint seam; the extrapolation-based wrap error above is very strict on percussive material
    rep["tiled_seam"] = rm.seam_metric(np.concatenate([loop, loop], axis=1), sr, loop.shape[1] / sr)
    p, h = _save_wav("loop", loop, sr)
    rep.update({"source_track_id": int(row["id"]), "start_s": body.start_s, "end_s": b / sr, "sample_rate": sr, "sha256_float32": h,
                "criterion": "wrap_error_dbfs <= -60 is inaudible; wrap_ratio <= 1 means the join is no larger than any "
                             "ordinary sample-to-sample step"})
    title = (body.title or "").strip() or f"{row['title'] or 'Track ' + str(row['id'])} (loop)"
    tid = db.insert_track(model="editor", title=title, lyrics="", seed=None, duration_ms=loop.shape[1] * 1000.0 / sr,
                          wall_ms=None, params=_derived_params(row, {"l23_loop": rep}), audio_path=p, abc_path=None)
    return tid, rep


@router.post("/loop")
async def create_loop(body: LoopIn) -> dict[str, Any]:
    row, _ = await asyncio.to_thread(_audio_row, body.track_id, "loop")
    tid, rep = await asyncio.to_thread(_loop_run, body, row)
    store.append_audit("ui", "loop.created", f"track:{tid}", {"source": body.track_id})
    return {"id": tid, "audio_url": f"/api/tracks/{tid}/audio", "report": rep}


class PreservationIn(BaseModel):
    source_track_id: int = Field(ge=1)
    output_track_id: int = Field(ge=1)
    start_s: Optional[float] = Field(None, ge=0.0)  # the replaced / repainted interval, when there is one
    end_s: Optional[float] = Field(None, gt=0.0)
    tolerance_s: float = Field(2.0, gt=0.0, le=10.0)


def _preservation_run(body: PreservationIn, a, b) -> dict[str, Any]:
    sa, sr = rm.load_audio(a["audio_path"])
    sb, _ = rm.load_audio(b["audio_path"], sr=sr)
    res: dict[str, Any] = rm.preservation(sa, sb, sr, body.tolerance_s)
    if body.start_s is not None and body.end_s is not None:
        res["interval"] = rm.outside_difference(sa, sb, sr, body.start_s, body.end_s)
        res["seam_at_start"] = rm.seam_metric(sb, sr, body.start_s)
        res["seam_at_end"] = rm.seam_metric(sb, sr, body.end_s)
    res["onset_alignment"] = rm.onset_alignment(sa, sb, sr)
    res["note"] = "Objective measurements of the two files; whether it SOUNDS like the same song is for listening."
    return res


@router.post("/preservation")
async def preservation(body: PreservationIn) -> dict[str, Any]:
    """Source vs output: tempo / structure / harmony preservation, and for a repaint the difference outside the interval."""
    (a, _), (b, _) = await asyncio.to_thread(_audio_row, body.source_track_id, "analysis"), \
        await asyncio.to_thread(_audio_row, body.output_track_id, "analysis")
    return await asyncio.to_thread(_preservation_run, body, a, b)


class SeamIn(BaseModel):
    track_id: int = Field(ge=1)
    boundary_s: float = Field(ge=0.0)


@router.post("/seam")
async def seam(body: SeamIn) -> dict[str, Any]:
    """Objective seam metric at a join (extend / repaint boundary): click ratio and spectral jump ratio."""
    row, _ = await asyncio.to_thread(_audio_row, body.track_id, "analysis")

    def run() -> dict[str, Any]:
        y, sr = rm.load_audio(row["audio_path"])
        return rm.seam_metric(y, sr, body.boundary_s)

    return await asyncio.to_thread(run)
