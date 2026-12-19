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

from .. import db, lyric_timing, remaster, remix_metrics as rm, remix_ops as ro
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
    search_s: float = Field(0.0, ge=0.0, le=4.0)  # >0: look for the most continuous loop end within +-search_s of end_s
    search_start_s: float = Field(0.0, ge=0.0, le=4.0)  # >0 (with search_s): the start may also move later by up to this much
    title: Optional[str] = Field(None, max_length=200)


def _loop_run(body: LoopIn, row) -> tuple[int, dict[str, Any]]:
    y, sr = rm.load_audio(row["audio_path"])
    a = int(body.start_s * sr)
    b = int((body.end_s if body.end_s else y.shape[1] / sr) * sr)
    if b - a < sr // 4:
        raise L23Error(ErrorCode.INVALID_INPUT, "a loop needs at least 0.25 s of audio")
    search = None
    if body.search_s > 0:  # REM-016: the end is chosen by the loop-continuity metric (spectrum + phase), never by the wrap error
        if body.search_start_s > 0:  # joint start/end search by the same continuity score
            search = ro.find_loop_window(y, sr, a / sr, b / sr, body.search_start_s, body.search_s, body.crossfade_ms)
            a = max(0, min(int(round(search["best_start_s"] * sr)), b - sr // 4))
        else:
            search = ro.find_loop_end(y, sr, a / sr, b / sr, body.search_s, body.crossfade_ms)
        b = max(a + sr // 4, min(y.shape[1], int(round(search["best_end_s"] * sr))))
    loop, rep = rm.make_seamless_loop(y[:, a:b], sr, body.crossfade_ms)
    rep["continuity"] = ro.loop_continuity(loop, sr)
    rep["continuity_before"] = ro.loop_continuity(rm.to_stereo(y[:, a:b]), sr)
    if search is not None:
        rep["loop_search"] = {"requested_end_s": body.end_s, "chosen_end_s": round(b / sr, 4),
                              "chosen_start_s": round(a / sr, 4), "n_tried": len(search["tried"]),
                              "n_continuous": sum(1 for r in search["tried"] if r.get("score", 9) <= 1.0), "tried": search["tried"]}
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


# ------------------------------------------------------------------ REM-008: change the lyrics of one section
class LyricRepaintIn(BaseModel):
    track_id: int = Field(ge=1)
    section: int = Field(ge=0, le=199)  # index of the section in the take's lyrics
    new_lyrics: str = Field(min_length=1, max_length=4000)
    start_s: Optional[float] = Field(None, ge=0.0)  # the interval to regenerate; found from the section when left out
    end_s: Optional[float] = Field(None, gt=0.0)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    model: Optional[str] = Field(None, max_length=80)


def _track_params(row) -> dict[str, Any]:
    import json as _json
    try:
        p = _json.loads(row["params_json"]) if row["params_json"] else {}
    except ValueError:
        p = {}
    return p if isinstance(p, dict) else {}


def _lyric_plan_run(body: LyricRepaintIn, row) -> dict[str, Any]:
    lyrics = row["lyrics"] or ""
    secs = ro.parse_lyric_sections(lyrics)
    if not secs:
        raise L23Error(ErrorCode.INVALID_INPUT, "this track has no stored lyrics to change a section of")
    y, sr = rm.load_audio(row["audio_path"])
    dur = y.shape[1] / sr
    try:
        merged, change = ro.replace_section_lyrics(lyrics, body.section, body.new_lyrics)
        if body.start_s is not None and body.end_s is not None:
            iv = {"start_s": body.start_s, "end_s": body.end_s, "source": "given"}
        else:
            t = lyric_timing.get(int(row["id"]))
            iv = ro.section_interval(lyrics, body.section, dur, (t or {}).get("lines"))
        req = ro.lyric_repaint_request(_track_params(row), merged, iv["start_s"], iv["end_s"], dur, body.seed, body.model)
    except ValueError as exc:
        raise L23Error(ErrorCode.INVALID_INPUT, str(exc)) from exc
    return {"track_id": int(row["id"]), "sections": [{"index": s["index"], "tag": s["tag"], "lines": s["lines"]} for s in secs],
            "section": body.section, "interval": iv, "change": change, "merged_lyrics": merged, "request": req,
            "duration_s": round(dur, 3),
            "note": "Submit `request` as an ACE-Step job with this track's audio as the source (source rights apply to that job). "
                    "An 'estimated_from_line_share' interval is a guess from the share of lines: adjust it before regenerating."}


@router.post("/lyric-repaint/plan")
async def lyric_repaint_plan(body: LyricRepaintIn) -> dict[str, Any]:
    """The repaint job that changes the lyrics of ONE section: the merged lyrics, the interval (from the lyric timing, or
    estimated and flagged as such) and the ACE-Step request. Nothing is generated here."""
    row, _ = await asyncio.to_thread(_audio_row, body.track_id, "lyric_repaint")
    return await asyncio.to_thread(_lyric_plan_run, body, row)


class LyricCompareIn(BaseModel):
    source_track_id: int = Field(ge=1)
    output_track_id: int = Field(ge=1)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)


@router.post("/lyric-repaint/compare")
async def lyric_repaint_compare(body: LyricCompareIn) -> dict[str, Any]:
    """Before / after of a lyric-interval regeneration: outside the interval unchanged, inside really different, edges
    without a click, and which lyric lines changed. Measurements only."""
    if body.end_s <= body.start_s:
        raise L23Error(ErrorCode.INVALID_INPUT, "end_s must be after start_s")
    (a, _), (b, _) = await asyncio.to_thread(_audio_row, body.source_track_id, "analysis"), \
        await asyncio.to_thread(_audio_row, body.output_track_id, "analysis")

    def run() -> dict[str, Any]:
        sa, sr = rm.load_audio(a["audio_path"])
        sb, _ = rm.load_audio(b["audio_path"], sr=sr)
        res = ro.lyric_interval_comparison(sa, sb, sr, body.start_s, body.end_s, a["lyrics"] or "", b["lyrics"] or "")
        res["note"] = "Objective measurements; whether the new words are sung clearly and sound right is for listening."
        return res

    return await asyncio.to_thread(run)


# ------------------------------------------------------------------ REM-006: whole-song assembly with fades
class AssemblySection(BaseModel):
    track_id: int = Field(ge=1)
    start_s: float = Field(0.0, ge=0.0)
    end_s: Optional[float] = Field(None, gt=0.0)
    fade_in_ms: float = Field(0.0, ge=0.0, le=30000.0)
    fade_out_ms: float = Field(0.0, ge=0.0, le=30000.0)


class AssembleIn(BaseModel):
    sections: list[AssemblySection] = Field(min_length=1, max_length=64)
    crossfade_ms: float = Field(0.0, ge=0.0, le=10000.0)
    title: Optional[str] = Field(None, max_length=200)


def _assemble_run(body: AssembleIn, rows) -> tuple[int, dict[str, Any]]:
    parts, sr0, warn = [], None, []
    for sec, row in zip(body.sections, rows):
        y, sr = rm.load_audio(row["audio_path"])
        sr0 = sr0 or sr
        if sr != sr0:
            y, sr = rm.load_audio(row["audio_path"], sr=sr0)
            warn.append(f"track {row['id']} was resampled to {sr0} Hz, so its section is not sample-identical to the source file")
        a = int(round(sec.start_s * sr))
        b = int(round((sec.end_s if sec.end_s else y.shape[1] / sr) * sr))
        b = min(b, y.shape[1])
        if b - a < 64:
            raise L23Error(ErrorCode.INVALID_INPUT, f"section of track {row['id']} is empty")
        parts.append(rm.to_stereo(y[:, a:b]))
    out, rep = ro.assemble_sections(parts, sr0, [s.fade_in_ms for s in body.sections], [s.fade_out_ms for s in body.sections], body.crossfade_ms)
    rep["verification"] = ro.verify_assembly(out, parts, rep)
    rep["warnings"] = warn
    rep["sources"] = [{"track_id": int(r["id"]), "start_s": s.start_s, "end_s": s.end_s, "fade_in_ms": s.fade_in_ms,
                       "fade_out_ms": s.fade_out_ms} for s, r in zip(body.sections, rows)]
    # a float / 32-bit source cannot be written in 24 bits without rounding its samples: keep them exact in a float WAV
    import soundfile as _sf
    exact_needs_float = any(_sf.info(str(r["audio_path"])).subtype in ("FLOAT", "DOUBLE", "PCM_32") for r in rows)
    rep["written_subtype"] = "FLOAT" if exact_needs_float else "PCM_24"
    p, h = _save_wav("assembly", out, sr0, subtype=rep["written_subtype"])
    rep["sha256_float32"] = h
    first = rows[0]
    title = (body.title or "").strip() or f"{first['title'] or 'Track ' + str(first['id'])} (assembled, {len(parts)} sections)"
    vm = voice.track_voice_meta(first)
    params: dict[str, Any] = {"l23_assembly": rep}
    if vm:
        params["l23_voice"] = vm
    tid = db.insert_track(model="editor", title=title, lyrics="", seed=None, duration_ms=out.shape[1] * 1000.0 / sr0, wall_ms=None,
                          params=params, audio_path=p, abc_path=None)
    return tid, rep


@router.post("/assemble")
async def assemble(body: AssembleIn) -> dict[str, Any]:
    """A new full version made of chosen sections of library tracks (each cut at sample-exact positions), with
    per-section fades and an optional cross-fade between sections. Every source track passes the rights gate."""
    rows = []
    for sec in body.sections:
        row, _ = await asyncio.to_thread(_audio_row, sec.track_id, "assemble")
        rows.append(row)
    tid, rep = await asyncio.to_thread(_assemble_run, body, rows)
    store.append_audit("ui", "assembly.created", f"track:{tid}", {"sources": [r["id"] for r in rows], "sections": len(rows)})
    return {"id": tid, "audio_url": f"/api/tracks/{tid}/audio", "report": rep}


# ------------------------------------------------------------------ REM-005: continuation preview + adjustable boundary
class ContinueIn(BaseModel):
    track_id: int = Field(ge=1)
    boundary_s: Optional[float] = Field(None, gt=0.0)  # where the continuation starts; the end of the take when left out
    extra_s: float = Field(10.0, ge=1.0, le=120.0)
    snap: bool = False  # True: use the least risky candidate near boundary_s instead of boundary_s itself
    search_s: float = Field(1.0, ge=0.1, le=4.0)
    preview_s: float = Field(8.0, ge=1.0, le=30.0)


def _continue_run(body: ContinueIn, row) -> dict[str, Any]:
    y, sr = rm.load_audio(row["audio_path"])
    dur = y.shape[1] / sr
    req_b = min(body.boundary_s if body.boundary_s else dur, dur)
    cands = ro.boundary_candidates(y, sr, req_b, body.search_s)
    b = req_b
    if body.snap and cands:
        b = min(cands[0]["time_s"], dur)
    ctx = ro.continuation_context(y, sr, b, body.extra_s)
    prev = ro.continuation_preview(y, sr, b, body.preview_s)
    cp, ch = _save_wav("continue", ctx, sr, subtype="PCM_16")
    pp, _ = _save_wav("continue_preview", prev, sr, subtype="PCM_16")
    params = _track_params(row)
    total = b + body.extra_s
    request = {"prompt": params.get("prompt") or params.get("caption") or "", "lyrics": row["lyrics"] or "[Instrumental]",
               "task_type": "repaint", "repainting_start": round(b, 4), "repainting_end": round(total, 4),
               "chunk_mask_mode": "explicit", "audio_duration": round(total, 3), "model": params.get("model") or "acestep-v15-turbo",
               "audio_format": "wav", "batch_size": 1, "use_random_seed": True}
    for k in ("bpm", "keyscale", "vocal_language", "time_signature"):
        if params.get(k) not in (None, "", "N/A"):
            request[k] = params[k]
    return {"track_id": int(row["id"]), "duration_s": round(dur, 3), "requested_boundary_s": round(req_b, 4), "boundary_s": round(b, 4),
            "snapped": bool(body.snap and cands), "candidates": cands, "request": request,
            "original_exact_until_s": round(max(0.0, b - rm.CONTINUE_PRE_FADE_MS / 1000.0), 4),
            "context_url": f"/api/remix/continue/file/{cp.name}", "preview_url": f"/api/remix/continue/file/{pp.name}",
            "context_sha256": ch,
            "note": "Upload context_url's audio as the source of a job with `request`. The original is kept sample for sample up to "
                    "original_exact_until_s; the last 150 ms blend into the engine's take. Measure the result with /api/remix/seam at "
                    "boundary_s; whether the join is audible is for listening."}


@router.post("/continue/plan")
async def continue_plan(body: ContinueIn) -> dict[str, Any]:
    """Preview and adjustable boundary of a continuation: the least risky cut points near the chosen boundary, the audio
    that will be kept (preview) and the context + request the engine job uses. Nothing is generated here."""
    row, _ = await asyncio.to_thread(_audio_row, body.track_id, "continue")
    return await asyncio.to_thread(_continue_run, body, row)


@router.get("/continue/file/{name}")
async def continue_file(name: str):
    import re as _re

    if not _re.fullmatch(r"(continue|continue_preview)_[0-9a-f]{16}\.wav", name):
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown continuation file", status=404)
    for kind in ("continue", "continue_preview"):
        f = db.model_dir("editor") / kind / name
        if f.is_file():
            return FileResponse(str(f), media_type="audio/wav")
    raise L23Error(ErrorCode.INVALID_INPUT, "unknown continuation file", status=404)
