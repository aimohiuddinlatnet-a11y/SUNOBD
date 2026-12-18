"""Stem separation endpoints (Demucs) for a saved track.

Separate from routes_tracks.py so the one-off-job semantics (start/cancel/
status/download-per-stem) stay in their own place, but reuses the same
tracks table (stems_json column) and file-layout conventions.
"""
from __future__ import annotations

import asyncio
import io
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from .. import db
from .. import features, stems
from ..l23 import source_rights, voice

router = APIRouter(prefix="/api/tracks", tags=["stems"])


def _stem_urls(track_id: int, row) -> dict[str, str] | None:
    if not row["stems_json"]:
        return None
    names = json.loads(row["stems_json"]).keys()
    return {n: f"/api/tracks/{track_id}/stems/{n}" for n in names}


@router.post("/{track_id}/stems")
async def start_stems(track_id: int, force: bool = False, quality: str = Query("quick", max_length=16)):
    row = db.get_track(track_id)
    if not row or not Path(row["audio_path"]).exists():
        raise HTTPException(status_code=404, detail="track or audio not found")
    source_rights.gate_track(row, "stems")  # E-06: stems of an uploaded track need a source-rights attestation
    # Stems already on disk are served without Demucs; a new separation needs it installed.
    if not features.has_demucs() and (force or not _stem_urls(track_id, row)):
        raise HTTPException(status_code=409, detail="Demucs (stem separation) is not installed")
    try:
        job = await stems.start(track_id, force=force, **({} if quality == "quick" else {"quality": quality}))
    except stems.StemError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": job.status, "error": job.error, "quality": getattr(job, "quality", "quick"), "model": getattr(job, "model", None)}


@router.post("/{track_id}/stems/cancel")
async def cancel_stems(track_id: int):
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    return await stems.cancel(track_id)


@router.get("/{track_id}/stems/status")
async def stems_status(track_id: int):
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    result = stems.status(track_id)
    # Re-fetch: stems.status() may have just observed a job finish, and the
    # row read above could predate that job's DB write.
    result["stems"] = _stem_urls(track_id, db.get_track(track_id)) if result["status"] == "done" else None
    # QC + taxonomy come from the files, so they survive a restart; no 12-stem claim anywhere (STU-030)
    qc = stems.read_qc(track_id) if result["status"] == "done" else None
    result["qc"] = qc
    result["taxonomy"] = qc.get("stems") if qc else (sorted(result["stems"]) if result["stems"] else None)
    result["model"] = qc.get("model") if qc else None
    result["leakage_note"] = stems.LEAKAGE_NOTE if result["stems"] else None
    result["qualities"] = {q: {"model": m, "available": q == "quick" or features.demucs_weights_installed(m)}
                           for q, m in stems.QUALITY_MODELS.items()}
    return result


@router.post("/{track_id}/stems/remainder")
async def stems_remainder(track_id: int, target: str = Query(..., max_length=24)):
    """STU-029: remainder = mix - the chosen stem, aligned, with leakage QC (a new file next to the stems)."""
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    source_rights.gate_track(row, "stems")
    try:
        qc = await asyncio.to_thread(stems.make_remainder, track_id, target)
    except stems.StemError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"qc": qc, "url": f"/api/tracks/{track_id}/stems/remainder_{target}"}


@router.delete("/{track_id}/stems")
async def delete_stems(track_id: int):
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    if stems.is_active(track_id):
        raise HTTPException(status_code=409, detail="separation is in progress")
    if not db.delete_track_stems(track_id):
        raise HTTPException(status_code=404, detail="no stems to delete")
    stems.forget(track_id)
    return {"deleted": True}


@router.get("/{track_id}/stems/{stem_name}")
async def stem_file(track_id: int, stem_name: str, download: bool = False):
    if not _known_stem(stem_name):
        raise HTTPException(status_code=404, detail="unknown stem")
    row = db.get_track(track_id)
    if not row or not row["stems_json"]:
        raise HTTPException(status_code=404, detail="stems not found")
    voice.track_gate(row, "playback")  # stems of a deleted/revoked voice are not served (VOX-011)
    source_rights.gate_track(row, "stems_export")  # WP-03: a revoked / expired attestation stops serving the stems
    path = json.loads(row["stems_json"]).get(stem_name)
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="stem file not found")
    if download:
        return _tagged_download(row, track_id, stem_name, Path(path))
    return FileResponse(path)


def _known_stem(name: str) -> bool:
    if name in stems.SEPARATED_NAMES or name in stems.DERIVED_NAMES:
        return True
    return name.startswith("remainder_") and name[len("remainder_"):] in stems.SEPARATED_NAMES


def _safe_name(text: str) -> str:
    from ..track_store import keep_word_char  # keeps combining marks (Bangla, Hindi, Thai, Arabic)
    kept = "".join(ch for ch in text if keep_word_char(ch) or ch in "- ")
    return kept.strip().replace(" ", "_")[:60] or "track"


def _tagged_download(row, track_id: int, stem_name: str, path: Path) -> Response:
    """STEM-006: a WAV with INFO tags (title, artist-less comment naming the source track, stem, model, sample rate)
    and a descriptive filename; the 44.1 kHz rate Demucs writes is stated in the tag and in X-Sample-Rate."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    qc = stems.read_qc(track_id) or {}
    title = (row["title"] or f"track {track_id}").strip()
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=data.shape[1], format="WAV", subtype="PCM_24") as f:
        f.title = f"{title} - {stem_name}"
        f.comment = (f"Stem '{stem_name}' of '{title}' (track #{track_id}); separated with {qc.get('model', 'demucs')}; "
                     f"{sr} Hz; AI estimate, may contain leakage")
        f.software = "L23 Music Studio (Demucs)"
        f.album = title
        f.write(data)
    fname = f"{_safe_name(title)}_{stem_name}_{sr // 1000}k{(sr % 1000) // 100}.wav"
    return Response(buf.getvalue(), media_type="audio/wav", headers={
        "Content-Disposition": f'attachment; filename="{fname}"', "X-Sample-Rate": str(sr), "X-Stem": stem_name})
