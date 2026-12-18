"""Audio -> MIDI transcription endpoints (MuScriptor) for a saved track.

Same shape as routes_stems.py (start/cancel/status/download per track), but
addressed per *source*: the full mix and each separated stem are transcribed
independently, so "drums only" doesn't mean re-running the whole mix.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .. import db, features, midi
from ..l23 import source_rights
from ..config import ALLOW_CONCURRENT_MODELS
from ..gen_queue import queue as gen_queue
from ..orchestrator.manager import manager
from ..orchestrator.process import StartCancelled
from ..orchestrator.state import ModelStatus

router = APIRouter(prefix="/api/tracks", tags=["midi"])


def _midi_urls(track_id: int) -> dict[str, str]:
    return {source: f"/api/tracks/{track_id}/midi/{source}" for source in db.get_track_midi(track_id)}


def _payload(track_id: int) -> dict:
    # `available` is what the track actually has audio for right now (the mix
    # always, each stem only once Demucs has run), so the UI can list sources
    # without separately querying the stems endpoint.
    available = [s for s in midi.SOURCES if (p := midi.source_audio_path(track_id, s)) and p.exists()]
    # `local`: the quick local transcriptions (engine local_dsp) with their quality note, read from the sidecar next to the file
    local: dict = {}
    for source, path in db.get_track_midi(track_id).items():
        side = Path(str(path) + ".json")
        if side.is_file():
            try:
                local[source] = json.loads(side.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    return {"sources": midi.status_all(track_id), "urls": _midi_urls(track_id), "available": available, "local": local}


@router.get("/{track_id}/midi/status")
async def midi_status(track_id: int):
    if not db.get_track(track_id):
        raise HTTPException(status_code=404, detail="track not found")
    return _payload(track_id)


@router.post("/{track_id}/midi/{source}/cancel")
async def cancel_midi(track_id: int, source: str):
    if source not in midi.SOURCES:
        raise HTTPException(status_code=404, detail="unknown source")
    await midi.cancel(track_id, source)
    return _payload(track_id)


@router.post("/{track_id}/midi/{source}")
async def start_midi(track_id: int, source: str, force: bool = False):
    if source not in midi.SOURCES:
        raise HTTPException(status_code=404, detail="unknown source")
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    source_rights.gate_track(row, "midi")  # WP-03: notes/MIDI of an uploaded track need a valid attestation
    # SheetSage2 has the GPU (gen_queue.gpu_borrow): when it is done, the engine that had the GPU before is started
    # again, which would stop YuE2 under this transcription.
    if gen_queue.gpu_borrowed():
        raise HTTPException(status_code=409, detail="notes are being written from a song: notes to MIDI can start when that is done")
    # MuScriptor is loaded into YuE2's server: start YuE2 first when it is not running, the way a generation starts
    # its engine (stopping whatever else is on the card). Not while a queue take runs on another engine: that would
    # stop its engine.
    if manager.state.models["yue2"].status != ModelStatus.RUNNING:
        if not features.has_yue2():
            raise HTTPException(status_code=409, detail="YuE2 is not installed")
        busy = gen_queue.running_engine()
        if busy is not None and busy != "yue2" and not ALLOW_CONCURRENT_MODELS:
            raise HTTPException(status_code=409, detail="a take is being generated: notes to MIDI can start when it is done")
        try:
            await manager.switch_to("yue2")
        except StartCancelled as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - a failed start: a message, not a bare 500
            raise HTTPException(status_code=502, detail=f"YuE2 did not start: {exc}") from exc
    path = midi.source_audio_path(track_id, source)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail=f"audio for source '{source}' not found")
    await midi.start(track_id, source, force=force)
    return _payload(track_id)


@router.post("/{track_id}/midi/{source}/local")
async def start_midi_local(track_id: int, source: str):
    """STEM-008: quick local transcription (DSP, no model, no YuE2 needed). Quality is limited and labelled as such."""
    import asyncio
    import json as _json
    from .. import midi_local
    if source not in midi.SOURCES:
        raise HTTPException(status_code=404, detail="unknown source")
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    source_rights.gate_track(row, "midi")
    path = midi.source_audio_path(track_id, source)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail=f"audio for source '{source}' not found")
    if source == "drums":
        raise HTTPException(status_code=409, detail="the local transcriber does not transcribe drums")
    data, info = await asyncio.to_thread(midi_local.transcribe_file, path, None, 1 if source in ("bass", "vocals") else 0)
    out_dir = db.midi_dir(row["model"], track_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{source}.mid"
    out.write_bytes(data)
    (out_dir / f"{source}.mid.json").write_text(_json.dumps(info), encoding="utf-8")
    db.set_track_midi_entry(track_id, source, out)
    return {**_payload(track_id), "local": info}


@router.delete("/{track_id}/midi")
async def delete_midi(track_id: int):
    if not db.get_track(track_id):
        raise HTTPException(status_code=404, detail="track not found")
    if midi.any_active(track_id):
        raise HTTPException(status_code=409, detail="transcription is in progress")
    if not db.delete_track_midi(track_id):
        raise HTTPException(status_code=404, detail="no MIDI to delete")
    midi.forget(track_id)
    return {"deleted": True}


@router.get("/{track_id}/midi/{source}")
async def midi_file(track_id: int, source: str):
    if source not in midi.SOURCES:
        raise HTTPException(status_code=404, detail="unknown source")
    row = db.get_track(track_id)
    if row is not None:
        source_rights.gate_track(row, "midi_export")  # an export of a revoked / expired attestation is refused
    path = db.get_track_midi(track_id).get(source)
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="MIDI file not found")
    return FileResponse(path, media_type="audio/midi", filename=f"{source}_{track_id}.mid")
