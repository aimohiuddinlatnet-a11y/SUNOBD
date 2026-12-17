"""Read-only library routes for search, tempo/key estimates and MIDI summaries (app/music_tools.py).

Under /api/library, so it does not touch /api/tracks (the track routes have their own owners). Nothing here writes to
the library, starts a job or returns a file path; the audio and MIDI files stay where they are.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from .. import db, midi, music_tools
from .routes_tracks import _row_to_dict

router = APIRouter(prefix="/api/library", tags=["library"])

# (track id, audio mtime ns, audio size) -> analysis; an edited or replaced file is analysed again.
_analysis_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
_CACHE_MAX = 256


def _library_rows() -> list[dict[str, Any]]:
    marks = db.collection_ids_by_track()
    tags = db.tags_by_track()
    return [_row_to_dict(r, marks, tags) for r in db.list_tracks()]


@router.get("/search")
async def search(q: str = Query("", max_length=music_tools.MAX_QUERY),
                 limit: int = Query(40, ge=1, le=200), offset: int = Query(0, ge=0, le=10_000_000)) -> dict[str, Any]:
    """Tracks whose title, model, tags or lyrics match every word of `q` (case-insensitive), newest first.
    Paged with offset/limit; `next_offset` is null on the last page."""
    rows = await asyncio.to_thread(_library_rows)
    matches = music_tools.search_tracks(rows, q)
    items, nxt = music_tools.page(matches, offset, limit)
    return {"data": items, "total": len(matches), "offset": offset, "limit": limit, "next_offset": nxt}


def _track_or_404(track_id: int):
    row = db.get_track(track_id)
    if row is None:
        raise HTTPException(status_code=404, detail="track not found")
    return row


@router.get("/tracks/{track_id}/analysis")
async def track_analysis(track_id: int) -> dict[str, Any]:
    """Tempo (BPM) and key estimated from the track's audio on the CPU (no model, no GPU). Cached per file."""
    row = _track_or_404(track_id)
    path = Path(row["audio_path"])
    try:
        st = path.stat()
    except OSError:
        raise HTTPException(status_code=404, detail="audio file not found") from None
    key = (track_id, st.st_mtime_ns, st.st_size)
    if key in _analysis_cache:
        return {"track_id": track_id, **_analysis_cache[key], "cached": True}
    try:
        result = await asyncio.to_thread(music_tools.estimate_tempo_key, path)
    except music_tools.MusicToolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if len(_analysis_cache) >= _CACHE_MAX:
        _analysis_cache.pop(next(iter(_analysis_cache)))
    _analysis_cache[key] = result
    return {"track_id": track_id, **result, "cached": False}


@router.get("/tracks/{track_id}/midi/{source}/summary")
async def midi_summary(track_id: int, source: str) -> dict[str, Any]:
    """Counts, pitch range, duration and tempo of a track's MIDI file (no notes, no path)."""
    _track_or_404(track_id)
    if source not in midi.SOURCES:
        raise HTTPException(status_code=404, detail="unknown source")
    path = db.get_track_midi(track_id).get(source)
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="MIDI file not found")
    if Path(path).stat().st_size > music_tools.MAX_MIDI_BYTES:
        raise HTTPException(status_code=422, detail="the MIDI file is too large to summarise")
    try:
        data = await asyncio.to_thread(Path(path).read_bytes)
        summary = music_tools.midi_summary(data)
    except music_tools.MusicToolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"track_id": track_id, "source": source, **summary}
