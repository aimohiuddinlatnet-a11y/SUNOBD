"""Library & project management additions: project revisions / autosave / folders, playlist ordering and albums, track
revisions and lineage, portable archives, local backups, diagnostics, resource preflight.

DAW-012, STU-036, LIB-002..006, LIB-014, SYS-008, SYS-011 (see docs and qa/audit/H_lib.csv).
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from .. import archive, backup, db, diagnostics, lineage, local_perms as perms
from ..l23 import wiring as l23_wiring
from ..project_checks import ProjectInvalid, validate_project
from .routes_tracks import MAX_UPLOAD_BYTES, _TempFileResponse, _row_to_dict as _track_dict

router = APIRouter(tags=["library-ext"])


def _rev_dict(r, with_data: bool = False) -> dict:
    d = {"id": r["id"], "project_id": r["project_id"], "created_at": r["created_at"], "source": r["source"], "name": r["name"],
         "sha256": r["sha256"]}
    if "size" in r.keys():
        d["size"] = r["size"]
    if with_data:
        d["data"] = json.loads(r["data_json"])
    return d


def _project_or_404(project_id: int):
    row = db.get_project(project_id)
    if not row:
        raise HTTPException(status_code=404, detail="project not found")
    return row


# ---------------------------------------------------------------- project revisions / autosave / folders
@router.get("/api/projects/{project_id}/revisions")
async def project_revisions(project_id: int, autosave: bool = Query(True)):
    _project_or_404(project_id)
    return {"data": [_rev_dict(r) for r in db.list_project_revisions(project_id, include_autosave=autosave)]}


@router.get("/api/projects/{project_id}/revisions/{revision_id}")
async def project_revision(project_id: int, revision_id: int):
    r = db.get_project_revision(project_id, revision_id)
    if r is None:
        raise HTTPException(status_code=404, detail="revision not found")
    return _rev_dict(r, with_data=True)


@router.post("/api/projects/{project_id}/revisions/{revision_id}/restore")
async def restore_project_revision(project_id: int, revision_id: int, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """Makes an earlier state current again; the state it replaces stays in the history, so a restore can be undone."""
    if not db.restore_project_revision(project_id, revision_id):
        raise HTTPException(status_code=404, detail="revision not found")
    l23_wiring.library_audit(x_l23_actor, "library.project_revision_restore", f"project:{project_id}",
                             {"project_id": project_id, "revision_id": revision_id})
    row = db.get_project(project_id)
    return {"id": row["id"], "name": row["name"], "updated_at": row["updated_at"], "data": json.loads(row["data_json"])}


@router.post("/api/projects/{project_id}/autosave")
async def autosave_project(project_id: int, name: Optional[str] = Body(None, embed=True), data: dict = Body(..., embed=True)):
    """Server-side autosave: kept as an 'autosave' revision, the saved project is not changed."""
    row = _project_or_404(project_id)
    try:
        nm, dt = validate_project(name if name is not None else row["name"], data)
    except ProjectInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rid = await asyncio.to_thread(db.autosave_project, project_id, nm, dt)
    return {"saved": rid is not None, "revision_id": rid}


@router.get("/api/projects/{project_id}/autosave")
async def latest_autosave(project_id: int):
    """The newest autosave that is newer than the saved project and differs from it (crash recovery), or null."""
    _project_or_404(project_id)
    r = db.latest_autosave(project_id)
    return {"autosave": _rev_dict(r, with_data=True) if r is not None else None}


def _folder_name(name: str) -> str:
    name = " ".join((name or "").split())[:80]
    if not name:
        raise HTTPException(status_code=422, detail="a folder needs a name")
    return name


@router.get("/api/folders")
async def list_folders():
    return {"data": db.list_folders()}


@router.post("/api/folders")
async def create_folder(name: str = Body(..., embed=True), parent_id: Optional[int] = Body(None, embed=True)):
    if parent_id is not None and not any(f["id"] == parent_id for f in db.list_folders()):
        raise HTTPException(status_code=404, detail="parent folder not found")
    fid = db.insert_folder(_folder_name(name), parent_id)
    return next(f for f in db.list_folders() if f["id"] == fid)


@router.put("/api/folders/{folder_id}")
async def rename_folder(folder_id: int, name: str = Body(..., embed=True)):
    if not db.rename_folder(folder_id, _folder_name(name)):
        raise HTTPException(status_code=404, detail="folder not found")
    return next(f for f in db.list_folders() if f["id"] == folder_id)


@router.delete("/api/folders/{folder_id}", dependencies=[Depends(perms.guard("library.folder_delete"))])
async def delete_folder(folder_id: int, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """Projects inside go back to the top level; nothing but the folder is deleted."""
    if not db.delete_folder(folder_id):
        raise HTTPException(status_code=404, detail="folder not found")
    l23_wiring.library_audit(x_l23_actor, "library.folder_delete", f"folder:{folder_id}", {"folder_id": folder_id})
    return {"deleted": True}


@router.put("/api/projects/{project_id}/folder")
async def move_project(project_id: int, folder_id: Optional[int] = Body(None, embed=True)):
    _project_or_404(project_id)
    if not db.set_project_folder(project_id, folder_id):
        raise HTTPException(status_code=404, detail="folder not found")
    return {"project_id": project_id, "folder_id": folder_id}


# ---------------------------------------------------------------- playlists / albums
@router.put("/api/collections/{collection_id}/order")
async def reorder_collection(collection_id: int, track_ids: list[int] = Body(..., embed=True)):
    """The new order of a collection's tracks; must list exactly the tracks it holds."""
    if db.get_db().execute("SELECT 1 FROM collections WHERE id = ?", (collection_id,)).fetchone() is None:
        raise HTTPException(status_code=404, detail="collection not found")
    # tracks in the trash keep their slot (they are hidden from the listing): ordering applies to the visible ones
    col = db.get_collection(collection_id)
    hidden = [r["track_id"] for r in db.get_db().execute(
        "SELECT ct.track_id FROM collection_tracks ct JOIN tracks t ON t.id = ct.track_id WHERE ct.collection_id = ? AND t.deleted_at IS NOT NULL ORDER BY ct.position",
        (collection_id,)).fetchall()]
    if sorted(col["track_ids"]) != sorted(track_ids) or len(set(track_ids)) != len(track_ids):
        raise HTTPException(status_code=422, detail="track_ids must list exactly the tracks in the collection")
    db.set_collection_order(collection_id, [*track_ids, *hidden])
    return db.get_collection(collection_id)


@router.put("/api/collections/{collection_id}/meta")
async def collection_meta(collection_id: int, body: dict = Body(...)):
    """kind ('playlist' | 'album'), description and artwork_track_id (a member track whose cover is the album artwork;
    null clears it)."""
    col = db.get_collection(collection_id)
    if col is None:
        raise HTTPException(status_code=404, detail="collection not found")
    kind = body.get("kind")
    if kind is not None and kind not in ("playlist", "album"):
        raise HTTPException(status_code=422, detail="kind must be 'playlist' or 'album'")
    desc = body.get("description")
    if desc is not None and (not isinstance(desc, str) or len(desc) > 2000):
        raise HTTPException(status_code=422, detail="description must be text of at most 2000 characters")
    art = body.get("artwork_track_id", "unset")
    clear = art is None
    if art not in ("unset", None):
        if isinstance(art, bool) or not isinstance(art, int) or art not in col["track_ids"]:
            raise HTTPException(status_code=422, detail="artwork_track_id must be a track in this collection")
    db.update_collection_meta(collection_id, kind=kind, description=desc, clear_artwork=clear,
                              artwork_track_id=art if art not in ("unset", None) else None)
    return db.get_collection(collection_id)


def _archive_response(path: Path, filename: str):
    return _TempFileResponse(path, media_type="application/zip", filename=filename)


def _arch_http(exc: archive.ArchiveError) -> HTTPException:
    return HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message})


@router.get("/api/collections/{collection_id}/export")
async def export_album(collection_id: int, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    """Album export: zip with manifest (ordered tracks, artwork) + audio. Rights-gated per track."""
    actor = "mcp" if (x_l23_actor or "").strip().lower() == "mcp" else "ui"
    try:
        path = await asyncio.to_thread(archive.build_album_archive, collection_id, actor)
    except archive.ArchiveError as exc:
        raise _arch_http(exc) from exc
    return _archive_response(path, f"album_{collection_id}.l23album.zip")


@router.get("/api/projects/{project_id}/export")
async def export_project(project_id: int, x_l23_actor: Optional[str] = Header(None, alias="X-L23-Actor")):
    actor = "mcp" if (x_l23_actor or "").strip().lower() == "mcp" else "ui"
    try:
        path = await asyncio.to_thread(archive.build_project_archive, project_id, actor)
    except archive.ArchiveError as exc:
        raise _arch_http(exc) from exc
    return _archive_response(path, f"project_{project_id}.l23project.zip")


@router.post("/api/library/import")
async def import_archive(archive_file: UploadFile = File(..., alias="archive"), dry_run: bool = Query(False)):
    """Imports a project/album archive (validated first, all-or-nothing). Never executes anything from it."""
    size = archive_file.size
    if size is not None and size > 8 * 1024 ** 3:
        raise HTTPException(status_code=413, detail="the archive is too large")
    fd, name = tempfile.mkstemp(prefix="import_", suffix=".zip", dir=archive._tmp_dir())
    import os
    written = 0
    with os.fdopen(fd, "wb") as out:
        while True:
            chunk = await archive_file.read(1 << 20)
            if not chunk:
                break
            written += len(chunk)
            if written > 8 * 1024 ** 3:
                break
            out.write(chunk)
    tmp = Path(name)
    try:
        return await asyncio.to_thread(archive.import_archive, tmp, actor="ui", dry_run=dry_run)
    except archive.ArchiveError as exc:
        raise _arch_http(exc) from exc
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- track revisions / lineage
@router.get("/api/tracks/{track_id}/revisions")
async def track_revisions(track_id: int):
    if not db.get_track(track_id):
        raise HTTPException(status_code=404, detail="track not found")
    return {"data": [{"id": r["id"], "created_at": r["created_at"], "title": r["title"], "description": r["description"],
                      "tags": json.loads(r["tags_json"])} for r in db.list_track_revisions(track_id)]}


@router.get("/api/tracks/{track_id}/lineage")
async def track_lineage(track_id: int):
    g = lineage.lineage(track_id)
    if g is None:
        raise HTTPException(status_code=404, detail="track not found")
    return g


# ---------------------------------------------------------------- backups
def _bk_http(exc: backup.BackupError) -> HTTPException:
    return HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message})


@router.get("/api/backups")
async def backups_list():
    return {"data": await asyncio.to_thread(backup.list_backups), "settings": backup.settings()}


@router.post("/api/backups")
async def backups_create(label: str = Body("manual", embed=True)):
    try:
        return await asyncio.to_thread(backup.create_backup, label or "manual")
    except backup.BackupError as exc:
        raise _bk_http(exc) from exc


@router.put("/api/backups/settings")
async def backups_settings(interval_hours: Optional[float] = Body(None, embed=True), keep: Optional[int] = Body(None, embed=True)):
    try:
        return backup.set_settings(interval_hours, keep)
    except backup.BackupError as exc:
        raise _bk_http(exc) from exc


@router.post("/api/backups/{backup_id}/verify")
async def backups_verify(backup_id: str):
    try:
        res = await asyncio.to_thread(backup.verify_backup, backup_id)
    except backup.BackupError as exc:
        raise _bk_http(exc) from exc
    res.pop("manifest", None)
    return res


@router.post("/api/backups/{backup_id}/restore", dependencies=[Depends(perms.guard("backup.restore"))])
async def backups_restore(backup_id: str, dry_run: bool = Body(True, embed=True)):
    """dry_run defaults to true (a report); a real restore must say dry_run: false."""
    try:
        return await asyncio.to_thread(backup.restore, backup_id, dry_run=dry_run)
    except backup.BackupError as exc:
        raise _bk_http(exc) from exc


@router.delete("/api/backups/{backup_id}", dependencies=[Depends(perms.guard("backup.delete"))])
async def backups_delete(backup_id: str):
    try:
        await asyncio.to_thread(backup.delete_backup, backup_id)
    except backup.BackupError as exc:
        raise _bk_http(exc) from exc
    return {"deleted": True}


# ---------------------------------------------------------------- diagnostics
@router.get("/api/system/diagnostics")
async def diagnostics_json(include_titles: bool = Query(False)):
    return await asyncio.to_thread(diagnostics.collect, include_titles=include_titles)


@router.get("/api/system/diagnostics.zip")
async def diagnostics_zip(include_titles: bool = Query(False)):
    fd, name = tempfile.mkstemp(prefix="diag_", suffix=".zip", dir=archive._tmp_dir())
    import os
    os.close(fd)
    await asyncio.to_thread(diagnostics.build_bundle, Path(name), include_titles=include_titles)
    return _TempFileResponse(name, media_type="application/zip", filename="remiqora-diagnostics.zip")


# ---------------------------------------------------------------- lyric timing (LIB-013, editable; no aligner model)
from fastapi.responses import PlainTextResponse  # noqa: E402

from .. import lyric_timing  # noqa: E402


def _timed_track(track_id: int):
    row = db.get_track(track_id)
    if not row:
        raise HTTPException(status_code=404, detail="track not found")
    return row, ((row["duration_ms"] or 0) / 1000.0) or None


@router.get("/api/tracks/{track_id}/lyrics-timing")
async def get_lyrics_timing(track_id: int):
    _timed_track(track_id)
    got = lyric_timing.get(track_id)
    return got or {"track_id": track_id, "lines": [], "source": None, "updated_at": None,
                   "aligner": "not installed: timestamps are typed, imported or estimated, never auto-aligned"}


@router.put("/api/tracks/{track_id}/lyrics-timing")
async def put_lyrics_timing(track_id: int, body: dict = Body(...)):
    """`lines` ([{t, text, confidence?}]) or `lrc` (LRC text). Timestamps must not go backwards or pass the track's end."""
    _, dur = _timed_track(track_id)
    try:
        if "lrc" in body:
            if not isinstance(body["lrc"], str) or len(body["lrc"]) > 200_000:
                raise lyric_timing.TimingError("lrc must be text")
            lines, source = lyric_timing.validate(lyric_timing.parse_lrc(body["lrc"]), dur), "imported"
        else:
            lines, source = lyric_timing.validate(body.get("lines"), dur), "manual"
    except lyric_timing.TimingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return lyric_timing.put(track_id, lines, source)


@router.post("/api/tracks/{track_id}/lyrics-timing/estimate")
async def estimate_lyrics_timing(track_id: int):
    """A starting point only: the lyrics spread evenly over the duration (source 'estimated_even', no confidence)."""
    row, dur = _timed_track(track_id)
    lines = lyric_timing.estimate(row["lyrics"], dur)
    if not lines:
        raise HTTPException(status_code=422, detail="the track needs lyrics and a known duration")
    return lyric_timing.put(track_id, lines, "estimated_even")


def _analysis_audio(row, use_vocals: bool) -> Path:
    """The vocal stem when asked for and present, else the track's own audio file (local read only)."""
    if use_vocals and row["stems_json"]:
        v = json.loads(row["stems_json"]).get("vocals")
        if v and Path(v).is_file():
            return Path(v)
    p = Path(row["audio_path"] or "")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="the track's audio file is missing")
    return p


@router.get("/api/aux-models/status")
async def aux_models_status():
    from .. import aux_models

    return aux_models.status()


LOW_CONFIDENCE = 0.1  # below this the model itself is not sure of the line; the editor shows it as an estimate


@router.post("/api/tracks/{track_id}/lyrics-timing/align")
async def align_lyrics_timing(track_id: int, body: dict = Body(default={})):
    """Forced alignment of the track's lyrics to its audio (wav2vec2 CTC, English letters only). Lines the aligner cannot
    place (Bengali, empty) keep the previous line's time with confidence 0 and are listed in `unaligned`."""
    import re

    from .. import aux_models

    row, dur = _timed_track(track_id)
    lines = [ln.strip() for ln in (row["lyrics"] or "").splitlines() if ln.strip() and not re.fullmatch(r"\[[^\]]*\]", ln.strip())]
    if not lines:
        raise HTTPException(status_code=422, detail="the track has no lyrics to align")
    audio = _analysis_audio(row, bool(body.get("use_vocals", True)))
    lang = body.get("language") or aux_models.lyric_language(lines)  # 'en' | 'bn'; a missing pack is a 409, never a fallback
    if lang not in aux_models.ALIGN_LANGS:
        raise HTTPException(status_code=422, detail=f"language must be one of {sorted(aux_models.ALIGN_LANGS)}")
    try:
        res = await asyncio.to_thread(aux_models.align, audio, lines, body.get("device", "auto"), 900, lang)
    except aux_models.AuxModelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    out, last, unaligned = [], 0.0, []
    for ln, r in zip(lines, res["lines"]):
        if r.get("aligned"):
            last = r["t"]
            out.append({"t": r["t"], "text": ln[:lyric_timing.MAX_TEXT], "confidence": r["confidence"]})
        else:
            # a line in a script the aligner cannot place is named as such; it is never given a guessed time
            unaligned.append({"line": r["i"] + 1, "reason": lyric_timing.unsupported_reason(ln) if lang == "en" and lyric_timing.script_of(ln) else r.get("reason")})
            out.append({"t": last, "text": ln[:lyric_timing.MAX_TEXT], "confidence": 0})
    if not any(r.get("aligned") for r in res["lines"]):
        scripts = sorted({s for s in (lyric_timing.script_of(ln) for ln in lines) if s})
        msg = (f"These lyrics are in {' / '.join(scripts)}: the {'Bengali' if lang == 'bn' else 'English'} aligner could not place any line and never guesses, so nothing was aligned "
               "and nothing was saved. Use 'Estimate' for an even spread, or type / import the timestamps (the lines stay editable)."
               if scripts else "No line could be placed by the aligner; nothing was saved. Use 'Estimate' or type the timestamps.")
        raise HTTPException(status_code=422, detail=msg)
    anchored = res.get("method") == "segment_anchored"
    try:
        saved = lyric_timing.put(track_id, lyric_timing.validate(out, dur), f"aligned_wav2vec2_{lang}_anchored" if anchored else f"aligned_wav2vec2_{lang}")
    except lyric_timing.TimingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    saved["alignment"] = {k: res.get(k) for k in ("device", "cuda_arch", "seconds", "audio_seconds", "stride_s", "path_consistent", "model", "method",
                                                  "segments", "mean_confidence_global", "mean_confidence_anchored", "gap_crossings_global", "gap_crossings_anchored")}
    saved["unaligned"] = unaligned
    saved["low_confidence_lines"] = [i + 1 for i, ln in enumerate(out) if ln["confidence"] is not None and 0 < ln["confidence"] < LOW_CONFIDENCE]
    saved["audio_used"] = "vocals stem" if audio.name.startswith("vocals") else "full mix"
    return saved


@router.post("/api/tracks/{track_id}/transcribe")
async def transcribe_track(track_id: int, body: dict = Body(default={})):
    """Whisper transcript ('base' default, or model='large-v3' once installed) with word timestamps; when the track has lyrics, the word error rate against them is
    reported as a lyric-preservation measure (an estimate: Whisper base is small and sung vocals are hard)."""
    from .. import aux_models

    row, _ = _timed_track(track_id)
    audio = _analysis_audio(row, bool(body.get("use_vocals", True)))
    lang = body.get("language")
    if lang is not None and (not isinstance(lang, str) or not lang.isalpha() or len(lang) > 12):
        raise HTTPException(status_code=422, detail="language must be a plain language name or code such as 'english' or 'bn'")
    try:
        res = await asyncio.to_thread(aux_models.transcribe, audio, lang, body.get("device", "auto"), 900, body.get("model", "base"))
    except aux_models.AuxModelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if (row["lyrics"] or "").strip():
        res["wer_vs_lyrics"] = None if res.get("degenerate") else round(aux_models.wer(row["lyrics"], res["text"]), 4)
        if res.get("degenerate"):
            res["note"] = "The model fell into a repetition loop on this audio; no word error rate is reported."
    return res


@router.get("/api/tracks/{track_id}/lyrics-timing.lrc")
async def lyrics_timing_lrc(track_id: int):
    row, _ = _timed_track(track_id)
    got = lyric_timing.get(track_id)
    if not got:
        raise HTTPException(status_code=404, detail="no timestamps yet")
    return PlainTextResponse(lyric_timing.to_lrc(got["lines"], row["title"]), media_type="text/plain; charset=utf-8")
