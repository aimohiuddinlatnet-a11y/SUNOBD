"""Mix export encoding for the editor (LIB-009): the browser renders the mix and sends it here as a WAV; this turns it into
FLAC or MP3 with the app's FFmpeg and only with an LGPL build (docs/FFMPEG_LICENSING.md): a build configured with
--enable-gpl or --enable-nonfree is refused, so a GPL ffmpeg that happens to be on the PATH is never used for an export.
Fixed arguments only (no user-supplied ffmpeg options, no paths); the audio stays on this machine."""
from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from .. import aproc, tagging
from .routes_yue2_upload import get_ffmpeg_bin

router = APIRouter(prefix="/api/export", tags=["export"])

MAX_WAV_BYTES = 1024 * 1024 * 1024  # a 1 GB WAV is about 90 minutes of 24-bit stereo at 48 kHz
_license_cache: dict[str, tuple[str, str]] = {}


async def ffmpeg_license(ffmpeg_bin: str) -> tuple[str, str]:
    """("lgpl" | "gpl" | "nonfree", version line) read from `ffmpeg -version`; cached per binary."""
    if ffmpeg_bin in _license_cache:
        return _license_cache[ffmpeg_bin]
    proc = await aproc.create_subprocess_exec(ffmpeg_bin, "-hide_banner", "-version", stdout=aproc.PIPE, stderr=aproc.PIPE, stream_stdout=False)
    out, _ = await asyncio.wait_for(proc.communicate(), 20)
    text = (out or b"").decode("utf-8", "replace")
    first = text.splitlines()[0] if text else ""
    kind = "nonfree" if "--enable-nonfree" in text else "gpl" if "--enable-gpl" in text else "lgpl"
    _license_cache[ffmpeg_bin] = (kind, first)
    return _license_cache[ffmpeg_bin]


class _TempFile(FileResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            Path(self.path).unlink(missing_ok=True)


@router.get("/encoders")
async def encoders():
    """Which export encoders are available: FLAC / MP3 need an LGPL ffmpeg."""
    ffmpeg_bin = get_ffmpeg_bin()
    if not ffmpeg_bin:
        return {"ffmpeg": False, "license": None, "formats": []}
    kind, line = await ffmpeg_license(ffmpeg_bin)
    return {"ffmpeg": True, "license": kind, "version": line, "formats": ["flac", "mp3"] if kind == "lgpl" else []}


@router.post("/encode")
async def encode(request: Request, format: str = Query(..., pattern="^(flac|mp3)$"), bit_depth: int = Query(16, ge=16, le=24),
                 kbps: int = Query(320)):
    """Body: a WAV file (PCM 16/24 bit). Answers with the same audio as FLAC (same sample rate, 16 or 24 bit) or MP3
    (CBR; sample rate capped at 48 kHz, kbps 128/192/256/320)."""
    if kbps not in (128, 192, 256, 320):
        raise HTTPException(status_code=422, detail="kbps must be 128, 192, 256 or 320")
    ffmpeg_bin = get_ffmpeg_bin()
    if not ffmpeg_bin:
        raise HTTPException(status_code=503, detail="ffmpeg is not installed: FLAC and MP3 export are unavailable")
    kind, _ = await ffmpeg_license(ffmpeg_bin)
    if kind != "lgpl":
        raise HTTPException(status_code=503, detail=f"the ffmpeg found is a {kind.upper()} build; export encoding uses an LGPL build only")
    tagging.DOWNLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
    fd, src = tempfile.mkstemp(suffix=".wav", dir=str(tagging.DOWNLOAD_TMP_DIR))
    size = 0
    try:
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_WAV_BYTES:
                    raise HTTPException(status_code=413, detail="the mix is larger than 1 GB")
                f.write(chunk)
        if size < 44 or Path(src).read_bytes()[:4] != b"RIFF":
            raise HTTPException(status_code=422, detail="the body must be a WAV file")
        fd2, out = tempfile.mkstemp(suffix=f".{format}", dir=str(tagging.DOWNLOAD_TMP_DIR))
        os.close(fd2)
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-map", "0:a", "-map_metadata", "-1"]
        if format == "flac":
            cmd += ["-c:a", "flac", "-compression_level", "5"]
            cmd += ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"] if bit_depth == 24 else ["-sample_fmt", "s16"]
        else:
            cmd += ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-id3v2_version", "3"]
            rate, _depth = await tagging.probe_audio(ffmpeg_bin, Path(src))
            if rate > 48000:
                cmd += ["-ar", "48000"]
        cmd.append(out)
        if not await tagging._run_ffmpeg(cmd, out):
            raise HTTPException(status_code=500, detail="ffmpeg could not encode the mix")
    finally:
        Path(src).unlink(missing_ok=True)
    return _TempFile(out, media_type="audio/flac" if format == "flac" else "audio/mpeg", headers={"X-L23-Ffmpeg-License": kind})
