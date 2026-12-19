"""Ingest-time validation (VID-002): decide at upload time, before an asset row or a job exists, whether a file is a
usable video. Content is judged by magic bytes plus ffprobe, never by the file name or extension.

Failures are ``L23Error(UNSUPPORTED_MEDIA)`` (HTTP 415). Resource limits (too large / too long) stay typed
``MediaError`` (HTTP 400) because they are not a format problem.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from app.l23.errors import ErrorCode, L23Error

from .analysis.probe import MediaProbe, probe_media
from .media import MediaError

# MediaError.reason values that mean "this is not a usable video file"
UNSUPPORTED_REASONS = frozenset({"NOT_MEDIA", "CORRUPT", "NO_STREAMS", "NO_VIDEO", "EMPTY", "TOOL_FAILED"})


def validate_video_file(path, *, roots: Optional[Iterable] = None) -> MediaProbe:
    """Probe ``path`` and return the probe, or raise UNSUPPORTED_MEDIA. Never leaks the path or tool output."""
    try:
        pr = probe_media(path, roots=roots)
    except MediaError as e:
        if e.reason in UNSUPPORTED_REASONS:
            raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "the file is not a readable video",
                           hint="Use an intact MP4, MOV, MKV or WebM video file; the content is checked, not the name."
                           ) from None
        raise
    if not pr.has_video:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "the file has no video stream",
                       hint="Use a file that contains a video track.")
    return pr


def empty_upload_error() -> L23Error:
    return L23Error(ErrorCode.UNSUPPORTED_MEDIA, "the uploaded file is empty",
                    hint="Use an intact MP4, MOV, MKV or WebM video file.")
