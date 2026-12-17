"""Record-upload API for REF-002. The microphone capture and trimming happen in the frontend; the backend only
validates and keeps the uploaded take (local data dir, never committed) and exposes it for profile creation."""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .. import db
from . import analysis
from .profiles import StyleError

MAX_BYTES = 100 * 1024 * 1024
_ID = re.compile(r"^[0-9a-f]{32}$")
SOURCES = ("mic", "upload")


def _dir() -> Path:
    d = Path(db.DATA_DIR) / "style_recordings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meta(rid: str) -> Path:
    if not isinstance(rid, str) or not _ID.match(rid):
        raise StyleError("INVALID_INPUT", "invalid recording id")
    return _dir() / f"{rid}.json"


def save(data: bytes, filename: str = "", source: str = "mic") -> dict:
    if source not in SOURCES:
        raise StyleError("INVALID_INPUT", "source must be mic or upload")
    if not data or len(data) > MAX_BYTES:
        raise StyleError("INVALID_INPUT", "audio is empty or larger than 100 MB")
    suffix = Path(filename or "").suffix.lower()
    try:
        y, sr = analysis.decode_audio(data, suffix)
    except analysis.AnalysisError as e:
        raise StyleError("INVALID_AUDIO", str(e))
    dur = y.size / sr
    if dur < analysis.MIN_SECONDS:
        raise StyleError("INVALID_AUDIO", f"recording too short ({dur:.1f}s; need at least {analysis.MIN_SECONDS}s)")
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-4:
        raise StyleError("INVALID_AUDIO", "recording is silent (check the microphone)")
    rid = uuid.uuid4().hex
    (_dir() / f"{rid}.bin").write_bytes(data)
    m = {"id": rid, "source": source, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
         "duration_sec": round(dur, 2), "peak": round(peak, 4), "suffix": suffix if re.match(r"^\.[a-z0-9]{1,5}$", suffix) else ".bin",
         "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _meta(rid).write_text(json.dumps(m), encoding="utf-8")
    return m


def get(rid: str) -> dict:
    p = _meta(rid)
    if not p.exists():
        raise StyleError("NOT_FOUND", "recording not found", 404)
    return json.loads(p.read_text(encoding="utf-8"))


def read_bytes(rid: str) -> tuple[bytes, dict]:
    m = get(rid)
    return (_dir() / f"{rid}.bin").read_bytes(), m


def list_all() -> list[dict]:
    out = []
    for f in sorted(_dir().glob("*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def delete(rid: str) -> None:
    m = _meta(rid)
    if not m.exists():
        raise StyleError("NOT_FOUND", "recording not found", 404)
    m.unlink()
    b = _dir() / f"{rid}.bin"
    if b.exists():
        b.unlink()
