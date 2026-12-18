"""Editable lyric timestamps (LRC) for a library track (LIB-013, partial).

No alignment / ASR model is installed or approved, so nothing here claims to *align* audio: lines are either typed or
imported by the user (source 'manual' / 'imported'), or spread evenly over the track's duration as a starting point
(source 'estimated_even', confidence null, always shown as an estimate). Real forced alignment needs an owner-approved
aligner model (gap analysis LIB-013); the data model already carries a per-line ``confidence`` for it.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from . import db

_TAG = re.compile(r"^\s*((?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+)\s*(.*)$")
_STAMP = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
MAX_LINES = 2000
MAX_TEXT = 500


class TimingError(ValueError):
    pass


def _ensure() -> None:
    db.get_db().execute("CREATE TABLE IF NOT EXISTS lyric_timing (track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,"
                        " lines_json TEXT NOT NULL, source TEXT NOT NULL, updated_at TEXT NOT NULL)")


def parse_lrc(text: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for raw in (text or "").splitlines():
        m = _TAG.match(raw)
        if not m:
            continue
        body = m.group(2).strip()
        for s in _STAMP.finditer(m.group(1)):
            frac = s.group(3) or "0"
            lines.append({"t": round(int(s.group(1)) * 60 + int(s.group(2)) + int(frac) / (10 ** len(frac)), 3), "text": body, "confidence": None})
    if len(lines) > MAX_LINES:
        raise TimingError(f"more than {MAX_LINES} lines")
    lines.sort(key=lambda x: x["t"])
    return lines


def to_lrc(lines: list[dict[str, Any]], title: str = "") -> str:
    out = [f"[ti:{title}]"] if title else []
    for ln in lines:
        t = max(0.0, float(ln["t"]))
        out.append(f"[{int(t // 60):02d}:{t % 60:05.2f}]{ln['text']}")
    return "\n".join(out) + "\n"


def validate(lines: Any, duration_s: Optional[float]) -> list[dict[str, Any]]:
    if not isinstance(lines, list) or len(lines) > MAX_LINES:
        raise TimingError(f"lines must be a list of at most {MAX_LINES}")
    out, last = [], -1.0
    for i, ln in enumerate(lines):
        if not isinstance(ln, dict) or isinstance(ln.get("t"), bool) or not isinstance(ln.get("t"), (int, float)):
            raise TimingError(f"line {i + 1}: t must be a number of seconds")
        t, text = float(ln["t"]), ln.get("text", "")
        if not (0 <= t < 24 * 3600) or t != t:
            raise TimingError(f"line {i + 1}: t is out of range")
        if duration_s and t > duration_s + 1.0:
            raise TimingError(f"line {i + 1}: {t:.2f} s is after the end of the track ({duration_s:.2f} s)")
        if t < last:
            raise TimingError(f"line {i + 1}: timestamps must not go backwards")
        if not isinstance(text, str) or len(text) > MAX_TEXT:
            raise TimingError(f"line {i + 1}: text must be at most {MAX_TEXT} characters")
        conf = ln.get("confidence")
        if conf is not None and (isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1):
            raise TimingError(f"line {i + 1}: confidence must be 0..1 or null")
        out.append({"t": round(t, 3), "text": text.strip(), "confidence": conf})
        last = t
    return out


def estimate(lyrics: str, duration_s: Optional[float]) -> list[dict[str, Any]]:
    """Lines spread evenly over the duration (section headers like [Verse] are skipped). Only a starting point."""
    texts = [ln.strip() for ln in (lyrics or "").splitlines() if ln.strip() and not re.fullmatch(r"\[[^\]]*\]", ln.strip())]
    if not texts or not duration_s or duration_s <= 0:
        return []
    step = duration_s / len(texts)
    return [{"t": round(i * step, 3), "text": t[:MAX_TEXT], "confidence": None} for i, t in enumerate(texts[:MAX_LINES])]


def get(track_id: int) -> Optional[dict[str, Any]]:
    with db._lock:
        _ensure()
        r = db.get_db().execute("SELECT * FROM lyric_timing WHERE track_id = ?", (track_id,)).fetchone()
    return None if r is None else {"track_id": track_id, "lines": json.loads(r["lines_json"]), "source": r["source"], "updated_at": r["updated_at"]}


def put(track_id: int, lines: list[dict[str, Any]], source: str) -> dict[str, Any]:
    with db._lock:
        _ensure()
        c = db.get_db()
        c.execute("INSERT INTO lyric_timing (track_id, lines_json, source, updated_at) VALUES (?, ?, ?, ?)"
                  " ON CONFLICT(track_id) DO UPDATE SET lines_json = excluded.lines_json, source = excluded.source, updated_at = excluded.updated_at",
                  (track_id, json.dumps(lines, ensure_ascii=False), source, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        c.commit()
    return get(track_id)  # type: ignore[return-value]
