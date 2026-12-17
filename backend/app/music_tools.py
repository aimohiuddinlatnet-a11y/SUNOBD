"""Read-only music helpers for the library API and the MCP server (app/api/routes_music_tools.py).

Nothing here writes to the library or starts a job.

* search_tracks: case-insensitive text search over title, model, tags and lyrics. Every whitespace-separated term must
  appear in at least one of those fields (so "jazz 90" finds a tagged jazz track with 90 in its title or lyrics).
* estimate_tempo_key: a CPU digital-signal-processing estimate (librosa beat tracking, Krumhansl-Schmuckler key
  profiles over a chroma spectrogram). It is an estimate from the audio, not a model's opinion, and it says so in
  its `method` field. It loads at most `max_seconds` of audio.
* midi_summary: a minimal Standard MIDI File reader (header, tracks, running status, tempo and time-signature meta
  events). It counts notes and reads pitch range and duration; it does not keep the notes.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Iterable

MAX_QUERY = 200
MAX_MIDI_BYTES = 2 * 1024 * 1024
ANALYSIS_SECONDS = 180.0
TEMPO_METHOD = "librosa.beat.beat_track (DSP estimate)"
KEY_METHOD = "Krumhansl-Schmuckler key profiles over librosa.feature.chroma_cqt (DSP estimate)"
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl-Kessler key profiles (index 0 = the tonic).
_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


class MusicToolError(ValueError):
    """The input cannot be read or is not a valid file of its kind."""


# ---------------------------------------------------------------- search

def _terms(query: str) -> list[str]:
    return [t for t in query.strip().lower()[:MAX_QUERY].split() if t]


def search_tracks(tracks: Iterable[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """The tracks (dicts as the library lists them) that match every term of the query; newest order is kept."""
    terms = _terms(query)
    if not terms:
        return list(tracks)
    out = []
    for t in tracks:
        haystack = [str(t.get("title") or ""), str(t.get("model") or ""), str(t.get("lyrics") or "")]
        haystack += [str(x) for x in (t.get("tags") or [])]
        fields = [h.lower() for h in haystack]
        if all(any(term in f for f in fields) for term in terms):
            out.append(t)
    return out


def page(items: list[Any], offset: int, limit: int) -> tuple[list[Any], int | None]:
    """A slice and the offset of the next page (None when this is the last one)."""
    end = offset + limit
    return items[offset:end], (end if end < len(items) else None)


# ---------------------------------------------------------------- tempo and key

def _pitch_class_scores(chroma_mean: Any) -> tuple[str, float]:
    import numpy as np

    best_name, best_r = "", -2.0
    for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
        base = np.asarray(profile, dtype=float)
        for shift in range(12):
            rotated = np.roll(base, shift)
            r = float(np.corrcoef(chroma_mean, rotated)[0, 1])
            if r > best_r:
                best_r, best_name = r, f"{NOTE_NAMES[shift]} {mode}"
    return best_name, best_r


def estimate_tempo_key(path: Path, max_seconds: float = ANALYSIS_SECONDS) -> dict[str, Any]:
    """Tempo (BPM) and key of an audio file. Raises MusicToolError when the file cannot be decoded."""
    import librosa
    import numpy as np

    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True, duration=max_seconds)
    except Exception as exc:  # noqa: BLE001 - any decoder failure is the caller's bad input
        raise MusicToolError("the audio could not be decoded") from exc
    if y is None or len(y) < sr // 2:
        raise MusicToolError("the audio is too short to estimate a tempo or key")
    tempo, _beats = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    if not np.any(chroma_mean > 0):
        key, corr = None, None
    else:
        key, corr = _pitch_class_scores(chroma_mean)
    return {
        "tempo_bpm": round(bpm, 1) if bpm > 0 else None,
        "key": key,
        "key_correlation": round(corr, 3) if corr is not None else None,
        "analysed_seconds": round(len(y) / sr, 2),
        "method": {"tempo": TEMPO_METHOD, "key": KEY_METHOD},
        "note": "Estimates from the audio signal. Tempo can be half or double the felt pulse; key is weak for "
                "ambiguous or atonal material.",
    }


# ---------------------------------------------------------------- MIDI summary

def _vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if pos >= len(data):
            raise MusicToolError("truncated MIDI variable-length value")
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, pos
    raise MusicToolError("MIDI variable-length value too long")


def midi_summary(data: bytes) -> dict[str, Any]:
    """Counts and ranges of a Standard MIDI File. Raises MusicToolError for anything that is not one."""
    if len(data) > MAX_MIDI_BYTES:
        raise MusicToolError("the MIDI file is too large to summarise")
    if len(data) < 14 or data[:4] != b"MThd":
        raise MusicToolError("not a Standard MIDI File")
    hlen = struct.unpack(">I", data[4:8])[0]
    fmt, ntrk, division = struct.unpack(">HHH", data[8:14])
    if division == 0:
        raise MusicToolError("the MIDI file has a zero time division")
    pos = 8 + hlen
    notes = 0
    pitches: list[int] = []
    channels: set[int] = set()
    tempo_events: list[tuple[int, int]] = []   # (absolute tick, microseconds per quarter)
    time_sig = None
    max_tick = 0
    tracks_read = 0
    while pos + 8 <= len(data) and tracks_read < ntrk:
        cid = data[pos:pos + 4]
        clen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        if cid != b"MTrk":
            pos += clen          # unknown chunks are skipped, as the format asks
            continue
        end = min(pos + clen, len(data))
        tracks_read += 1
        tick, status, running, p = 0, 0, 0, pos
        while p < end:
            delta, p = _vlq(data, p)
            tick += delta
            if p >= end:
                break
            byte = data[p]
            if byte & 0x80:
                status = byte
                p += 1
                if status < 0xF0:          # only channel messages set the running status
                    running = status
            elif running == 0:
                raise MusicToolError("MIDI running status without a status byte")
            else:
                status = running           # data bytes continue the last channel message
            kind = status & 0xF0
            if status == 0xFF:
                mtype = data[p]
                length, p = _vlq(data, p + 1)
                payload = data[p:p + length]
                if mtype == 0x51 and len(payload) == 3:
                    tempo_events.append((tick, int.from_bytes(payload, "big")))
                elif mtype == 0x58 and len(payload) >= 2 and time_sig is None:
                    time_sig = f"{payload[0]}/{2 ** payload[1]}"
                p += length
            elif status in (0xF0, 0xF7):
                length, p = _vlq(data, p)
                p += length
            elif kind in (0xC0, 0xD0):
                p += 1
            elif kind in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                if p + 1 >= len(data):
                    raise MusicToolError("truncated MIDI event")
                note, vel = data[p], data[p + 1]
                p += 2
                channels.add(status & 0x0F)
                if kind == 0x90 and vel > 0:
                    notes += 1
                    pitches.append(note)
            else:
                raise MusicToolError("unknown MIDI status byte")
            max_tick = max(max_tick, tick)
        pos = end
    if tracks_read == 0:
        raise MusicToolError("the MIDI file has no tracks")
    tempo_events.sort()
    if not tempo_events or tempo_events[0][0] > 0:
        tempo_events.insert(0, (0, 500000))  # MIDI default: 120 BPM
    duration_s = _ticks_to_seconds(max_tick, tempo_events, division) if division & 0x8000 == 0 else None
    return {
        "format": fmt, "track_chunks": tracks_read, "ticks_per_quarter": division if division & 0x8000 == 0 else None,
        "notes": notes, "pitch_min": min(pitches) if pitches else None, "pitch_max": max(pitches) if pitches else None,
        "channels": sorted(c + 1 for c in channels),
        "tempo_bpm": round(60_000_000 / tempo_events[0][1], 2) if tempo_events[0][1] else None,
        "tempo_changes": max(0, len(tempo_events) - 1),
        "time_signature": time_sig, "duration_s": round(duration_s, 3) if duration_s is not None else None,
    }


def _ticks_to_seconds(tick: int, tempo_events: list[tuple[int, int]], division: int) -> float:
    seconds, last_tick, current = 0.0, 0, tempo_events[0][1]
    for t, uspq in tempo_events[1:]:
        if t >= tick:
            break
        seconds += (t - last_tick) * current / 1_000_000 / division
        last_tick, current = t, uspq
    seconds += (tick - last_tick) * current / 1_000_000 / division
    return seconds
