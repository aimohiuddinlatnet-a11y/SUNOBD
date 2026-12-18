"""Local, model-free audio -> MIDI transcription (STEM-008 alternative to the YuE2 / MuScriptor route).

CPU DSP only (librosa CQT + peak picking + note tracking, no neural model, no new dependency): it works without YuE2
and without any download. QUALITY IS LIMITED and must be shown as such: it is best on clean single-instrument or
sparse material (bass, a piano or guitar stem, a lead), weaker on dense mixes (merged chords, octave errors, missed
quiet notes) and it does not separate instruments or follow drums. The result is labelled `engine: local_dsp`.

`notes` are (onset_s, offset_s, midi_pitch, velocity). `write_midi` writes a standard format-0 file by hand (no mido), so
the file can be read by any DAW / parser; `note_f1` scores a transcription against known notes (mir_eval-style: onset
within 50 ms and exact pitch) and is used on a synthetic fixture with known ground truth.
"""
from __future__ import annotations

import struct
from typing import Any

import numpy as np

SR = 22050
HOP = 512
FMIN_MIDI = 28  # E1
N_BINS = 12 * 7 + 1
QUALITY_NOTE = ("Quick local transcription (signal processing, no AI model): rough. Best on one instrument at a time "
                "(bass, piano, guitar, lead); dense mixes give merged chords, wrong octaves and missed notes, and drums "
                "are not transcribed. Check and edit the notes before relying on them.")


def transcribe(y: np.ndarray, sr: int, min_note_s: float = 0.08, rel_thresh_db: float = 24.0, abs_floor_db: float = -62.0, max_poly: int = 0) -> list[tuple[float, float, int, int]]:
    import librosa

    m = np.atleast_2d(y).mean(axis=0).astype(np.float32)
    if sr != SR:
        m = librosa.resample(m, orig_sr=sr, target_sr=SR)
    if not np.any(m):
        return []
    fmin = librosa.midi_to_hz(FMIN_MIDI)
    C = np.abs(librosa.cqt(m, sr=SR, hop_length=HOP, fmin=fmin, n_bins=N_BINS, bins_per_octave=12, filter_scale=1.0))
    ref = float(C.max()) + 1e-9
    D = 20 * np.log10(C / ref + 1e-9)  # dB relative to the loudest cell
    n_pitch, n_frames = D.shape
    frame_peak = D.max(axis=0)
    active = np.zeros_like(D, dtype=bool)
    for t in range(n_frames):
        col = D[:, t]
        # local maxima above a threshold that follows the loudest bin of this frame (so quiet frames still get notes)
        thr = max(frame_peak[t] - rel_thresh_db, abs_floor_db)
        peaks = np.where((col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]) & (col[1:-1] > thr))[0] + 1
        if max_poly:  # a single-line source (bass, a lead): only the strongest peak(s) of the frame are candidates
            peaks = peaks[np.argsort(col[peaks])[::-1][:max_poly]]
        for p in sorted(peaks):
            # a harmonic (octave, 12th, 2 octaves, 2 oct + 3rd / 5th) of a clearly stronger lower partial is not a new note
            if any(p - h >= 0 and active[p - h, t] and col[p - h] > col[p] + 3 for h in (12, 19, 24, 28, 31)):
                continue
            active[p, t] = True
    # close one-frame gaps, then track runs into notes
    for p in range(n_pitch):
        row = active[p]
        gaps = np.where(~row[1:-1] & row[:-2] & row[2:])[0] + 1
        row[gaps] = True
    notes: list[tuple[float, float, int, int]] = []
    fps = SR / HOP
    for p in range(n_pitch):
        row = active[p]
        edges = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            dur = (e - s) / fps
            if dur < min_note_s:
                continue
            level = float(D[p, s:e].max())
            vel = int(np.clip(40 + (level + 40) * 2.2, 30, 120))
            notes.append((round(s / fps, 4), round(e / fps, 4), FMIN_MIDI + p, vel))
    notes.sort()
    return notes


def write_midi(notes: list[tuple[float, float, int, int]], tempo_bpm: float = 120.0, ppq: int = 480) -> bytes:
    """Standard MIDI file, format 0, one track, one tempo event; times are converted from seconds at `tempo_bpm`."""
    tps = ppq * tempo_bpm / 60.0  # ticks per second
    events: list[tuple[int, int, bytes]] = []  # (tick, order, data); note-off (order 0) sorts before note-on (1) at the same tick
    for on, off, pitch, vel in notes:
        t0, t1 = int(round(on * tps)), max(int(round(off * tps)), int(round(on * tps)) + 1)
        events.append((t0, 1, bytes([0x90, pitch & 0x7F, vel & 0x7F])))
        events.append((t1, 0, bytes([0x80, pitch & 0x7F, 0])))
    events.sort(key=lambda e: (e[0], e[1]))

    def vlq(n: int) -> bytes:
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    track = bytearray()
    track += b"\x00\xff\x51\x03" + struct.pack(">I", int(60_000_000 / tempo_bpm))[1:]
    last = 0
    for tick, _o, data in events:
        track += vlq(tick - last) + data
        last = tick
    track += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq) + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)


def note_f1(est: list[tuple], ref: list[tuple], onset_tol_s: float = 0.05) -> dict[str, Any]:
    """Note-level precision / recall / F1: an estimated note matches a reference note of the same MIDI pitch whose onset
    is within onset_tol_s (each reference note used once)."""
    used: set[int] = set()
    tp = 0
    for on, _off, p, *_ in est:
        best, bi = None, None
        for i, (ron, _roff, rp, *_r) in enumerate(ref):
            if i in used or rp != p:
                continue
            d = abs(ron - on)
            if d <= onset_tol_s and (best is None or d < best):
                best, bi = d, i
        if bi is not None:
            used.add(bi)
            tp += 1
    prec = tp / len(est) if est else 0.0
    rec = tp / len(ref) if ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "n_est": len(est), "n_ref": len(ref),
            "onset_tolerance_ms": int(onset_tol_s * 1000)}


def transcribe_file(path, tempo_hint: float | None = None, max_poly: int = 0) -> tuple[bytes, dict[str, Any]]:
    from . import remix_metrics as rm

    y, sr = rm.load_audio(path)
    notes = transcribe(y, sr, max_poly=max_poly)
    if not tempo_hint:
        try:
            tempo_hint = rm._tempo(y, sr)
        except Exception:  # noqa: BLE001 - a tempo estimate is only the written tempo map, not the notes
            tempo_hint = None
    tempo = float(tempo_hint) if tempo_hint and 40 <= tempo_hint <= 240 else 120.0
    data = write_midi(notes, tempo)
    info = {"engine": "local_dsp", "notes": len(notes), "duration_s": round(y.shape[-1] / sr, 2), "tempo_bpm_written": tempo,
            "pitch_range": [min(n[2] for n in notes), max(n[2] for n in notes)] if notes else None, "max_poly": max_poly or None, "quality_note": QUALITY_NOTE}
    return data, info
