"""Onset and beat detection (librosa, mono analysis copy at 22.05 kHz) with sample-accurate refinement.

Two onset definitions live here:
  * `refine_onset` (legacy, click-track refinement): first sample where the 1 ms smoothed |y| reaches 50 % of the local
    maximum. On sustained real music the window usually OPENS above 50 %, so it returns the window start (t - window):
    it is not an onset detector and must never be used to MEASURE hit error (root cause of B017).
  * `transient` (split-window energy ratio, used for anchors AND for the measured report): the onset is a local maximum
    of R(t) = 10 log10(E[t, t+20 ms] / E[t-20 ms, t]) that reaches TRANSIENT_MIN_DB, refined to the first sample where
    the 1 ms envelope exceeds the pre-onset maximum by half of the rise. Interior local maxima only, so the result is
    never pinned to a search-window edge. Anchors need ANCHOR_MIN_DB (6 dB): a softer attack has no single onset
    instant. On the REAL ACE-Step takes of e2e_real030 a 4 dB / 20 ms detector hits
    6-17 % of random +/-120 ms windows (about what the real one-per-bar transients explain); see
    qa/evidence/5090/vid/sync_debug.

FIXTURE NOTE: the synthetic-click tests prove the maths only; results on real AI music are reported, not asserted.
Downbeats are an ESTIMATE (every 4th beat at the best-scoring phase) and are always flagged `downbeats_estimated`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from . import to_mono

ANALYSIS_SR = 22050
HOP = 256
TRANSIENT_MIN_DB = 4.0          # minimum split-window energy rise for an audible, measurable onset (report)
ANCHOR_MIN_DB = 6.0             # minimum rise for a sync ANCHOR: softer attacks are ambiguous by tens of ms (on the
                                # real take a 4.05 dB event measured +5 ms at 48 kHz, +33 ms at 24 kHz, +29 ms by RMS)
SPLIT_MS = 20.0                 # pre / post window of the energy ratio
TRANSIENT_MIN_SEP_MS = 60.0     # two transients closer than this are one event (the stronger is kept)
BEAT_BACK_S = 0.05              # a beat is 'backed' when a transient lies within 50 ms (it is then moved onto it)


@dataclass(eq=False)
class MusicAnalysis:
    sr: int
    duration_s: float
    bpm: float
    beats_s: np.ndarray
    onsets_s: np.ndarray            # clear transients usable as anchors (split-window rise >= ANCHOR_MIN_DB)
    downbeats_s: np.ndarray
    beat_confidence: float          # 0..1: IBI regularity x fraction of beats backed by an onset
    downbeats_estimated: bool = True
    notes: list = field(default_factory=list)
    beats_backed: Optional[np.ndarray] = None       # bool per beat: a transient lies on it (else grid estimate only)
    onset_db: Optional[np.ndarray] = None           # rise (dB) per onset

    def backed(self, kind: str) -> np.ndarray:
        """Beats / downbeats that coincide with a measurable transient (anchors with nothing audible are excluded)."""
        src = self.beats_s if kind == "beat" else self.downbeats_s
        if self.beats_backed is None or not len(src):
            return src
        ok = set(np.round(self.beats_s[self.beats_backed], 6).tolist())
        return np.asarray([x for x in src if round(float(x), 6) in ok], dtype=np.float64)

    @property
    def beat_period_s(self) -> float:
        return 60.0 / self.bpm if self.bpm > 0 else 0.5

    def to_dict(self) -> dict:
        return {"sr": self.sr, "duration_s": round(self.duration_s, 6), "bpm": round(self.bpm, 4),
                "beats_s": [round(float(x), 6) for x in self.beats_s],
                "onsets_s": [round(float(x), 6) for x in self.onsets_s],
                "downbeats_s": [round(float(x), 6) for x in self.downbeats_s],
                "beat_confidence": round(self.beat_confidence, 4),
                "downbeats_estimated": self.downbeats_estimated, "notes": list(self.notes),
                "beats_backed": None if self.beats_backed is None else [bool(x) for x in self.beats_backed],
                "onset_db": None if self.onset_db is None else [round(float(x), 2) for x in self.onset_db]}


# ----------------------------------------------------------------------------- split-window transient detector

def energy_floor(mono: np.ndarray) -> float:
    """Energy floor added to both windows: -30 dB re the mean power of the WHOLE signal (so near-silence never
    produces a huge ratio). Callers measuring a render pass the floor of that render."""
    m = np.asarray(mono, dtype=np.float64)
    return 1e-3 * float(np.mean(m * m)) + 1e-12 if m.size else 1e-12


def _ratio_db(mono: np.ndarray, idx: np.ndarray, w: int, floor: float) -> np.ndarray:
    n = len(mono)
    c = np.concatenate([[0.0], np.cumsum(mono * mono)])
    lo = np.clip(idx - w, 0, n)
    mid = np.clip(idx, 0, n)
    hi = np.clip(idx + w, 0, n)
    pre = (c[mid] - c[lo]) / w
    post = (c[hi] - c[mid]) / w
    return 10.0 * np.log10((post + floor) / (pre + floor))


def _refine_transient(mono: np.ndarray, sr: int, i_peak: int, w: int) -> int:
    """First sample after (peak - w/2) where the 1 ms |y| envelope exceeds the pre-onset maximum by half the rise."""
    n = len(mono)
    s0 = max(0, i_peak - w // 2)
    a, b = max(0, s0 - w), min(n, i_peak + w)
    if b - a < 4 or s0 <= a:
        return i_peak
    env = uniform_filter1d(np.abs(mono[a:b]), size=max(1, sr // 1000), mode="nearest")
    pre = float(env[:s0 - a].max())
    post_env = env[s0 - a:]
    post = float(post_env.max()) if post_env.size else pre
    if post <= pre:
        return i_peak
    k = int(np.argmax(post_env >= pre + 0.5 * (post - pre)))
    return s0 + k


def _transients(mono: np.ndarray, sr: int, i0: int, i1: int, hop: int, min_db: float, floor: float,
                min_sep_ms: float = TRANSIENT_MIN_SEP_MS):
    """Transients whose ratio peak lies in [i0, i1) samples: (times_s, rise_db), sorted by time."""
    w = max(4, int(round(SPLIT_MS / 1000.0 * sr)))
    sep = int(round(min_sep_ms / 1000.0 * sr))
    # one global grid (multiples of hop from sample 0) and a 2 x min-sep margin, so a windowed query sees the same
    # peaks, and the same min-sep winners, as the whole-signal analysis
    lo = max(0, (max(i0, 0) - 2 * sep) // hop * hop)
    hi = min(len(mono), min(i1, len(mono)) + 2 * sep)
    idx = np.arange(lo, hi + hop, hop)
    if len(idx) < 3:
        return np.zeros(0), np.zeros(0)
    r = _ratio_db(mono, idx, w, floor)
    k = np.where((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]) & (r[1:-1] >= min_db))[0] + 1   # interior maxima only
    kept: list[int] = []
    for j in sorted(k.tolist(), key=lambda j: (-float(r[j]), int(idx[j]))):      # strongest first, deterministic
        if all(abs(int(idx[j]) - int(idx[q])) >= sep for q in kept):
            kept.append(j)
    kept = sorted((j for j in kept if i0 <= int(idx[j]) < i1), key=lambda j: int(idx[j]))
    t = np.asarray([_refine_transient(mono, sr, int(idx[j]), w) / sr for j in kept], dtype=np.float64)
    return t, np.asarray([float(r[j]) for j in kept], dtype=np.float64)


def detect_transients(y, sr: int, min_db: float = TRANSIENT_MIN_DB, floor: Optional[float] = None):
    """All measurable transients of a whole signal: (times_s, rise_db)."""
    mono = to_mono(y)
    return _transients(mono, sr, 0, len(mono), max(1, sr // 2000), min_db,
                       energy_floor(mono) if floor is None else floor)


def transients_near(y, sr: int, t_s: float, search_ms: float, min_db: float = TRANSIENT_MIN_DB,
                    floor: Optional[float] = None):
    """Transients within +/-search_ms of t_s: list of (time_s, rise_db). Window edges cannot produce a result (only
    interior maxima of the ratio curve count), so nothing is ever pinned to t_s - search_ms."""
    mono = to_mono(y)
    fl = energy_floor(mono) if floor is None else floor
    i0 = int(np.floor((t_s - search_ms / 1000.0) * sr))
    i1 = int(np.ceil((t_s + search_ms / 1000.0) * sr)) + 1
    t, d = _transients(mono, sr, i0, i1, max(1, sr // 2000), min_db, fl)
    return [(float(a), float(b)) for a, b in zip(t, d) if abs(a - t_s) <= search_ms / 1000.0 + 1e-9]


def refine_onset(y: np.ndarray, sr: int, t_s: float, window_ms: float = 40.0):
    """Time (s) where the 1 ms smoothed |y| first reaches 50 % of its local maximum around t_s; None if silent.

    LEGACY click refinement. Not an onset detector on sustained music (returns ~t_s - window_ms there, see module
    docstring); the sync report measures with `transients_near` instead.
    """
    n = len(y)
    i0 = max(0, int(round((t_s - window_ms / 1000.0) * sr)))
    i1 = min(n, int(round((t_s + window_ms / 1000.0) * sr)))
    if i1 - i0 < 4:
        return None
    env = uniform_filter1d(np.abs(y[i0:i1]), size=max(1, sr // 1000), mode="nearest")
    peak = float(env.max())
    if peak < 1e-5:
        return None
    idx = int(np.argmax(env >= 0.5 * peak))
    return (i0 + idx) / sr


def analyze_music(y, sr: int, start_bpm: float | None = None) -> MusicAnalysis:
    mono = to_mono(y)
    dur = len(mono) / sr
    if len(mono) < sr // 4 or float(np.max(np.abs(mono))) < 1e-6:
        return MusicAnalysis(sr, dur, 0.0, np.zeros(0), np.zeros(0), np.zeros(0), 0.0, True, ["silent_or_too_short"])
    ya = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=ANALYSIS_SR) if sr != ANALYSIS_SR \
        else mono.astype(np.float32)
    env = librosa.onset.onset_strength(y=ya, sr=ANALYSIS_SR, hop_length=HOP)
    # anchors are MEASURABLE transients (same definition the report measures the render with), not spectral-flux
    # peaks: a cut placed on a timbre change with no energy rise cannot be verified on the output (B017/B018).
    on_t, on_db = detect_transients(mono, sr, min_db=ANCHOR_MIN_DB)
    onsets = np.round(on_t, 6)
    tempo, bf = librosa.beat.beat_track(onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP,
                                        start_bpm=float(start_bpm or 120.0), trim=False)
    beats = librosa.frames_to_time(bf, sr=ANALYSIS_SR, hop_length=HOP)
    snapped: dict[float, bool] = {}
    for b in beats:
        if len(onsets):
            j = int(np.argmin(np.abs(onsets - b)))
            if abs(onsets[j] - b) <= BEAT_BACK_S:
                snapped[float(onsets[j])] = True
                continue
        snapped.setdefault(round(float(b), 6), False)
    beats = np.asarray(sorted(snapped), dtype=np.float64)
    beats_backed = np.asarray([snapped[float(b)] for b in beats], dtype=bool)
    backed = int(beats_backed.sum())
    notes = []
    if len(beats) >= 3:
        ibi = np.diff(beats)
        bpm = 60.0 / float(np.median(ibi))
        reg = max(0.0, 1.0 - float(np.std(ibi) / max(np.mean(ibi), 1e-9)) * 4.0)
        conf = float(np.clip(reg * backed / max(len(beats), 1), 0.0, 1.0))
    else:
        bpm = float(np.atleast_1d(tempo)[0])
        conf = 0.0
        notes.append("too_few_beats")
    # downbeat ESTIMATE: phase of every 4th beat with the most transient-backed beats, ties by onset strength
    down = np.zeros(0)
    if len(beats) >= 4:
        fr = np.clip(librosa.time_to_frames(beats, sr=ANALYSIS_SR, hop_length=HOP), 0, len(env) - 1)
        scores = [(int(beats_backed[p::4].sum()), float(env[fr[p::4]].sum())) for p in range(4)]
        down = beats[max(range(4), key=lambda p: (scores[p], -p))::4]
    return MusicAnalysis(sr, dur, bpm, beats, onsets, down, conf, True, notes, beats_backed, on_db)
