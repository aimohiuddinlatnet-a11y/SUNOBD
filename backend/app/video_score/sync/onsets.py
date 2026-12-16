"""Onset and beat detection (librosa, mono analysis copy at 22.05 kHz) with sample-accurate refinement.

FIXTURE NOTE: tested on synthetic click tracks only; results on real AI music are reported, not asserted.
Downbeats are an ESTIMATE (every 4th beat at the best-scoring phase) and are always flagged `downbeats_estimated`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from . import to_mono

ANALYSIS_SR = 22050
HOP = 256


@dataclass(eq=False)
class MusicAnalysis:
    sr: int
    duration_s: float
    bpm: float
    beats_s: np.ndarray
    onsets_s: np.ndarray
    downbeats_s: np.ndarray
    beat_confidence: float          # 0..1: IBI regularity x fraction of beats backed by an onset
    downbeats_estimated: bool = True
    notes: list = field(default_factory=list)

    @property
    def beat_period_s(self) -> float:
        return 60.0 / self.bpm if self.bpm > 0 else 0.5

    def to_dict(self) -> dict:
        return {"sr": self.sr, "duration_s": round(self.duration_s, 6), "bpm": round(self.bpm, 4),
                "beats_s": [round(float(x), 6) for x in self.beats_s],
                "onsets_s": [round(float(x), 6) for x in self.onsets_s],
                "downbeats_s": [round(float(x), 6) for x in self.downbeats_s],
                "beat_confidence": round(self.beat_confidence, 4),
                "downbeats_estimated": self.downbeats_estimated, "notes": list(self.notes)}


def refine_onset(y: np.ndarray, sr: int, t_s: float, window_ms: float = 40.0):
    """Time (s) where the 1 ms smoothed |y| first reaches 50 % of its local maximum around t_s; None if silent.

    The same detector is used on analysis and on the rendered file, so plan and measurement share one definition.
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
    on = librosa.onset.onset_detect(onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP, backtrack=False, units="time")
    onsets = []
    for t in on:
        r = refine_onset(mono, sr, float(t), 40.0)
        if r is not None:
            onsets.append(r)
    onsets = np.unique(np.round(np.asarray(onsets, dtype=np.float64), 6))
    tempo, bf = librosa.beat.beat_track(onset_envelope=env, sr=ANALYSIS_SR, hop_length=HOP,
                                        start_bpm=float(start_bpm or 120.0), trim=False)
    beats = librosa.frames_to_time(bf, sr=ANALYSIS_SR, hop_length=HOP)
    snapped, backed = [], 0
    for b in beats:
        if len(onsets):
            j = int(np.argmin(np.abs(onsets - b)))
            if abs(onsets[j] - b) <= 0.05:
                snapped.append(float(onsets[j]))
                backed += 1
                continue
        snapped.append(float(b))
    beats = np.unique(np.asarray(snapped, dtype=np.float64))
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
    # downbeat ESTIMATE: best-scoring phase of every 4th beat by onset strength
    down = np.zeros(0)
    if len(beats) >= 4:
        fr = np.clip(librosa.time_to_frames(beats, sr=ANALYSIS_SR, hop_length=HOP), 0, len(env) - 1)
        scores = [float(env[fr[p::4]].sum()) for p in range(4)]
        down = beats[int(np.argmax(scores))::4]
    return MusicAnalysis(sr, dur, bpm, beats, onsets, down, conf, True, notes)
