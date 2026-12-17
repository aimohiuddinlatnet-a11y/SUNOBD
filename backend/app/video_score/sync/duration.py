"""Force the EXACT output length and report frame-accurate duration.

target_samples = round(video_duration_s * sample_rate). Pad/trim is inaudible by construction: when longer, the cut is
made inside the tail and, if the signal there is not already ~0 (> 1e-4), the final `tail_fade_ms` (default 8 ms) is
faded to 0; when shorter, the signal is faded out over its last 8 ms (if not already ~0) and zero-padded. Typical
inputs (after ending.py) end in exact silence, so nothing audible changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import as_channels


def target_samples(duration_s: float, sr: int) -> int:
    return int(round(duration_s * sr))


def parse_fps(fps) -> Fraction:
    if isinstance(fps, str):
        if "/" in fps:
            a, b = fps.split("/")
            return Fraction(int(a), int(b))
        return Fraction(fps).limit_denominator(1001)
    return Fraction(fps).limit_denominator(1001)


def frame_count(duration_s: float, fps) -> int:
    return int(round(duration_s * float(parse_fps(fps))))


@dataclass
class DurationInfo:
    target_samples: int
    input_samples: int
    output_samples: int
    error_samples: int
    action: str            # exact | trimmed | padded
    fps: str
    frames: int
    frame_duration_ms: float
    audio_vs_frames_ms: float

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def force_exact_length(y, sr: int, duration_s: float, fps="25/1", tail_fade_ms: float = 8.0):
    y = as_channels(y)
    tgt = target_samples(duration_s, sr)
    n = y.shape[1]
    action = "exact"
    out = y
    if n != tgt:
        action = "trimmed" if n > tgt else "padded"
        keep = min(n, tgt)
        out = np.zeros((y.shape[0], tgt))
        out[:, :keep] = y[:, :keep]
        if keep > 0 and float(np.abs(out[:, keep - 1]).max()) > 1e-4:
            f = min(int(round(tail_fade_ms / 1000 * sr)), keep)
            out[:, keep - f:keep] *= np.cos(np.linspace(0, np.pi / 2, f))
            out[:, keep - 1] = 0.0
    fr = parse_fps(fps)
    frames = frame_count(duration_s, fr)
    fdur = float(1000 / fr)
    info = DurationInfo(tgt, n, out.shape[1], out.shape[1] - tgt, action, f"{fr.numerator}/{fr.denominator}", frames,
                        fdur, out.shape[1] / sr * 1000 - frames * fdur)
    return out, info
