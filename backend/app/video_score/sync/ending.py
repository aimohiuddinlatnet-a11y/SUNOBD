"""Precise endings. The output never exceeds `total_samples` and ends exactly at the video end.

hard_stop : full level until the marker, last 5..20 ms (default 10) fade to 0 at the marker, silence after.
ring_out  : full level until the marker, then a raised-cosine decay over min(ring_out_s, remaining) reaching exactly 0
            at its last sample; when the marker is within ring_out_s of the end the decay lands exactly on the last sample.
fade      : equal-power fade of fade_s (default 2 s) whose last sample is exactly 0 at the video end.
Default marker: user marker; hard_stop -> video end; otherwise the last cut, else video end minus 2 s.
"""
from __future__ import annotations

import numpy as np

from . import as_channels


def resolve_end_marker(duration_s: float, *, user_end_s=None, last_cut_s=None, style: str = "fade") -> float:
    if user_end_s is not None:
        m = float(user_end_s)
    elif style == "hard_stop":
        m = duration_s
    elif last_cut_s is not None:
        m = float(last_cut_s)
    else:
        m = duration_s - 2.0
    return float(min(max(m, 0.0), duration_s))


def apply_ending(y, sr: int, total_samples: int, marker_s: float, style: str = "fade", *, ring_out_s: float = 1.5,
                 fade_s: float = 2.0, hard_fade_ms: float = 10.0):
    y = as_channels(y)
    out = np.zeros((y.shape[0], total_samples))
    k = min(y.shape[1], total_samples)
    out[:, :k] = y[:, :k]
    m = int(min(max(round(marker_s * sr), 0), total_samples))
    if style == "hard_stop":
        f = int(round(min(max(hard_fade_ms, 5.0), 20.0) / 1000 * sr))
        f = min(f, m)
        if f > 1:
            out[:, m - f:m] *= np.cos(np.linspace(0, np.pi / 2, f))[None, :] ** 1
            out[:, m - 1] = 0.0
        out[:, m:] = 0.0
        info = {"style": style, "marker_s": m / sr, "decay_start_s": (m - f) / sr}
    elif style == "ring_out":
        L = min(int(round(ring_out_s * sr)), total_samples - m)
        if L > 1:
            env = 0.5 * (1.0 + np.cos(np.pi * np.arange(L) / (L - 1)))
            env[-1] = 0.0
            out[:, m:m + L] *= env
        elif L == 1:
            out[:, m] = 0.0
        out[:, m + max(L, 0):] = 0.0
        info = {"style": style, "marker_s": m / sr, "decay_start_s": m / sr, "decay_s": max(L, 0) / sr}
    else:
        L = min(int(round(fade_s * sr)), total_samples)
        if L > 1:
            env = np.cos(np.linspace(0, np.pi / 2, L))
            env[-1] = 0.0
            out[:, total_samples - L:] *= env
        info = {"style": "fade", "marker_s": m / sr, "decay_start_s": (total_samples - L) / sr, "decay_s": L / sr}
    return out, info
