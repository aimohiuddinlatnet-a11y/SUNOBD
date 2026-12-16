"""Equal-power and beat-aligned crossfades for joining generated segments of a long cue.

Equal-power (cos/sin) keeps perceived loudness for UNCORRELATED material (two different takes). Discontinuity is
measured by `discontinuity_ratio`: the largest sample-to-sample step in a window around the join divided by the largest
step elsewhere in the signal. A click gives a ratio far above 1; the documented pass threshold is
MAX_DISCONTINUITY_RATIO = 2.0. FIXTURE: tested on synthetic tones only.
"""
from __future__ import annotations

import numpy as np

from . import as_channels

MAX_DISCONTINUITY_RATIO = 2.0
MIN_FADE_MS, MAX_FADE_MS = 80.0, 1500.0


def equal_power_crossfade(a, b, n: int) -> np.ndarray:
    """Overlap the last n samples of a with the first n of b. Output length = len(a) + len(b) - n."""
    a, b = as_channels(a), as_channels(b)
    n = int(min(max(n, 0), a.shape[1], b.shape[1]))
    if n == 0:
        return np.concatenate([a, b], axis=1)
    t = np.linspace(0.0, np.pi / 2, n)
    mid = a[:, -n:] * np.cos(t) + b[:, :n] * np.sin(t)
    return np.concatenate([a[:, :-n], mid, b[:, n:]], axis=1)


def clamp_fade_s(beats: float, beat_period_s: float) -> float:
    return float(min(max(beats * beat_period_s, MIN_FADE_MS / 1000), MAX_FADE_MS / 1000))


def beat_aligned_crossfade(a, b, a_beats_s, b_beats_s, sr: int, beats: float = 1.0):
    """Join b after a so that b's first beat lands on one of a's beats, fading over `beats` beats (80..1500 ms).

    a is kept at unity gain up to the join beat; b's pick-up before its first beat is muted (documented loss).
    Returns (audio, meta). Falls back to a plain equal-power fade at the end of a when there are no beats.
    """
    a, b = as_channels(a), as_channels(b)
    a_beats = np.asarray(a_beats_s, dtype=np.float64)
    b_beats = np.asarray(b_beats_s, dtype=np.float64)
    period = float(np.median(np.diff(a_beats))) if len(a_beats) >= 2 else 0.5
    L = int(round(clamp_fade_s(beats, period) * sr))
    na = a.shape[1]
    ok = len(a_beats) >= 1 and len(b_beats) >= 1
    cand = [x for x in a_beats if int(round(x * sr)) + L <= na] if ok else []
    if not cand:
        n = min(L, na, b.shape[1])
        return equal_power_crossfade(a, b, n), {"aligned": False, "join_s": (na - n) / sr, "fade_ms": n / sr * 1000}
    join = int(round(float(cand[-1]) * sr))
    b0 = int(round(float(b_beats[0]) * sr))
    b_start = join - b0
    if b_start < 0:
        b = b[:, -b_start:]
        b0 += b_start
        b_start = 0
    total = b_start + b.shape[1]
    out = np.zeros((a.shape[0], max(total, join + L)))
    out[:, :join + L] += a[:, :join + L] * np.concatenate([np.ones(join), np.cos(np.linspace(0, np.pi / 2, L))])
    gb = np.zeros(b.shape[1])
    s0 = max(join - b_start, 0)
    gb[s0:s0 + L] = np.sin(np.linspace(0, np.pi / 2, L))[:max(0, b.shape[1] - s0)]
    gb[s0 + L:] = 1.0
    out[:, b_start:b_start + b.shape[1]] += b * gb
    return out[:, :total], {"aligned": True, "join_s": join / sr, "fade_ms": L / sr * 1000, "beat_period_s": period}


def discontinuity_ratio(y, center_s: float, sr: int, half_window_ms: float = 20.0) -> float:
    """max |dx| within +/-half_window of the join / max |dx| everywhere else (mono mix)."""
    x = as_channels(y).mean(axis=0)
    d = np.abs(np.diff(x))
    c = int(round(center_s * sr))
    w = int(round(half_window_ms / 1000 * sr))
    lo, hi = max(c - w, 0), min(c + w, len(d))
    inside = float(d[lo:hi].max()) if hi > lo else 0.0
    outside = np.concatenate([d[:lo], d[hi:]])
    ref = float(outside.max()) if len(outside) else 0.0
    return inside / ref if ref > 1e-12 else (0.0 if inside < 1e-12 else float("inf"))
