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


CUE_IN_RAMP_MS = 5.0


def crossfade_at(a, b, start_s: float, sr: int, n: int):
    """Cue-start join: b's first sample sits at exactly `start_s` of a's timeline and b plays at UNITY from there
    (after a 5 ms anti-click ramp), so the incoming cue's first hit - usually the cut that starts the cue - stays
    audible; a fades out (cos) over the next n samples underneath it. Not equal-power on purpose: an equal-power fade
    starting at the cue start would attenuate b's first transient by ~10 dB. A take shorter than start_s is padded
    with silence (meta['gap_s'], reported as MUSIC_GAP). Output length = start + len(b); peaks are limited later."""
    a, b = as_channels(a), as_channels(b)
    st = max(int(round(start_s * sr)), 0)
    gap = max(0, st - a.shape[1])
    if gap:
        a = np.concatenate([a, np.zeros((a.shape[0], gap))], axis=1)
    n = int(min(max(n, 0), a.shape[1] - st))
    out = np.zeros((a.shape[0], st + b.shape[1]))
    out[:, :st] = a[:, :st]
    m = min(n, out.shape[1] - st)
    out[:, st:st + m] += a[:, st:st + m] * np.cos(np.linspace(0.0, np.pi / 2, n))[:m]
    r = min(int(round(CUE_IN_RAMP_MS / 1000 * sr)), b.shape[1])
    g = np.ones(b.shape[1])
    g[:r] = np.sin(np.linspace(0.0, np.pi / 2, r)) ** 2
    out[:, st:] += b * g
    return out, {"aligned": False, "join_s": st / sr, "fade_ms": n / sr * 1000, "gap_s": gap / sr}


def beat_aligned_crossfade(a, b, a_beats_s, b_beats_s, sr: int, beats: float = 1.0, start_s=None):
    """Join b after a so that b's first beat lands on one of a's beats, fading over `beats` beats (80..1500 ms) CENTRED
    on that beat (the fade runs from beat - L/2 to beat + L/2; `meta["join_s"]` is the fade START, `meta["beat_s"]` the
    centre beat). L is shortened symmetrically (never below 80 ms) when a or b has too little audio on one side of the
    beat; if even 80 ms does not fit it falls back to a fade that starts on the beat (`meta["centred"]` False).

    a is kept at unity gain up to the fade start; b's pick-up before the fade is muted (documented loss).
    `start_s` (the cue start on a's timeline): when given, the join beat is the one of a that puts b's start nearest
    to it (within one beat period); otherwise the last beat of a that leaves room for the fade (legacy behaviour,
    which ignores cue boundaries: a take generated with a 4 s tail pad then starts the next cue ~4 s late, B018).
    Returns (audio, meta). Falls back to a plain equal-power fade when there are no usable beats.
    """
    a, b = as_channels(a), as_channels(b)
    a_beats = np.asarray(a_beats_s, dtype=np.float64)
    b_beats = np.asarray(b_beats_s, dtype=np.float64)
    period = float(np.median(np.diff(a_beats))) if len(a_beats) >= 2 else 0.5
    L = int(round(clamp_fade_s(beats, period) * sr))
    na = a.shape[1]
    ok = len(a_beats) >= 1 and len(b_beats) >= 1
    half_want = L // 2
    cand = [x for x in a_beats if int(round(x * sr)) + half_want <= na] if ok else []
    if start_s is not None and cand:
        want = float(start_s) + float(b_beats[0])
        cand = [x for x in cand if abs(x - want) <= period]
        cand = [min(cand, key=lambda x: (abs(x - want), x))] if cand else []
        if not cand:
            return crossfade_at(a, b, float(start_s), sr, min(L, int(0.25 * sr)))
    if not cand:
        if start_s is not None:
            return crossfade_at(a, b, float(start_s), sr, min(L, int(0.25 * sr)))
        n = min(L, na, b.shape[1])
        return equal_power_crossfade(a, b, n), {"aligned": False, "join_s": (na - n) / sr, "fade_ms": n / sr * 1000}
    join = int(round(float(cand[-1]) * sr))
    b0 = int(round(float(b_beats[0]) * sr))
    half = min(half_want, join, na - join, b0 if b0 > 0 else half_want)
    if 2 * half >= int(round(MIN_FADE_MS / 1000 * sr)):
        Lc = 2 * half
        b_start = join - b0
        if b_start < 0:
            b = b[:, -b_start:]
            b0 += b_start
            b_start = 0
        total = b_start + b.shape[1]
        f0 = join - half
        out = np.zeros((a.shape[0], max(total, join + half)))
        out[:, :join + half] += a[:, :join + half] * np.concatenate([np.ones(f0), np.cos(np.linspace(0, np.pi / 2, Lc))])
        gb = np.zeros(b.shape[1])
        s0 = max(b0 - half, 0)
        gb[s0:s0 + Lc] = np.sin(np.linspace(0, np.pi / 2, Lc))[:max(0, b.shape[1] - s0)]
        gb[s0 + Lc:] = 1.0
        out[:, b_start:b_start + b.shape[1]] += b * gb
        return out[:, :total], {"aligned": True, "centred": True, "join_s": f0 / sr, "beat_s": join / sr,
                                "fade_ms": Lc / sr * 1000, "beat_period_s": period}
    L = int(round(clamp_fade_s(beats, period) * sr))
    if join + L > na:
        L = na - join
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
    return out[:, :total], {"aligned": True, "centred": False, "join_s": join / sr, "beat_s": join / sr,
                            "fade_ms": L / sr * 1000, "beat_period_s": period}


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
