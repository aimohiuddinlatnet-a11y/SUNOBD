"""Dialogue-aware ducking, numpy implementation (deterministic, testable).

Envelope in dB at 1 kHz control rate: target = -depth_db inside any dialogue region, 0 outside; the target is shifted
`lookahead_ms` EARLIER so the music is already down when speech starts; the gain then slews linearly in dB (attack_ms
for the full depth going down, release_ms going up). Hence the depth is reached exactly after attack_ms when the
region is long enough (>= attack_ms + lookahead); shorter regions reach a partial depth (documented). The dialogue
track itself is never touched (music bus only).

Equivalent FFmpeg graph (description only, not used here): the dialogue as sidechain input,
  [music][dialogue]sidechaincompress=threshold=0.02:ratio=20:attack=80:release=400:makeup=1[ducked]
(a compressor approximates this; the numpy envelope above is exact and reproducible).
"""
from __future__ import annotations

import numpy as np

from . import as_channels

CTRL_HZ = 1000


def merge_regions(regions, pad_s: float = 0.0):
    rs = sorted((float(a) - pad_s, float(b) + pad_s) for a, b in regions if b > a)
    out = []
    for a, b in rs:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def duck_envelope_db(n: int, sr: int, regions, *, depth_db: float = 9.0, attack_ms: float = 80.0,
                     release_ms: float = 400.0, lookahead_ms: float = 120.0) -> np.ndarray:
    """Per-control-sample gain in dB (<= 0), length ceil(n/sr*1000)+1."""
    nc = int(np.ceil(n / sr * CTRL_HZ)) + 1
    tgt = np.zeros(nc)
    la = int(round(lookahead_ms * CTRL_HZ / 1000))
    for a, b in merge_regions(regions):
        i0 = max(0, int(round(a * CTRL_HZ)) - la)
        i1 = min(nc, int(round(b * CTRL_HZ)))
        if i1 > i0:
            tgt[i0:i1] = -abs(depth_db)
    down = abs(depth_db) / max(attack_ms, 1.0)     # dB per ms
    up = abs(depth_db) / max(release_ms, 1.0)
    out = np.empty(nc)
    g = 0.0
    for i in range(nc):
        t = tgt[i]
        if t < g:
            g = max(t, g - down)
        elif t > g:
            g = min(t, g + up)
        out[i] = g
    return out


def duck_gain(n: int, sr: int, regions, **kw) -> np.ndarray:
    env = duck_envelope_db(n, sr, regions, **kw)
    ts = np.arange(n) / sr
    return 10.0 ** (np.interp(ts, np.arange(len(env)) / CTRL_HZ, env) / 20.0)


def apply_ducking(music, sr: int, regions, **kw):
    """Returns (ducked (ch, n), gain (n,))."""
    m = as_channels(music)
    if not regions:
        return m.copy(), np.ones(m.shape[1])
    g = duck_gain(m.shape[1], sr, regions, **kw)
    return m * g, g


def sidechain_filter_description(depth_db: float = 9.0, attack_ms: int = 80, release_ms: int = 400) -> str:
    ratio = 20
    return (f"[music][dialogue]sidechaincompress=threshold=0.02:ratio={ratio}:attack={attack_ms}:"
            f"release={release_ms}:makeup=1[ducked]  ; target depth {depth_db} dB (approximate)")
