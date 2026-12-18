"""Remaster subtle / normal / high (REM-012): a deterministic DSP mastering chain on CPU. LABELLED DSP, not generative.

Chain: high-pass 25 Hz -> tone EQ (shelves / bell, per preset) -> 3-band compressor (Linkwitz-Riley 4th order split at
200 Hz / 3 kHz) -> loudness normalisation to the preset's integrated-LUFS target -> true-ish peak limiter (look-ahead,
sample-peak ceiling). No model, no network. A generative remaster pass would be a separate, separately-labelled option;
none is implemented, and the result says so (`generative: false`).

`loudness_matched_original` is the source gain-adjusted to the remaster's integrated loudness so an A/B comparison is
level-fair (within 0.5 LU is the acceptance criterion; the measured difference is returned).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import remix_metrics as rm

PRESETS: dict[str, dict[str, Any]] = {
    "subtle": {"target_lufs": -14.0, "ceiling_db": -1.0, "eq": [("lowshelf", 100, 0.7, 0.8), ("highshelf", 9000, 0.7, 0.8)],
               "comp": {"ratio": [1.3, 1.4, 1.3], "thr_db": [-24, -26, -26], "attack_ms": 20, "release_ms": 200}},
    "normal": {"target_lufs": -12.0, "ceiling_db": -1.0, "eq": [("lowshelf", 100, 0.7, 1.5), ("peak", 3000, 1.0, 1.0), ("highshelf", 9000, 0.7, 1.8)],
               "comp": {"ratio": [1.8, 2.0, 1.8], "thr_db": [-24, -26, -26], "attack_ms": 15, "release_ms": 160}},
    "high": {"target_lufs": -9.5, "ceiling_db": -1.0, "eq": [("lowshelf", 100, 0.7, 2.5), ("peak", 3000, 1.0, 1.5), ("highshelf", 9000, 0.7, 3.0)],
             "comp": {"ratio": [2.6, 3.0, 2.6], "thr_db": [-26, -28, -28], "attack_ms": 10, "release_ms": 120}},
}


def _biquad(kind: str, f0: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    """RBJ cookbook biquad as one SOS row."""
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * a_, -2 * cw, 1 - alpha * a_]
        a = [1 + alpha / a_, -2 * cw, 1 - alpha / a_]
    elif kind == "lowshelf":
        s = 2 * math.sqrt(a_) * alpha
        b = [a_ * ((a_ + 1) - (a_ - 1) * cw + s), 2 * a_ * ((a_ - 1) - (a_ + 1) * cw), a_ * ((a_ + 1) - (a_ - 1) * cw - s)]
        a = [(a_ + 1) + (a_ - 1) * cw + s, -2 * ((a_ - 1) + (a_ + 1) * cw), (a_ + 1) + (a_ - 1) * cw - s]
    elif kind == "highshelf":
        s = 2 * math.sqrt(a_) * alpha
        b = [a_ * ((a_ + 1) + (a_ - 1) * cw + s), -2 * a_ * ((a_ - 1) + (a_ + 1) * cw), a_ * ((a_ + 1) + (a_ - 1) * cw - s)]
        a = [(a_ + 1) - (a_ - 1) * cw + s, 2 * ((a_ - 1) - (a_ + 1) * cw), (a_ + 1) - (a_ - 1) * cw - s]
    else:
        raise ValueError(kind)
    return np.array([b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]])


def _eq(y: np.ndarray, spec: list, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    out = sosfilt(butter(2, 25, "highpass", fs=sr, output="sos"), y, axis=1)
    if spec:
        sos = np.vstack([_biquad(k, f, q, g, sr) for k, f, q, g in spec])
        out = sosfilt(sos, out, axis=1)
    return out


def _env_follow(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    from scipy.signal import lfilter

    # one-pole smoothing of |x|; release pole applied as the slower smoother, attack as the faster, via max-hold blend
    a = math.exp(-1.0 / (attack_ms * 1e-3 * sr))
    r = math.exp(-1.0 / (release_ms * 1e-3 * sr))
    ax = np.abs(x)
    fast = lfilter([1 - a], [1, -a], ax)
    slow = lfilter([1 - r], [1, -r], ax)
    return np.maximum(fast, slow)


def _compress_band(band: np.ndarray, sr: int, ratio: float, thr_db: float, attack_ms: float, release_ms: float) -> np.ndarray:
    link = np.max(np.abs(band), axis=0)  # stereo-linked detector
    env = _env_follow(link, sr, attack_ms, release_ms)
    lvl = 20 * np.log10(np.maximum(env, 1e-9))
    over = np.maximum(lvl - thr_db, 0.0)
    gain_db = -over * (1 - 1 / ratio)
    return band * (10 ** (gain_db / 20)).astype(np.float32)


def _multiband(y: np.ndarray, sr: int, comp: dict) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    lo = sosfiltfilt(butter(2, 200, "lowpass", fs=sr, output="sos"), y, axis=1)  # zero-phase LR4 (2nd-order squared)
    hi_rest = y - lo
    mid = sosfiltfilt(butter(2, 3000, "lowpass", fs=sr, output="sos"), hi_rest, axis=1)
    hi = hi_rest - mid
    bands = [lo, mid, hi]
    out = np.zeros_like(y)
    for b, ratio, thr in zip(bands, comp["ratio"], comp["thr_db"]):
        out += _compress_band(b.astype(np.float32), sr, ratio, thr, comp["attack_ms"], comp["release_ms"])
    return out


def _limit(y: np.ndarray, sr: int, ceiling_db: float, lookahead_ms: float = 3.0, release_ms: float = 80.0) -> np.ndarray:
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    ceil = 10 ** (ceiling_db / 20)
    peak = np.max(np.abs(y), axis=0)
    la = max(1, int(lookahead_ms * 1e-3 * sr))
    need = np.minimum(1.0, ceil / np.maximum(peak, 1e-9))
    # the gain at sample i must not exceed what any sample in the next `la` needs: running min over a look-ahead window
    held = -maximum_filter1d(-need, size=2 * la + 1, origin=-la)
    smooth = uniform_filter1d(held, size=la + 1)
    rel = max(1, int(release_ms * 1e-3 * sr))
    g = np.minimum(uniform_filter1d(held, size=rel, mode="nearest") if rel > la else smooth, 1.0)
    g = np.minimum(g, smooth)
    out = y * g.astype(np.float32)
    return np.clip(out, -ceil, ceil)  # final safety: sample peak never above the ceiling


def remaster(y: np.ndarray, sr: int, preset: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Returns (remastered, report). Report carries before/after loudness, the preset, and honesty labels."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset '{preset}' (subtle / normal / high)")
    import pyloudnorm as pyln

    spec = PRESETS[preset]
    y = rm.to_stereo(y).astype(np.float32)
    before = rm.loudness(y, sr)
    x = _eq(y, spec["eq"], sr).astype(np.float32)
    x = _multiband(x, sr, spec["comp"]).astype(np.float32)
    # loudness: one-shot gain to the target, then limit, then one trim pass so the limiter's loss is made up
    meter = pyln.Meter(sr)
    for _ in range(3):
        cur = meter.integrated_loudness(x.T.astype(np.float64))
        if not math.isfinite(cur):
            break
        gain = 10 ** ((spec["target_lufs"] - cur) / 20)
        x = _limit((x * gain).astype(np.float32), sr, spec["ceiling_db"])
        if abs(meter.integrated_loudness(x.T.astype(np.float64)) - spec["target_lufs"]) < 0.3:
            break
    after = rm.loudness(x, sr)
    lufs_match = None
    matched = None
    if before["lufs"] is not None and after["lufs"] is not None:
        diff = after["lufs"] - before["lufs"]
        matched = (y * 10 ** (diff / 20)).astype(np.float32)
        # the level-matched original may exceed full scale; scale both is not allowed (that would change A/B), so report it
        lufs_match = round(rm.loudness(matched, sr)["lufs"] - after["lufs"], 2)
    report = {"preset": preset, "kind": "dsp", "generative": False,
              "label": "DSP mastering chain (EQ, 3-band compressor, loudness normalisation, peak limiter); not a generative pass",
              "target_lufs": spec["target_lufs"], "ceiling_db": spec["ceiling_db"], "before": before, "after": after,
              "delta_lufs": round(after["lufs"] - before["lufs"], 2) if before["lufs"] is not None and after["lufs"] is not None else None,
              "ab_level_match_error_lu": lufs_match}
    report["_matched"] = matched
    return x, report
