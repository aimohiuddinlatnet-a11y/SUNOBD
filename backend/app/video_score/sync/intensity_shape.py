"""Apply an editable 0..1 intensity curve as gentle gain + brightness automation, with a crescendo toward the climax.

Gain: (curve - 0.5) * 2 * max_db  (default +/-4 dB), smoothed over ~1 s. Brightness: the band above 3 kHz is scaled
0.6..1.0 with the curve (a gentle tilt, not a hard filter). Crescendo: +climax_db raised-cosine ramp over `build_s`
before the climax marker, HELD for `hold_s` (1.2 s) from the marker so the loudest second starts at the climax, then
released over 2 s. The total gain (curve + crescendo) never exceeds +/-max_db (default 4 dB). A look-ahead peak limiter guarantees |y| <= ceiling (no clipping).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import as_channels

CTRL_HZ = 100


def limit_peaks(y, sr: int, ceiling: float = 0.98, window_ms: float = 10.0) -> np.ndarray:
    """Smooth look-ahead gain reduction; guarantees max|y| <= ceiling (see proof in module notes: min over the
    window then a box average no wider than the window can only lower the gain at every sample)."""
    y = as_channels(y)
    w = max(3, int(round(window_ms / 1000 * sr)) | 1)
    a = maximum_filter1d(np.abs(y).max(axis=0), size=2 * w + 1, mode="nearest")
    g = np.minimum(1.0, ceiling / np.maximum(a, 1e-12))
    g = uniform_filter1d(g, size=w, mode="nearest")
    out = y * g
    np.clip(out, -ceiling, ceiling, out=out)  # belt and braces against float rounding
    return out


def gain_envelope_db(n: int, sr: int, values, hz: int, *, max_db: float = 4.0, smooth_s: float = 1.0,
                     climax_s=None, build_s: float = 4.0, climax_db: float = 2.0, release_s: float = 2.0, hold_s: float = 1.2):
    t = np.arange(int(np.ceil(n / sr * CTRL_HZ)) + 1) / CTRL_HZ
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        c = np.full_like(t, 0.5)
    else:
        c = np.interp(t, np.arange(len(v)) / hz, np.clip(v, 0.0, 1.0))
    db = (c - 0.5) * 2.0 * max_db
    db = uniform_filter1d(db, size=max(1, int(smooth_s * CTRL_HZ)), mode="nearest")
    if climax_s is not None:
        u = np.clip((t - (climax_s - build_s)) / max(build_s, 1e-6), 0.0, 1.0)
        ramp = 0.5 - 0.5 * np.cos(np.pi * u)
        rel = np.clip((t - climax_s - hold_s) / max(release_s, 1e-6), 0.0, 1.0)
        ramp = np.where(t > climax_s + hold_s, 0.5 + 0.5 * np.cos(np.pi * rel), ramp)
        ramp = np.where((t > climax_s) & (t <= climax_s + hold_s), 1.0, ramp)
        db = np.clip(db + climax_db * ramp, -max_db, max_db)
    return t, db, c


def apply_intensity(y, sr: int, values, hz: int = 10, *, max_db: float = 4.0, climax_s=None, build_s: float = 4.0,
                    climax_db: float = 2.0, brightness: bool = True, ceiling: float = 0.98):
    y = as_channels(y)
    n = y.shape[1]
    t, db, c = gain_envelope_db(n, sr, values, hz, max_db=max_db, climax_s=climax_s, build_s=build_s,
                                climax_db=climax_db)
    ts = np.arange(n) / sr
    gain = 10.0 ** (np.interp(ts, t, db) / 20.0)
    if brightness and n > 64:
        sos = butter(2, 3000.0 / (sr / 2), btype="low", output="sos")
        lp = sosfiltfilt(sos, y, axis=1)
        tilt = np.interp(ts, t, 0.6 + 0.4 * c)
        y = lp + (y - lp) * tilt
    out = limit_peaks(y * gain, sr, ceiling)
    info = {"max_gain_db": float(db.max()), "min_gain_db": float(db.min()), "climax_s": climax_s,
            "peak": float(np.abs(out).max())}
    return out, info
