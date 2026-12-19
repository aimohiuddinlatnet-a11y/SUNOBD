"""Loudness matching at the joins of generated parts (defect D1a).

Two independently generated parts of one cue can differ by tens of dB at the join (real 5090 runs: -60.7 -> -30 dBFS
at 120 s, ~15 dB at 60 s). `match_join` measures the RMS of the last window of the earlier audio and the first window
of the later audio and returns a BOUNDED gain for the later part. The decision is a plain dict so callers can record it
in the take params / render plan. Silent windows (below FLOOR_DB) are never boosted: the step is reported, not hidden.
"""
from __future__ import annotations

import numpy as np

from . import as_channels

WINDOW_S = 2.0
MAX_GAIN_DB = 15.0           # bound: beyond this the residual step is recorded, not hidden
FLOOR_DB = -70.0             # a window below this is treated as silence: no gain computed
PEAK_CEILING = 0.98


def rms_db(x, sr: int, start: int, end: int) -> float:
    """RMS (dBFS, all channels pooled) of x[:, start:end]; -inf for an empty or all-zero window."""
    a = as_channels(x)
    seg = a[:, max(0, start):max(0, end)]
    if seg.size == 0:
        return float("-inf")
    r = float(np.sqrt(np.mean(np.square(seg.astype(np.float64)))))
    return 20.0 * np.log10(r) if r > 0 else float("-inf")


def match_join(prev, nxt, sr: int, prev_end: int, *, window_s: float = WINDOW_S, max_gain_db: float = MAX_GAIN_DB,
               floor_db: float = FLOOR_DB) -> dict:
    """Gain (dB, applied to `nxt`) that matches nxt's first window to prev's last window ending at sample `prev_end`.

    Returns {"tail_db", "head_db", "step_db", "gain_db", "residual_db", "applied", "reason"}; gain_db is 0 unless
    applied. `step_db` = head - tail BEFORE any gain; residual_db = step after the bounded gain."""
    w = max(1, int(round(window_s * sr)))
    tail = rms_db(prev, sr, prev_end - w, prev_end)
    head = rms_db(nxt, sr, 0, w)
    out = {"tail_db": _r(tail), "head_db": _r(head), "step_db": None, "gain_db": 0.0, "residual_db": None,
           "applied": False, "reason": ""}
    if not np.isfinite(tail) or not np.isfinite(head) or tail < floor_db or head < floor_db:
        out["reason"] = "silent window: level not matched"
        return out
    step = head - tail
    gain = float(np.clip(-step, -max_gain_db, max_gain_db))
    pk = float(np.max(np.abs(as_channels(nxt)))) if as_channels(nxt).size else 0.0
    if pk > 0 and pk * 10 ** (gain / 20) > PEAK_CEILING:
        gain = float(20 * np.log10(PEAK_CEILING / pk))
        out["reason"] = "gain limited by peak ceiling"
    out.update({"step_db": _r(step), "gain_db": _r(gain), "residual_db": _r(step + gain),
                "applied": abs(gain) >= 0.1})
    if not out["reason"]:
        out["reason"] = ("matched" if abs(step) <= max_gain_db else
                         f"step exceeds the {max_gain_db:g} dB bound: residual recorded")
    if not out["applied"]:
        out["gain_db"] = 0.0
    return out


def apply_gain(x, gain_db: float):
    return np.asarray(x) * (10.0 ** (gain_db / 20.0))


def _r(v: float):
    return round(float(v), 3) if np.isfinite(v) else None
