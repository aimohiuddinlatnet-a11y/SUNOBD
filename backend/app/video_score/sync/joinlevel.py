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


# --- D4: cumulative drift of continuation parts ------------------------------------------------------------------
ENV_WINDOW_S = 3.0           # slow level estimate: keeps the part's own short-term dynamics, follows only the trend
ENV_HOP_S = 1.0
ENV_MAX_CUT_DB = 6.0         # attenuation is limited tighter: decay is the defect, a real crescendo is not
ENV_DEADBAND_DB = 0.5        # deviations inside the deadband are natural dynamics and are left alone
ENV_MAX_GAIN_DB = 14.0
ENV_FLOOR_DB = -60.0         # windows below this are silence: never boosted


def window_levels_db(x, sr: int, window_s: float = ENV_WINDOW_S, hop_s: float = ENV_HOP_S):
    """(centres_in_samples, rms_db per window) of x (channels pooled); the tail window is included."""
    a = as_channels(x)
    n = a.shape[1]
    w = max(1, int(round(window_s * sr)))
    h = max(1, int(round(hop_s * sr)))
    starts = list(range(0, max(1, n - w + 1), h)) or [0]
    if starts[-1] + w < n:
        starts.append(max(0, n - w))
    cs = np.array([min(n, s + w // 2) for s in starts], dtype=np.float64)
    lv = np.array([rms_db(a, sr, s, s + w) for s in starts], dtype=np.float64)
    return cs, lv


def reference_level_db(x, sr: int, floor_db: float = ENV_FLOOR_DB, head_fraction: float = 0.4) -> float:
    """Median window level of the first `head_fraction` of a part (the reference every part of the cue is brought back
    to; the head, because generated parts decay towards their tail); -inf if silent."""
    a = as_channels(x)
    a = a[:, :max(1, int(a.shape[1] * head_fraction))]
    _, lv = window_levels_db(a, sr)
    lv = lv[np.isfinite(lv) & (lv > floor_db)]
    return float(np.median(lv)) if lv.size else float("-inf")


def level_trend_gain(x, sr: int, ref_db: float, *, max_gain_db: float = ENV_MAX_GAIN_DB,
                     deadband_db: float = ENV_DEADBAND_DB, floor_db: float = ENV_FLOOR_DB):
    """Slow per-sample linear gain that pulls the part's level trend back to `ref_db` (boost up to max_gain_db, cut up to ENV_MAX_CUT_DB) (so repainted parts do not get
    quieter and quieter). Smooth (4 s windows, linear interpolation: no >1 dB/0.5 s ramps beyond the trend itself),
    bounded, deadbanded, never boosts a window below the silence floor. Returns (gain_linear[n], info)."""
    a = as_channels(x)
    n = a.shape[1]
    cs, lv = window_levels_db(a, sr)
    g = np.zeros_like(lv)
    for i, v in enumerate(lv):
        if not np.isfinite(v) or v <= floor_db or not np.isfinite(ref_db):
            continue
        d = ref_db - v
        g[i] = float(min(max(d - deadband_db, 0.0), max_gain_db) if d > 0 else -min(max(-d - deadband_db, 0.0), ENV_MAX_CUT_DB))
    gdb = np.interp(np.arange(n, dtype=np.float64), cs, g) if len(cs) > 1 else np.full(n, g[0])
    info = {"ref_db": _r(ref_db), "part_median_db": _r(float(np.median(lv[np.isfinite(lv)])) if np.isfinite(lv).any() else float("-inf")),
            "min_gain_db": _r(float(gdb.min())), "max_gain_db": _r(float(gdb.max())),
            "applied": bool(np.max(np.abs(gdb)) >= 0.1)}
    return 10.0 ** (gdb / 20.0), info


def apply_trend_gain(x, gain):
    """x is samples-first (n, ch) float32 as join_parts holds it; gain is (n,) linear."""
    return (np.asarray(x) * gain[:, None]).astype(np.float32)
