"""WP-03 visual intensity curve (0..1, fixed sample rate) and its editable-points representation.

Formula (all components in 0..1, sampled at ``sample_hz`` Hz, default 10; t in seconds from the first frame)::

    motion(t)  = moving_average_1s( interp( m/(m+0.15) ) )         m = Farneback global flow in widths/s
    cuts(t)    = min(1, (cuts + 0.5*(fades + dissolves)) within [t-1 s, t+1 s] / 4)
    bright(t)  = min(1, |luma(t+0.5 s) - luma(t-0.5 s)| / 0.25)   luma 0..1, per-frame mean
    intensity  = clip(w_motion*motion + w_cuts*cuts + w_bright*bright, 0, 1)      defaults 0.5 / 0.3 / 0.2

Fixed reference scales (not min-max) keep curves comparable between clips and deterministic. ``stretch=True`` rescales
the 2nd..98th percentile to 0..1 for display. A VLM intensity per scene can be blended in later by the caller; it is
not part of this CPU-only package. The curve is a visual heuristic, not an emotion judgement.

Editable points: ``simplify_points`` reduces a curve to ``[{t_us, value}]`` breakpoints with Ramer-Douglas-Peucker
(max error ``tolerance``); ``points_to_values`` linearly interpolates breakpoints back onto the fixed-rate grid so the
result fits ``models.IntensityCurve`` (``sample_hz``, ``values``).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Sequence

import numpy as np

from .motion import MotionResult, norm_motion
from .scenes import SceneResult

DEFAULT_WEIGHTS = {"motion": 0.5, "cuts": 0.3, "brightness": 0.2}
CUT_SATURATION = 4.0
BRIGHT_SATURATION = 0.25


@dataclass
class IntensityResult:
    sample_hz: int
    values: list[float]
    components: dict
    weights: dict
    heuristic: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def to_model(self, curve_id: str, video_id: str):
        from ..models import IntensityCurve
        return IntensityCurve(id=curve_id, video_id=video_id, kind="visual", sample_hz=self.sample_hz,
                              values=list(self.values))


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) == 0:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def visual_intensity(scenes: SceneResult, motion: MotionResult, *, sample_hz: int = 10,
                     weights: Optional[dict] = None, stretch: bool = False) -> IntensityResult:
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    tot = sum(max(0.0, v) for v in w.values()) or 1.0
    w = {k: max(0.0, v) / tot for k, v in w.items()}
    dur = max(scenes.duration_s, 1.0 / sample_hz)
    n = max(1, int(round(dur * sample_hz)))
    t = np.arange(n) / float(sample_hz)
    pts = np.asarray(scenes.pts_s, dtype=np.float64)

    # motion
    if motion.flow_t_frame:
        ft = pts[np.clip(np.asarray(motion.flow_t_frame), 0, len(pts) - 1)]
        fm = np.array([norm_motion(m) for m in motion.flow_mag])
        mo = np.interp(t, ft, fm)
        mo = _smooth(mo, sample_hz)
    else:
        mo = np.zeros(n)

    # cut density
    ev = np.array([(b.time_s, 1.0 if b.type == "cut" else 0.5) for b in scenes.boundaries]).reshape(-1, 2)
    cu = np.zeros(n)
    for i, ti in enumerate(t):
        if len(ev):
            m = (ev[:, 0] >= ti - 1.0) & (ev[:, 0] <= ti + 1.0)
            cu[i] = min(1.0, float(ev[m, 1].sum()) / CUT_SATURATION)

    # brightness change
    lum = np.asarray(motion.luma, dtype=np.float64)
    lt = pts[: len(lum)] if len(pts) >= len(lum) else np.arange(len(lum)) / scenes.fps
    la = np.interp(t + 0.5, lt, lum)
    lb = np.interp(t - 0.5, lt, lum)
    br = np.clip(np.abs(la - lb) / BRIGHT_SATURATION, 0.0, 1.0)

    v = np.clip(w["motion"] * mo + w["cuts"] * cu + w["brightness"] * br, 0.0, 1.0)
    if stretch and len(v) > 1:
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        if hi - lo > 1e-6:
            v = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    comps = {k: [round(float(x), 4) for x in a] for k, a in (("motion", mo), ("cuts", cu), ("brightness", br))}
    return IntensityResult(int(sample_hz), [round(float(x), 4) for x in v], comps, w)


def simplify_points(values: Sequence[float], sample_hz: int, tolerance: float = 0.03,
                    max_points: int = 256) -> list[dict]:
    """Ramer-Douglas-Peucker breakpoints ``[{t_us, value}]`` of a fixed-rate curve (always keeps first and last)."""
    y = np.asarray(values, dtype=np.float64)
    n = len(y)
    if n == 0:
        return []
    if n == 1:
        return [{"t_us": 0, "value": float(y[0])}]
    tol = max(float(tolerance), 1e-4)
    while True:
        keep = _rdp(y, tol)
        if len(keep) <= max_points or tol > 1.0:
            break
        tol *= 1.5
    return [{"t_us": int(round(i * 1_000_000 / sample_hz)), "value": round(float(y[i]), 4)} for i in keep]


def _rdp(y: np.ndarray, tol: float) -> list[int]:
    n = len(y)
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        idx = np.arange(a + 1, b)
        line = y[a] + (y[b] - y[a]) * (idx - a) / (b - a)
        err = np.abs(y[idx] - line)
        j = int(np.argmax(err))
        if err[j] > tol:
            k = int(idx[j])
            keep.add(k)
            stack += [(a, k), (k, b)]
    return sorted(keep)


def points_to_values(points: Sequence[dict], sample_hz: int, n_samples: int) -> list[float]:
    """Linear interpolation of editable breakpoints back to ``n_samples`` fixed-rate values clipped to 0..1."""
    if not points or n_samples <= 0:
        return [0.0] * max(0, n_samples)
    pts = sorted(points, key=lambda p: p["t_us"])
    xs = np.array([p["t_us"] for p in pts], dtype=np.float64) / 1e6
    ys = np.array([p["value"] for p in pts], dtype=np.float64)
    t = np.arange(n_samples) / float(sample_hz)
    return [round(float(v), 4) for v in np.clip(np.interp(t, xs, ys), 0.0, 1.0)]
