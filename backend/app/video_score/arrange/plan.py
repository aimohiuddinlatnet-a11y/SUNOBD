"""Metric position of a hit on the measured (octave-folded) cue grid (WP-25B package 4, CPU, pure).

`metric_position(beats, sample, sr, tol_ms)` classifies a target against the measured beat grid of the cue take
(arrange/edit.py measure_grid, octave-folded when the tracker locked to the 2x / 0.5x tempo). The local beat period is
the median inter-beat interval of the (up to) 8 measured beats nearest the target, and the phase is taken from the
nearest measured beat, so a gap without tracked beats (a breakdown, a staccato pause) does not distort the position.

Used by the repaint triage (arrange/budget.py): a target farther than its own tolerance from the nearest
scoring_config.REPAINT_GRID_DIVISION-th of a beat is `off_grid` - a regenerated passage that keeps the groove places its
events on that grid (B027u: 0/14 repaints placed an off-grid target; honoured on-beat neighbours survived 35/36), so a
repaint cannot be expected to land such a target within tolerance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

DIV_NAMES = {1: "beat", 2: "8th", 4: "16th"}


@dataclass(frozen=True)
class MetricPos:
    beat_index: float               # fractional beat index from the first measured beat (local period)
    nearest_div: str                # "beat" | "8th" | "16th" (finest division considered) | "off_grid"
    div_error_ms: float             # signed distance target - nearest division point
    period_ms: float                # local beat period
    division: int                   # divisions per beat considered (scoring_config.REPAINT_GRID_DIVISION)
    tolerance_ms: float
    off_grid: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("beat_index", "div_error_ms", "period_ms"):
            d[k] = round(float(d[k]), 3)
        return d


def metric_position(beats, sample: int, sr: int, tol_ms: float, division: int = 4) -> Optional[MetricPos]:
    """Position of `sample` on the beat grid `beats` (ascending samples). None when fewer than 4 beats."""
    b = np.asarray(beats, dtype=np.int64)
    if b.size < 4 or division < 1:
        return None
    j = int(np.argmin(np.abs(b - int(sample))))
    lo, hi = max(0, j - 4), min(b.size, j + 4)
    if hi - lo < 3:
        lo, hi = max(0, hi - 3), min(b.size, lo + 3)
    period = float(np.median(np.diff(b[lo:hi]).astype(np.float64)))
    if period <= 0:
        return None
    frac = (int(sample) - int(b[j])) / period              # beats from the nearest measured beat
    k = int(round(frac * division))
    err = (frac - k / division) * period / sr * 1000.0
    step = k % division
    name = "beat"
    for d in (1, 2, 4):
        if d <= division and (step * d) % division == 0:
            name = DIV_NAMES[d]
            break
    else:
        name = f"1/{division}"
    off = abs(err) > float(tol_ms)
    return MetricPos(beat_index=j + frac, nearest_div="off_grid" if off else name, div_error_ms=err,
                     period_ms=period / sr * 1000.0, division=int(division), tolerance_ms=float(tol_ms),
                     off_grid=bool(off))
