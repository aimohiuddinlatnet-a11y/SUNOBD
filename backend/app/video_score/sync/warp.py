"""Piecewise-linear, monotone time-warp map between music time and video time.

Local stretch ratio r = d(video)/d(music) per segment must satisfy |r - 1| <= max_change (default 0.12, i.e. +/-12 %).
A hit whose (anchor -> target) pair cannot be reached inside the cap is NEVER silently ignored: it is returned in
`WarpResult.unreachable` with code SYNC_UNREACHABLE, the reason and the best-effort ratio. Segments start at (0, 0);
after the last honoured pair the ratio is 1. Greedy in time order; when a heavier hit collides with a lighter honoured
one, the lighter one is displaced (and reported). Slew: |r_k - r_{k-1}| above `slew` produces a SYNC_SLEW warning
(or rejects the pair when enforce_slew=True) so the tempo never jumps audibly without being reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SYNC_UNREACHABLE = "SYNC_UNREACHABLE"
SYNC_SLEW = "SYNC_SLEW"
DEFAULT_MAX_CHANGE = 0.12
DEFAULT_SLEW = 0.03
MIN_SEGMENT_S = 0.05


@dataclass
class WarpPair:
    hit_id: str
    music_s: float
    video_s: float
    weight: float = 0.5


@dataclass
class Unreached:
    hit_id: str
    target_s: float
    anchor_s: float
    required_ratio: Optional[float]
    code: str
    reason: str

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass(eq=False)
class WarpMap:
    music_s: np.ndarray
    video_s: np.ndarray

    def music_to_video(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t, self.music_s, self.video_s) + np.maximum(0.0, t - self.music_s[-1])  # ratio 1 beyond

    def video_to_music(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t, self.video_s, self.music_s) + np.maximum(0.0, t - self.video_s[-1])

    def ratios(self) -> np.ndarray:
        return np.diff(self.video_s) / np.diff(self.music_s)

    def is_monotonic(self) -> bool:
        return bool(np.all(np.diff(self.music_s) > 0) and np.all(np.diff(self.video_s) > 0))


@dataclass
class WarpResult:
    map: WarpMap
    honoured: list = field(default_factory=list)
    unreachable: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    max_change: float = DEFAULT_MAX_CHANGE

    @property
    def max_ratio_deviation(self) -> float:
        r = self.map.ratios()
        return float(np.max(np.abs(r - 1.0))) if len(r) else 0.0

    @property
    def max_ratio_step(self) -> float:
        r = self.map.ratios()
        return float(np.max(np.abs(np.diff(r)))) if len(r) > 1 else 0.0


def build_warp(pairs: list[WarpPair], music_len_s: float, *, max_change: float = DEFAULT_MAX_CHANGE,
               slew: float = DEFAULT_SLEW, enforce_slew: bool = False) -> WarpResult:
    pairs = sorted(pairs, key=lambda p: (p.music_s, p.video_s, p.hit_id))
    stack: list[WarpPair] = []          # accepted nodes after (0, 0)
    unreachable: list[Unreached] = []
    warnings: list[dict] = []

    def prev_node(st, upto=None):
        k = len(st) if upto is None else upto
        return (0.0, 0.0) if k == 0 else (st[k - 1].music_s, st[k - 1].video_s)

    def prev_ratio(st):
        if len(st) == 0:
            return 1.0
        pm, pv = prev_node(st, len(st) - 1)
        return (st[-1].video_s - pv) / (st[-1].music_s - pm)

    def check(p: WarpPair, st):
        pm, pv = prev_node(st)
        dm, dv = p.music_s - pm, p.video_s - pv
        if dm < MIN_SEGMENT_S or dv < MIN_SEGMENT_S:
            return None, "segment shorter than 50 ms or non-monotonic (anchor/target order differs)"
        r = dv / dm
        if abs(r - 1.0) > max_change + 1e-9:
            return r, f"needs local ratio {r:.3f}, cap is +/-{max_change * 100:.0f} %"
        if enforce_slew and abs(r - prev_ratio(st)) > slew + 1e-9:
            return r, f"ratio step {abs(r - prev_ratio(st)):.3f} exceeds slew {slew}"
        return r, None

    for p in pairs:
        r, why = check(p, stack)
        if why and stack and stack[-1].weight < p.weight:
            trial = stack[:-1]
            r2, why2 = check(p, trial)
            if why2 is None:
                old = stack[-1]
                unreachable.append(Unreached(old.hit_id, old.video_s, old.music_s, None, SYNC_UNREACHABLE,
                                             f"displaced by heavier hit {p.hit_id}"))
                stack, r, why = trial, r2, None
        if why:
            unreachable.append(Unreached(p.hit_id, p.video_s, p.music_s, r, SYNC_UNREACHABLE, why))
        else:
            stack.append(p)
    # a displaced node may leave its successor unreachable only if it was checked before: re-verify chain
    m = [0.0] + [p.music_s for p in stack]
    v = [0.0] + [p.video_s for p in stack]
    if music_len_s > m[-1] + 1e-9:   # explicit tail node at ratio 1 keeps the map total over the whole take
        m.append(float(music_len_s))
        v.append(v[-1] + (music_len_s - m[-2]))
    wm = WarpMap(np.asarray(m, dtype=np.float64), np.asarray(v, dtype=np.float64))
    rr = wm.ratios()
    for i in range(1, len(rr)):
        if abs(rr[i] - rr[i - 1]) > slew + 1e-9:
            warnings.append({"code": SYNC_SLEW, "at_video_s": round(float(wm.video_s[i]), 6),
                             "step": round(float(abs(rr[i] - rr[i - 1])), 4), "limit": slew})
    return WarpResult(wm, [p.hit_id for p in stack], unreachable, warnings, max_change)
