"""Piecewise-linear, monotone time-warp map between music time and video time.

Local stretch ratio r = d(video)/d(music) per segment must satisfy |r - 1| <= max_change (default 0.12, i.e. +/-12 %).
A hit whose (anchor -> target) pair cannot be reached inside the cap is NEVER silently ignored: it is returned in
`WarpResult.unreachable` with code SYNC_UNREACHABLE, the reason and the best-effort ratio. Segments start at (0, 0);
after the last honoured pair the ratio is 1. `build_warp` is greedy in time order; when a heavier hit collides with a
lighter honoured one, the lighter one is displaced (and reported). `choose_chain` (used by render_plan) first picks,
per hit, the anchor among its candidates that maximises the total honoured weight under the same cap (exact DP), so
build_warp then only sees a feasible chain. Slew: |r_k - r_{k-1}| above `slew` produces a SYNC_SLEW warning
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


@dataclass
class ChainCandidate:
    hit_id: str
    video_s: float                 # target
    weight: float
    anchors: tuple                 # ((music_s, kind, cost), ...) best first


@dataclass
class ChainResult:
    chosen: dict                   # hit_id -> (music_s, kind)
    excluded: dict                 # hit_id -> (code, reason, required_ratio | None, other_hit_id | None)


def _ratio_ok(pm, pv, m, v, max_change):
    dm, dv = m - pm, v - pv
    if dm < MIN_SEGMENT_S or dv < MIN_SEGMENT_S:
        return False, None, "SEGMENT_TOO_SHORT"
    r = dv / dm
    if abs(r - 1.0) > max_change + 1e-9:
        return False, r, "STRETCH_CAP"
    return True, r, None


def choose_chain(cands: list[ChainCandidate], *, max_change: float = DEFAULT_MAX_CHANGE,
                 min_gap_s: float = 0.0) -> ChainResult:
    """Optimal (not greedy) choice of ONE anchor per hit: the monotone chain from (0, 0) that maximises the total
    weight of honoured hits (ties: smallest total anchor cost, then earliest), subject to |r - 1| <= max_change on
    every segment, segments >= 50 ms, and consecutive honoured targets >= min_gap_s apart (mode min_gap: a cluster of
    cuts is represented by its best reachable member instead of letting an unreachable heavy hit block it).
    Hits left out are returned with a typed reason against their chain neighbours; nothing is dropped silently."""
    nodes = []                                       # (video_s, music_s, hit_index, kind, cost)
    for i, c in enumerate(cands):
        for m, kind, cost in c.anchors:
            nodes.append((float(c.video_s), float(m), i, kind, float(cost)))
    nodes.sort(key=lambda n: (n[0], n[1], n[2]))
    best: list = []                                  # per node: (score tuple, prev index)
    for q, (v, m, i, _, cost) in enumerate(nodes):
        ok0, _, _ = _ratio_ok(0.0, 0.0, m, v, max_change)
        top = ((cands[i].weight, -cost, 1), -1) if ok0 else None
        for p in range(q):
            pv, pm, pi, _, _ = nodes[p]
            if pi == i or best[p] is None or v - pv < max(min_gap_s, MIN_SEGMENT_S) - 1e-9:
                continue
            ok, _, _ = _ratio_ok(pm, pv, m, v, max_change)
            if not ok:
                continue
            s = best[p][0]
            cand = ((s[0] + cands[i].weight, s[1] - cost, s[2] + 1), p)
            if top is None or cand[0] > top[0]:
                top = cand
        best.append(top)
    chosen: dict = {}
    if any(b is not None for b in best):
        q = max((k for k in range(len(nodes)) if best[k] is not None), key=lambda k: (best[k][0], -k))
        while q != -1:
            v, m, i, kind, _ = nodes[q]
            chosen[cands[i].hit_id] = (m, kind)
            q = best[q][1]
    chain = sorted((c.video_s, chosen[c.hit_id][0], c.hit_id) for c in cands if c.hit_id in chosen)
    excluded: dict = {}
    for c in cands:
        if c.hit_id in chosen or not c.anchors:
            continue
        prev = max((n for n in chain if n[0] < c.video_s), default=(0.0, 0.0, None))
        nxt = min((n for n in chain if n[0] > c.video_s), default=None)
        near = [n for n in chain if abs(n[0] - c.video_s) < max(min_gap_s, MIN_SEGMENT_S) - 1e-9]
        if near:
            o = min(near, key=lambda n: abs(n[0] - c.video_s))
            excluded[c.hit_id] = ("MIN_GAP", f"grouped with honoured {o[2]} ({abs(o[0] - c.video_s) * 1000:.0f} ms "
                                  f"apart, min gap {min_gap_s * 1000:.0f} ms)", None, o[2])
            continue
        m = c.anchors[0][0]
        ok, r, code = _ratio_ok(prev[1], prev[0], m, c.video_s, max_change)
        who = prev[2] or "start"
        if ok and nxt is not None:
            ok2, r2, code2 = _ratio_ok(m, c.video_s, nxt[1], nxt[0], max_change)
            if not ok2:
                ok, r, code, who = False, r2, code2, nxt[2]
        if code == "SEGMENT_TOO_SHORT":
            why = f"anchor {m:.3f} s too close to / out of order with {who} (segment < 50 ms)"
        elif code == "STRETCH_CAP":
            why = f"needs local ratio {r:.3f} against {who}, cap is +/-{max_change * 100:.0f} %"
        else:
            code, why = "CHAIN_CONFLICT", "reachable alone, but a heavier set of hits cannot coexist with it"
        excluded[c.hit_id] = (code, why, r, None if who == "start" else who)
    return ChainResult(chosen, excluded)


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
