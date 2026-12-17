"""Piecewise-linear, monotone time-warp map between music time and video time, under the HARD scoring policy.

Policy (scoring_config.py, docs/VID_PRECISION_DESIGN.md section 2): per-mode stretch limit d_k = |r_k - 1| <= L and
slew s_k = |r_k / r_(k-1) - 1| <= 3 % at every interior breakpoint, evaluated on integer-sample breakpoints
(`policy.check_warp`, exact arithmetic). Constraints are never merely reported: `build_warp` first tries the anchors
alone, then INSERTS RAMP BREAKPOINTS between anchors (a small deterministic LP over the sub-segment ratios, equality
on every anchor interval, bounds + relative slew inequalities), and only if no feasible ramp exists the pair is
REJECTED with a typed Unreached (SYNC_UNREACHABLE, reason cap/slew) - or displaced by a heavier hit. A pair that cannot
be reached is never silently ignored: it is returned in `WarpResult.unreachable`.
Segments start at (0, 0); after the last honoured anchor the LAST RATIO IS HELD (no snap back to 1.0).
`choose_chain` (used by render_plan) first picks, per hit, the anchor among its candidates that maximises the total
honoured weight under the stretch limit (exact DP); build_warp then enforces slew on that chain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linprog

from ...l23.errors import ErrorCode, L23Error
from .. import scoring_config as sc
from . import policy as pol

SYNC_UNREACHABLE = "SYNC_UNREACHABLE"
DEFAULT_MAX_CHANGE = sc.SCENE_SYNC_STRETCH_LIMIT     # only used by choose_chain callers that give no mode limit
DEFAULT_SLEW = sc.SLEW_LIMIT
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

    @property
    def hold_ratio(self) -> float:
        """Ratio held after the last breakpoint (the last segment's ratio; 1.0 when there is no segment)."""
        return float(self.ratios()[-1]) if len(self.music_s) > 1 else 1.0

    def music_to_video(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t, self.music_s, self.video_s) + self.hold_ratio * np.maximum(0.0, t - self.music_s[-1])

    def video_to_music(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t, self.video_s, self.music_s) + np.maximum(0.0, t - self.video_s[-1]) / self.hold_ratio

    def samples(self, sr: int):
        """Integer-sample breakpoints (music, video) at `sr`: the quantities the policy is evaluated on."""
        return (np.round(self.music_s * sr).astype(np.int64), np.round(self.video_s * sr).astype(np.int64))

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
    slew: float = DEFAULT_SLEW
    mode: str = "scene_sync"
    sr: int = sc.POLICY_SAMPLE_RATE
    ramp_points: int = 0               # breakpoints inserted by the solver (not anchors)
    config_hash: str = ""

    @property
    def max_ratio_deviation(self) -> float:
        r = self.map.ratios()
        return float(np.max(np.abs(r - 1.0))) if len(r) else 0.0

    @property
    def max_ratio_step(self) -> float:
        r = self.map.ratios()
        return float(np.max(np.abs(np.diff(r)))) if len(r) > 1 else 0.0

    @property
    def max_slew(self) -> float:
        """max s_k = |r_k / r_(k-1) - 1| over interior breakpoints (the policy's slew measure)."""
        r = self.map.ratios()
        return float(np.max(np.abs(r[1:] / r[:-1] - 1.0))) if len(r) > 1 else 0.0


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


def _limits(mode: str, max_change, slew):
    p = sc.policy_for(mode)
    L = p.stretch_limit if max_change is None else float(max_change)
    S = p.slew_limit if slew is None else float(slew)
    if L > p.stretch_limit + 1e-12 or S > p.slew_limit + 1e-12 or L <= 0 or S <= 0:
        raise L23Error(ErrorCode.POLICY_VIOLATION,
                       f"limit override stretch {L} / slew {S} would loosen the {mode} policy "
                       f"({p.stretch_limit} / {p.slew_limit}); overrides may only tighten")
    return L, S


def _ramp_lp(nodes, L, S, min_seg, max_seg):
    """Sub-segment breakpoints (integer samples) for anchor nodes [(m, v)] starting at (0, 0), or None if infeasible.

    Variables are the sub-segment ratios rho_i (equal music split of each anchor interval into n_k >= 1 parts of
    >= min_seg samples). Linear constraints: sum d_i rho_i = dv_k per interval; 1-L <= rho_i <= 1+L; relative slew
    (1-S) rho_(i-1) <= rho_i <= (1+S) rho_(i-1). Objective: minimise tempo deviation plus step size (deterministic)."""
    dms, dvs, ns = [], [], []
    for (m0, v0), (m1, v1) in zip(nodes[:-1], nodes[1:]):
        dm = m1 - m0
        dms.append(dm)
        dvs.append(v1 - v0)
        ns.append(max(1, min(max_seg, dm // max(min_seg, 1))))
    if all(n == 1 for n in ns):
        return None
    d: list = []
    owner: list = []
    for k, (dm, n) in enumerate(zip(dms, ns)):
        cuts = [round(j * dm / n) for j in range(n + 1)]
        d += [cuts[j + 1] - cuts[j] for j in range(n)]
        owner += [k] * n
    N = len(d)
    D = float(sum(d))
    nv = 3 * N                                    # rho, u (|rho-1|), w (|rho_i - rho_(i-1)|, w_0 unused)
    c = np.zeros(nv)
    c[N:2 * N] = np.asarray(d, dtype=float) / D
    c[2 * N + 1:] = 0.5 / N
    A, b = [], []

    def row(entries, rhs):
        r = np.zeros(nv)
        for i, x in entries:
            r[i] += x
        A.append(r)
        b.append(rhs)

    for i in range(N):
        row([(i, 1.0), (N + i, -1.0)], 1.0)       # rho - u <= 1
        row([(i, -1.0), (N + i, -1.0)], -1.0)     # -rho - u <= -1
        if i:
            row([(i, 1.0), (i - 1, -(1 + S))], 0.0)
            row([(i - 1, 1 - S), (i, -1.0)], 0.0)
            row([(i, 1.0), (i - 1, -1.0), (2 * N + i, -1.0)], 0.0)
            row([(i - 1, 1.0), (i, -1.0), (2 * N + i, -1.0)], 0.0)
    Aeq = np.zeros((len(dms), nv))
    beq = np.asarray(dvs, dtype=float)
    for i in range(N):
        Aeq[owner[i], i] = d[i]
    bounds = [(1 - L, 1 + L)] * N + [(0, None)] * (2 * N)
    res = linprog(c, A_ub=np.asarray(A), b_ub=np.asarray(b), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    rho = res.x[:N]
    ms, vs = [0], [0]
    i = 0
    for k, n in enumerate(ns):
        m0, v0 = nodes[k]
        acc = 0.0
        mm = m0
        for j in range(n):
            mm += d[i]
            acc += d[i] * rho[i]
            ms.append(int(mm))
            vs.append(int(v0 + (dvs[k] if j == n - 1 else round(acc))))
            i += 1
    return ms, vs


def solve_samples(nodes, L, S, sr, min_ramp_s=None):
    """Integer-sample breakpoints [(m, v)] (including (0, 0) and every anchor) that satisfy the policy exactly, or
    None. Anchors alone first; otherwise ramp points are inserted (LP, with rounding margins that fall to 0)."""
    ms, vs = [n[0] for n in nodes], [n[1] for n in nodes]
    if not pol.check_warp(ms, vs, L, S):
        return list(nodes)
    min_seg = int(round(sc.min_ramp_spacing_s(None) * sr)) if min_ramp_s is None else \
        int(round(sc.min_ramp_spacing_s(min_ramp_s) * sr))
    for k in range(len(nodes) - 1):                       # the mean ratio of an interval can never be ramped away
        dm, dv = nodes[k + 1][0] - nodes[k][0], nodes[k + 1][1] - nodes[k][1]
        if pol.check_warp([0, dm], [0, dv], L, S):
            return None
    eps = 1.0 / max(min_seg, 1)
    for f in (4.0, 1.0, 0.0):
        sol = _ramp_lp(nodes, L - 2 * f * eps, S - 4 * f * eps, min_seg, sc.MAX_RAMP_SEGMENTS) \
            if L - 2 * f * eps > 0 and S - 4 * f * eps > 0 else None
        if sol and not pol.check_warp(sol[0], sol[1], L, S):
            return list(zip(*sol))
    return None


def build_warp(pairs: list[WarpPair], music_len_s: float, *, mode: str = "scene_sync",
               max_change: Optional[float] = None, slew: Optional[float] = None,
               sr: int = sc.POLICY_SAMPLE_RATE, min_ramp_s: Optional[float] = None) -> WarpResult:
    """Hard-policy warp. `max_change`/`slew` default to the mode's configured limits; overrides may only TIGHTEN them
    (loosening raises POLICY_VIOLATION). Pairs that cannot be placed inside the policy, even
    with inserted ramp breakpoints, are returned in `unreachable` (typed reason), never silently dropped."""
    L, S = _limits(mode, max_change, slew)
    pairs = sorted(pairs, key=lambda p: (p.music_s, p.video_s, p.hit_id))
    min_seg_anchor = int(round(MIN_SEGMENT_S * sr))
    stack: list[WarpPair] = []          # accepted nodes after (0, 0)
    unreachable: list[Unreached] = []

    def nodes_of(st):
        return [(0, 0)] + [(int(round(p.music_s * sr)), int(round(p.video_s * sr))) for p in st]

    def check(p: WarpPair, st):
        nd = nodes_of(st)
        pm, pv = nd[-1]
        m, v = int(round(p.music_s * sr)), int(round(p.video_s * sr))
        dm, dv = m - pm, v - pv
        if dm < min_seg_anchor or dv < min_seg_anchor:
            return None, "segment shorter than 50 ms or non-monotonic (anchor/target order differs)"
        r = dv / dm
        if pol.check_warp([0, dm], [0, dv], L, S):
            return r, f"needs local ratio {r:.3f}, cap is +/-{L * 100:.0f} %"
        if solve_samples(nd + [(m, v)], L, S, sr, min_ramp_s) is None:
            return r, (f"no ramp satisfies the slew limit {S * 100:g} % (ratio {r:.3f} against the previous "
                       f"segments); slew is a hard constraint")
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
    nd = nodes_of(stack)
    sol = solve_samples(nd, L, S, sr, min_ramp_s)
    if sol is None:                                     # cannot happen: every prefix was verified feasible
        raise L23Error(ErrorCode.POLICY_VIOLATION, "internal: accepted warp chain has no feasible solution")
    wm = WarpMap(np.asarray([x[0] for x in sol], dtype=np.float64) / sr,
                 np.asarray([x[1] for x in sol], dtype=np.float64) / sr)
    return WarpResult(wm, [p.hit_id for p in stack], unreachable, [], L, S, mode, sr, len(sol) - len(nd),
                      sc.config_hash())
