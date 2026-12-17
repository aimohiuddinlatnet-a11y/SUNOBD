"""WP-17 grid-first cue planning: tempo / meter / pickup / bar-grid planner, preflight conflicts with computed
alternatives, phrase and crescendo plans (docs/VID_PRECISION_DESIGN.md sections 4.2, 4.3, 5).

Pure functions, CPU only, deterministic, no I/O. All integer times are samples at scoring_config.POLICY_SAMPLE_RATE.

Model (explicit so tests can re-derive every claim):
  * The take starts at the cue start: music sample 0 = output sample 0, a warp breakpoint (as in sync.warp).
  * Generation BPM b is an integer in [60, 180] (within +-PRIOR_BAND of the meter's tempo prior unless forced; the
    prior is given in quarter-note BPM and converted x 2/3 for 6/8 so the 8th-note rate is kept). Meter M:
    4/4 and 3/4 count quarter beats with 2 ticks (8ths) per beat; 6/8 counts 2 dotted-quarter beats of 3 ticks (8ths),
    so for 6/8 b is in DOTTED-QUARTER beats per minute (owner decision: how ACE-Step reads bpm for 6/8, see report).
    Tick q sits at music sample m(q) = round_half_up(q * 2_880_000 / (b * sub)).
  * Pickup P: whole beats 0..bpb-1; the first downbeat is tick P*sub. Precision may insert ONE 2/4 bar (4/4, 3/4 only)
    at a downbeat X: downbeats after it move by 2 beats.
  * Every anchored hit j is a warp breakpoint (m(q_j), t_j). Breakpoints = take start + anchors; after the last anchor
    the last ratio is held. Anchors-only warps are preferred; only if no anchors-only grid exists, the best RAMP_TOP
    slew-relaxed grids (every interval mean ratio still within L) are handed to sync.warp.solve_samples, which inserts
    ramp points >= max(1 beat, 150 ms) apart; the ramped warp with the smallest max stretch is kept. The DP itself
    enforces slew only between anchors, so ramp feasibility is checked per candidate grid, not searched exhaustively.
  * Hard constraints, checked with exact integer arithmetic identical to sync.policy.check_warp (the final warp is
    re-checked with check_warp and a violation is a programming error): stretch |r_k - 1| <= L_mode per segment, slew
    |r_k / r_(k-1) - 1| <= S at every interior breakpoint, anchor spacing >= max(150 ms output, mode gap in music
    ticks: Precision 1 beat, Scene Sync 1 bar, Emotional 2 bars), the take-start segment >= 150 ms.
  * Search space per hit: ticks within +-SEARCH_WINDOW_BEATS beats of round(t_j / tick) (mandatory: beats only unless
    snap == "subdivision"; Precision preferred: any tick). Downbeat REQUIRED for snap downbeat/phrase, for Scene Sync
    major transitions and for Emotional non-mandatory anchors; PREFERRED (soft cost) for major / climax / ending / impact.
  * Objective (exact, GridWeights): sum_k (ln r_k)^2 + slew * sum_interior (ln(r_k / r_(k-1)))^2
    + downbeat_miss * w_j [preferred-downbeat hit off a downbeat] + subdivision [anchor off the beat]
    + irregular_bar [inserted 2/4 bar] + tempo_prior * |b - b0| / b0 + meter_change [M != prior meter].
    Exact DP over (previous tick, current tick, inserted-bar flag) per (b, M, P); ties -> lower |b - b0|/b0, lower b,
    meter order, lower pickup.
  * Anchor selection: all mandatory + in-scope preferred hits are tried as anchors (phase A). If no grid exists, the
    mandatory hits that make it impossible are isolated (minimal infeasible prefix, binary search) and reported as typed
    conflicts, then preferred hits are added greedily (weight desc) on the best mandatory-only grids (phase B).
    Mandatory hits are NEVER dropped: each one is either ANCHORED or listed in a conflict with alternatives.
  * A non-anchored hit is evaluated on the plan's warp: nearest grid unit (Precision: tick; else beat) -> predicted
    output time; on_grid is claimed only when |predicted - target| <= tolerance, computed exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Iterable, Optional, Sequence

import numpy as np

from .. import scoring_config as sc
from ..sync.policy import check_warp
from ..sync.warp import solve_samples

SR = sc.POLICY_SAMPLE_RATE
SPM = SR * 60                                   # samples per minute
BPM_MIN, BPM_MAX = 60, 180
PRIOR_BAND = 0.15
METERS = {"4/4": (4, 2), "3/4": (3, 2), "6/8": (2, 3)}   # meter -> (beats per bar, ticks per beat)
INSERT_METERS = ("4/4", "3/4")
SEARCH_WINDOW_BEATS = 2
MIN_SEGMENT_SAMPLES = int(round(sc.MIN_RAMP_SPACING_S * SR))
PAD_S = 4.0
MIN_REQUEST_S = 10.0
MIN_CUE_S = 8.0
PHASE_B_TOP_COMBOS = 2
RAMP_TOP = 8                                    # slew-relaxed grids tried with ramp points when anchors alone fail
EMOTIONAL_HIT_KINDS = ("climax", "ending")
DOWNBEAT_PREF_KINDS = ("climax", "ending", "impact")
INF = math.inf

ANCHORED, ON_GRID, OFF_GRID, CONFLICT, EXCLUDED_BY_MODE, OUT_OF_CUE = (
    "ANCHORED", "ON_GRID", "OFF_GRID", "CONFLICT", "EXCLUDED_BY_MODE", "OUT_OF_CUE")
DENSITY_CONFLICT, STRETCH_LIMIT, SLEW_LIMIT, SEGMENT_TOO_SHORT, DOWNBEAT_CONFLICT, OUT_OF_CUE_CONFLICT = (
    "DENSITY_CONFLICT", "STRETCH_LIMIT", "SLEW_LIMIT", "SEGMENT_TOO_SHORT", "DOWNBEAT_CONFLICT", "OUT_OF_CUE")


# ---------------------------------------------------------------- inputs ------------------------------------------
@dataclass(frozen=True)
class GridWeights:
    tempo_prior: float = 0.01
    irregular_bar: float = 0.002
    meter_change: float = 0.001
    slew: float = 1.0
    downbeat_miss: float = 0.002
    subdivision: float = 0.0005


@dataclass(frozen=True)
class GridHit:
    id: str
    t_us: int                       # cue-relative target
    hit_class: str = "preferred"    # mandatory | preferred | optional
    kind: str = "cut"
    snap: str = "beat"              # beat | downbeat | phrase | subdivision | onset | free
    weight: float = 0.5
    major: bool = False
    recipe: Optional[str] = None


@dataclass(frozen=True)
class GridRequest:
    cue_id: str
    duration_us: int
    hits: tuple
    mode: str
    fps: float
    tempo_prior_bpm: float
    prior_meter: str = "4/4"
    meters: tuple = ("4/4", "3/4", "6/8")
    prior_band: float = PRIOR_BAND
    force_bpm: Optional[int] = None
    force_meter: Optional[str] = None
    scene_boundaries_us: tuple = ()          # cue-relative scene starts (phrase boundaries)
    boundary_recipes: tuple = ()             # ((t_us, recipe), ...)
    climax_us: Optional[int] = None
    weights: GridWeights = GridWeights()


def hits_from_models(hit_points: Iterable, cue_start_us: int, *, major_ids: Iterable[str] = ()) -> tuple:
    """models.HitPoint (absolute target_us) -> cue-relative GridHit. major: listed id, cut_hit recipe or impact/climax."""
    majors = set(major_ids)
    out = []
    for h in hit_points:
        out.append(GridHit(h.id, int(h.target_us) - int(cue_start_us), h.hit_class, h.kind, h.snap, float(h.weight),
                           h.id in majors or h.recipe == "cut_hit" or h.kind in ("impact", "climax"), h.recipe))
    return tuple(out)


def tolerance_ms(mode: str, hit_class: str, fps: float) -> float:
    """Scoring-config table: Precision mandatory min(1 frame, 40 ms), preferred/optional 1.5 frames; Scene Sync 2
    frames; Emotional preferred 250 ms (a user-mandatory hit in Emotional keeps min(1 frame, 40 ms))."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    frame = 1000.0 / fps
    if mode == "precision":
        return min(frame, 40.0) if hit_class == "mandatory" else 1.5 * frame
    if mode == "scene_sync":
        return 2.0 * frame
    if mode == "emotional":
        return min(frame, 40.0) if hit_class == "mandatory" else 250.0
    raise ValueError(f"unknown scoring mode {mode!r}")


# ---------------------------------------------------------------- outputs -----------------------------------------
@dataclass(frozen=True)
class Alternative:
    id: str
    kind: str                     # ALT_CLUSTER_FILL | ALT_TEMPO | ALT_SPLIT_CUE | ALT_RECLASSIFY | ALT_SNAP_BEAT | ...
    description: str
    params: dict
    predicted: dict
    auto_applied: bool = False    # always False: alternatives are suggestions, the user chooses

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "description": self.description, "params": self.params,
                "predicted": self.predicted, "auto_applied": self.auto_applied}


@dataclass(frozen=True)
class Conflict:
    id: str
    code: str
    hit_ids: tuple
    detail: str
    anchor_hit_id: Optional[str] = None
    alternatives: tuple = ()

    def to_dict(self) -> dict:
        return {"id": self.id, "code": self.code, "hit_ids": list(self.hit_ids), "detail": self.detail,
                "anchor_hit_id": self.anchor_hit_id, "alternatives": [a.to_dict() for a in self.alternatives]}


@dataclass(frozen=True)
class Placement:
    hit_id: str
    hit_class: str
    kind: str
    target_us: int
    role: str                       # anchor | derived | excluded
    status: str                     # ANCHORED | ON_GRID | OFF_GRID | CONFLICT | EXCLUDED_BY_MODE | OUT_OF_CUE
    tick: Optional[int]
    beat_index: Optional[float]     # tick / ticks_per_beat
    bar: Optional[int]              # -1 = pickup bar
    beat_in_bar: Optional[float]
    on_beat: Optional[bool]
    on_downbeat: Optional[bool]
    planned_ratio: Optional[float]  # anchors: ratio of the warp segment ending at this anchor
    predicted_us: Optional[float]
    predicted_error_ms: Optional[float]
    tolerance_ms: float
    on_grid: bool
    reason: Optional[str] = None
    conflict_id: Optional[str] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Phrase:
    start_bar: int
    len_bars: int
    start_us: float
    recipe: Optional[str]
    regular: bool

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Dynamics:
    kind: str                       # crescendo | diminuendo
    start_bar: int
    end_bar: int                    # the target downbeat bar (exclusive end of the ramp)
    start_us: float
    end_us: float
    gain_db: float
    caption_tag: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class GridPlan:
    cue_id: str
    mode: str
    feasible: bool                  # every mandatory hit anchored on the grid
    gen_bpm: Optional[int]
    meter: Optional[str]
    beats_per_bar: Optional[int]
    ticks_per_beat: Optional[int]
    pickup_beats: Optional[int]
    inserted_bar: Optional[dict]    # {"tick", "bar", "meter": "2/4"} or None
    bars: Optional[int]             # full bars (pickup bar not counted)
    bar_starts: tuple               # (tick, len_ticks) incl. pickup bar
    requested_duration_s: Optional[float]
    warp_music: tuple               # integer samples, breakpoints (take start + anchors)
    warp_video: tuple
    planned_ratios: tuple
    max_dev_pct: float
    max_slew_pct: float
    policy_violations: tuple        # check_warp result: always () for a returned plan
    placements: tuple
    conflicts: tuple
    phrases: tuple
    dynamics: tuple
    resolution: Optional[dict]
    cost: dict
    search: dict
    fps: float
    frame_ms: float
    config_hash: str
    notes: tuple = ()

    def placement(self, hit_id: str) -> Placement:
        for p in self.placements:
            if p.hit_id == hit_id:
                return p
        raise KeyError(hit_id)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("cue_id", "mode", "feasible", "gen_bpm", "meter", "beats_per_bar",
                                           "ticks_per_beat", "pickup_beats", "inserted_bar", "bars",
                                           "requested_duration_s", "max_dev_pct", "max_slew_pct", "resolution",
                                           "cost", "search", "fps", "frame_ms", "config_hash")}
        d["bar_starts"] = [list(x) for x in self.bar_starts]
        d["warp_music"], d["warp_video"] = list(self.warp_music), list(self.warp_video)
        d["planned_ratios"] = list(self.planned_ratios)
        d["policy_violations"] = [v.to_dict() for v in self.policy_violations]
        d["placements"] = [p.to_dict() for p in self.placements]
        d["anchors"] = [{"hit_id": p.hit_id, "beat_index": p.beat_index, "bar": p.bar, "beat_in_bar": p.beat_in_bar,
                         "planned_ratio": p.planned_ratio} for p in self.placements if p.role == "anchor"]
        d["conflicts"] = [c.to_dict() for c in self.conflicts]
        d["phrases"] = [p.to_dict() for p in self.phrases]
        d["dynamics"] = [x.to_dict() for x in self.dynamics]
        d["notes"] = list(self.notes)
        return d


@dataclass(frozen=True)
class PreflightReport:
    cue_id: str
    mode: str
    ok_for_gpu: bool                # no unresolved mandatory conflict
    blocking_conflicts: tuple       # conflicts involving mandatory hits
    conflicts: tuple
    plan: GridPlan
    summary: dict

    def to_dict(self) -> dict:
        return {"cue_id": self.cue_id, "mode": self.mode, "ok_for_gpu": self.ok_for_gpu,
                "blocking_conflicts": [c.id for c in self.blocking_conflicts],
                "conflicts": [c.to_dict() for c in self.conflicts], "summary": self.summary,
                "plan": self.plan.to_dict()}


# ---------------------------------------------------------------- exact helpers -----------------------------------
def us_to_samples(us: int) -> int:
    return (int(us) * SR + 500_000) // 1_000_000


def tick_sample(q: int, bpm: int, sub: int) -> int:
    """Music sample of tick q (round half up)."""
    return (2 * q * SPM + bpm * sub) // (2 * bpm * sub)


def center_tick(t: int, bpm: int, sub: int) -> int:
    return (2 * t * bpm * sub + SPM) // (2 * SPM)


def warp_forward(music: Sequence[int], video: Sequence[int], m) -> Fraction:
    """Output sample of music position m on the piecewise-linear warp (tail holds the last ratio)."""
    m = Fraction(m)
    n = len(music)
    if n == 1:
        return Fraction(video[0]) + (m - music[0])
    k = 0
    while k < n - 2 and m > music[k + 1]:
        k += 1
    r = Fraction(video[k + 1] - video[k], music[k + 1] - music[k])
    return Fraction(video[k]) + (m - music[k]) * r


def warp_inverse(music: Sequence[int], video: Sequence[int], v) -> Fraction:
    v = Fraction(v)
    n = len(music)
    if n == 1:
        return Fraction(music[0]) + (v - video[0])
    k = 0
    while k < n - 2 and v > video[k + 1]:
        k += 1
    r = Fraction(video[k + 1] - video[k], music[k + 1] - music[k])
    return Fraction(music[k]) + (v - video[k]) / r


def _round_half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


# ---------------------------------------------------------------- search internals --------------------------------
@dataclass(frozen=True)
class _Node:
    hit: GridHit
    t: int                 # samples
    tick_ok: bool
    req_db: bool
    pref_db: bool
    w: float


@dataclass(frozen=True)
class _Ctx:
    mode: str
    L: Fraction
    S: Fraction
    weights: GridWeights
    b0: dict                  # meter -> tempo prior in that meter's beat unit
    prior_meter: str
    meters: tuple
    bpms: dict                # meter -> candidate integer BPMs
    D: int


@dataclass(frozen=True)
class _Sol:
    cost: float
    dp_cost: float
    combo_cost: float
    b: int
    meter: str
    P: int
    ticks: tuple
    ins: Optional[tuple]      # (segment index i: between node i-1 and node i, X tick)
    key: tuple
    warp: Optional[tuple] = None   # (music, video) with ramp points when anchors alone break the slew limit


def _gap_ticks(mode: str, bpb: int, sub: int) -> int:
    if mode == "emotional":
        return 2 * bpb * sub
    if mode == "scene_sync":
        return bpb * sub
    return sub


class _Tables:
    """Per (b, sub) candidate geometry for a node list (pickup / meter independent). Node j (0-based) = hit j."""
    __slots__ = ("Q", "M", "valid", "req", "pref", "w", "tick_ok", "first_cost", "first_dq", "dq", "seg_cost",
                 "pen2", "pen3")


def _tables(ctx: _Ctx, nodes: Sequence[_Node], b: int, sub: int, relax: frozenset):
    """Returns (tables, None) or (None, j): node j has no candidate tick (so only the first j nodes can be placed)."""
    if not nodes:
        return _Tables(), None
    Ln, Ld = ctx.L.numerator, ctx.L.denominator
    Sn, Sd = ctx.S.numerator, ctx.S.denominator
    W = SEARCH_WINDOW_BEATS * sub
    offs = np.arange(-W, W + 1, dtype=np.int64)
    ts = np.array([nd.t for nd in nodes], dtype=np.int64)
    tick_ok = np.array([nd.tick_ok for nd in nodes], dtype=bool)
    Q = ((2 * ts * b * sub + SPM) // (2 * SPM))[:, None] + offs[None, :]
    M = (2 * Q * SPM + b * sub) // (2 * b * sub)
    ok = (Q >= 1) & (M > 0) & (tick_ok[:, None] | (Q % sub == 0))
    ok &= np.abs(ts[:, None] - M) * Ld <= Ln * M
    empty = ~ok.any(axis=1)
    if empty.any():
        return None, int(np.argmax(empty))
    T = _Tables()
    T.Q, T.M, T.valid, T.tick_ok = Q, M, ok, tick_ok
    T.req = np.array([nd.req_db for nd in nodes], dtype=bool)
    T.pref = np.array([nd.pref_db for nd in nodes], dtype=bool)
    T.w = np.array([nd.w for nd in nodes], dtype=float)
    # take start (or t = 0 hit) -> node 0
    dm1, dv1 = M[0], int(ts[0])
    okf = (dm1 > 0) & (np.abs(dv1 - dm1) * Ld <= Ln * dm1) & (dv1 >= MIN_SEGMENT_SAMPLES)
    T.first_cost = np.where(okf, np.log(dv1 / np.where(dm1 > 0, dm1, 1)) ** 2, INF)[None, :]
    T.first_dq = Q[0][None, :]
    # node j-1 -> node j, j = 1..n-1
    dm = M[1:, None, :] - M[:-1, :, None]
    dvs = ts[1:] - ts[:-1]
    dv = dvs[:, None, None]
    oks = (dm > 0) & (np.abs(dv - dm) * Ld <= Ln * dm) & (dv >= MIN_SEGMENT_SAMPLES)
    dms = np.where(dm > 0, dm, 1)
    T.seg_cost = np.where(oks, np.log(dv / dms) ** 2, INF)
    T.dq = Q[1:, None, :] - Q[:-1, :, None]
    lam = ctx.weights.slew
    slew_free = "slew" in relax

    def pen(dm0, dm1, dv0, dv1):
        # dm0 (..., A, B), dm1 (..., B, C); dv0, dv1 broadcastable (..., 1, 1, 1)
        pos = (dm0[..., :, :, None] > 0) & (dm1[..., None, :, :] > 0)
        a = dv1 * np.where(dm0 > 0, dm0, 1)[..., :, :, None]
        c = np.where(dm1 > 0, dm1, 1)[..., None, :, :] * dv0
        okp = pos if slew_free else pos & (np.abs(a - c) * Sd <= Sn * c)
        return np.where(okp, lam * np.log(a / c) ** 2, INF)

    T.pen2 = pen(M[0][None, :], dm[0], int(ts[0]), int(dvs[0])) if len(nodes) >= 2 else None
    if len(nodes) >= 3:
        T.pen3 = pen(dm[:-1], dm[1:], dvs[:-1][:, None, None, None], dvs[1:][:, None, None, None])
    else:
        T.pen3 = None
    return T, None


def _dp(ctx: _Ctx, T: _Tables, nodes: Sequence[_Node], zero: Optional[_Node], meter: str, P: int,
        relax: frozenset):
    """Exact DP for one (b, M, P). Returns (cost, ticks, ins), or on failure the int k = length of the longest
    feasible prefix of `nodes` for this combo. State: (previous tick, current tick, inserted-bar layer)."""
    bpb, sub = METERS[meter]
    BT, Pt = bpb * sub, P * sub
    w = ctx.weights
    allow_ins = ctx.mode == "precision" and meter in INSERT_METERS
    layers = 2 if allow_ins else 1
    gap = 1 if "gap" in relax else _gap_ticks(ctx.mode, bpb, sub)
    zc = 0.0
    if zero is not None:
        db = Pt == 0
        if zero.req_db and not db and "downbeat" not in relax:
            return 0
        if zero.pref_db and not db:
            zc = w.downbeat_miss * zero.w
    n = len(nodes)
    if n == 0:
        return zc, (), None
    Q = T.Q
    dbs = [(Q - Pt) % BT == 0]
    if allow_ins:
        dbs.append(((Q - Pt - 2 * sub) % BT == 0) & (Q >= Pt + 2 * sub))
    req = T.req[:, None] & ("downbeat" not in relax)
    sub_cost = w.subdivision * (T.tick_ok[:, None] & (Q % sub != 0))
    nc = []
    for db in dbs:
        c = w.downbeat_miss * T.w[:, None] * (T.pref[:, None] & ~db) + sub_cost
        nc.append(np.where(T.valid & (~req | db), c, INF))
    first = T.first_cost if zero is None else np.where(T.first_dq >= gap, T.first_cost, INF)
    segs = np.where(T.dq >= gap, T.seg_cost, INF)
    if allow_ins:
        xl = (Q - 2 * sub) - ((Q - 2 * sub - Pt) % BT)                       # latest 2/4-bar start before q
        ins_first = (xl[0] >= max(0, Pt))[None, :]
        ins_pairs = xl[1:, None, :] >= np.maximum(Q[:-1], Pt)[:, :, None]
    D = [first + nc[0][0][None, :]]
    if allow_ins:
        D.append(first + w.irregular_bar + nc[1][0][None, :] + np.where(ins_first, 0.0, INF))
    bps = []
    for i in range(1, n + 1):
        if i > 1:
            D, bp = _dp_step(D, T.pen2 if i == 2 else T.pen3[i - 3], segs[i - 2], [x[i - 1] for x in nc],
                             ins_pairs[i - 2] if allow_ins else None, w.irregular_bar)
            bps.append(bp)
        if not any(np.isfinite(d).any() for d in D):
            return i - 1
    return _dp_back(D, bps, T, n, zc, sub, BT, Pt)


def _dp_step(D, pen, segc, nodecost, insok, irregular):
    layers = len(D)
    newD, bp, stay = [], [], []
    for L in range(layers):
        X = D[L][:, :, None] + pen
        stay.append((X.min(axis=0), X.argmin(axis=0)))
    for L in range(layers):
        best, a_idx = stay[L]
        frm = np.full(best.shape, L, dtype=np.int64)
        if L == 1:
            v0 = stay[0][0] + irregular + np.where(insok, 0.0, INF)
            ch = v0 < best
            best = np.where(ch, v0, best)
            a_idx = np.where(ch, stay[0][1], a_idx)
            frm = np.where(ch, 0, frm)
        newD.append(best + segc + nodecost[L][None, :])
        bp.append((a_idx, frm))
    return newD, bp


def _dp_back(D, bps, T, n, zc, sub, BT, Pt):
    layers = len(D)
    bestv, bestL, besti = INF, None, None
    for L in range(layers):
        f = int(D[L].argmin())
        v = float(D[L].flat[f])
        if v < bestv:
            bestv, bestL, besti = v, L, f
    a, b = divmod(besti, D[bestL].shape[1])
    idx = [0] * (n + 1)
    idx[n], idx[n - 1] = b, a
    L = bestL
    ins_seg = None
    for i in range(n, 1, -1):
        a_idx, frm = bps[i - 2][L]
        pa, pl = int(a_idx[a, b]), int(frm[a, b])
        if pl != L:
            ins_seg = i
        idx[i - 2] = pa
        b, a, L = a, pa, pl
    if L == 1:
        ins_seg = 1
    ticks = tuple(int(T.Q[i - 1][idx[i]]) for i in range(1, n + 1))
    ins = None
    if ins_seg is not None:
        qa = 0 if ins_seg == 1 else ticks[ins_seg - 2]
        qb = ticks[ins_seg - 1]
        xl = (qb - 2 * sub) - ((qb - 2 * sub - Pt) % BT)
        assert xl >= max(qa, Pt)
        ins = (ins_seg, xl)
    return bestv + zc, ticks, ins


def _search(ctx: _Ctx, nodes: Sequence[_Node], zero: Optional[_Node], *, combos=None,
            relax: frozenset = frozenset(), top: int = 1):
    """Anchors-only search over all (b, M, P) (or the given combos). Returns (best `top` solutions sorted by key, each
    from a distinct combo; longest feasible prefix of `nodes` over all combos)."""
    sols = []
    prefix = 0
    for mi, meter in enumerate(ctx.meters):
        bpb, sub = METERS[meter]
        b0 = ctx.b0[meter]
        for b in ctx.bpms[meter]:
            pick = [P for P in range(bpb) if combos is None or (b, meter, P) in combos]
            if not pick:
                continue
            T, bad = _tables(ctx, nodes, b, sub, relax)
            if T is None:
                if bad:          # prefix before the empty node: re-run on it for an exact prefix length
                    sub_sols, p = _search(ctx, nodes[:bad], zero, combos={(b, meter, P) for P in pick},
                                          relax=relax)
                    prefix = max(prefix, bad if sub_sols else p)
                continue
            combo_cost = (ctx.weights.tempo_prior * abs(b - b0) / b0
                          + (ctx.weights.meter_change if meter != ctx.prior_meter else 0.0))
            for P in pick:
                r = _dp(ctx, T, nodes, zero, meter, P, relax)
                if isinstance(r, int):
                    prefix = max(prefix, r)
                    continue
                prefix = len(nodes)
                cost = r[0] + combo_cost
                key = (round(cost, 12), round(abs(b - b0) / b0, 12), b, mi, P)
                sols.append(_Sol(cost, r[0], combo_cost, b, meter, P, r[1], r[2], key))
    sols.sort(key=lambda s: s.key)
    return sols[:top], prefix


def _ramp_warp(ctx: _Ctx, sol: _Sol, nodes: Sequence[_Node]) -> Optional[tuple]:
    """Ramp breakpoints for an anchor assignment whose interval ratios are within L but whose anchors-only slew is
    not: sync.warp.solve_samples (LP, ramp points >= max(1 beat, 150 ms) apart), re-checked by check_warp."""
    sub = METERS[sol.meter][1]
    anchors = [(0, 0)] + [(tick_sample(q, sol.b, sub), n.t) for q, n in zip(sol.ticks, nodes)]
    res = solve_samples(anchors, float(ctx.L), float(ctx.S), SR, min_ramp_s=60.0 / sol.b)
    if res is None:
        return None
    ms, vs = [int(x[0]) for x in res], [int(x[1]) for x in res]
    if check_warp(ms, vs, float(ctx.L), float(ctx.S)):
        return None
    return tuple(ms), tuple(vs)


def _solve(ctx: _Ctx, nodes: Sequence[_Node], zero: Optional[_Node], *, combos=None,
           relax: frozenset = frozenset(), ramp_top: int = RAMP_TOP):
    """Anchors-only first; if impossible, the best `ramp_top` slew-relaxed grids are tried with ramp points.
    Returns (solution or None, strict prefix, slew-relaxed prefix)."""
    sols, ps = _search(ctx, nodes, zero, combos=combos, relax=relax)
    if sols:
        return sols[0], len(nodes), len(nodes)
    if "slew" in relax:
        return None, ps, ps
    rel, pr = _search(ctx, nodes, zero, combos=combos, relax=relax | {"slew"}, top=ramp_top)
    ok = _ramped(ctx, rel, nodes)
    if ok:
        return ok[0], len(nodes), len(nodes)
    return None, ps, pr


def _max_dev(wp) -> Fraction:
    ms, vs = wp
    return max((abs(Fraction(vs[k + 1] - vs[k], ms[k + 1] - ms[k]) - 1) for k in range(len(ms) - 1)),
               default=Fraction(0))


def _ramped(ctx, cands, nodes) -> list:
    """Ramp-solvable candidates, best first: smallest max stretch deviation of the realised warp, then DP key."""
    out = []
    for s in cands:
        wp = _ramp_warp(ctx, s, nodes)
        if wp is not None:
            out.append((_max_dev(wp), s.key, replace(s, warp=wp)))
    out.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in out]


# ---------------------------------------------------------------- bar geometry ------------------------------------
def _bar_pos(q: int, Pt: int, BT: int, sub: int, X: Optional[int]):
    """(bar, position in ticks within bar). Bar -1 = pickup bar (its position counts from the bar's virtual start)."""
    if q < Pt:
        return -1, BT - Pt + q
    if X is None or q < X:
        return (q - Pt) // BT, (q - Pt) % BT
    xb = (X - Pt) // BT
    if q < X + 2 * sub:
        return xb, q - X
    r = q - X - 2 * sub
    return xb + 1 + r // BT, r % BT


def _bar_starts(Pt: int, BT: int, sub: int, X: Optional[int], end_tick: Fraction) -> list:
    out = []
    if Pt > 0:
        out.append((0, Pt))
    s = Pt
    while s < end_tick or not out:
        ln = 2 * sub if (X is not None and s == X) else BT
        out.append((s, ln))
        s += ln
    return out


# ---------------------------------------------------------------- public planner ----------------------------------
def _ctx_for(req: GridRequest) -> _Ctx:
    if req.mode not in sc.MODES:
        raise ValueError(f"unknown scoring mode {req.mode!r}")
    if req.duration_us <= 0:
        raise ValueError("cue duration must be positive")
    pol = sc.policy_for(req.mode)
    meters = (req.force_meter,) if req.force_meter else tuple(req.meters)
    for m in meters + (req.prior_meter,):
        if m not in METERS:
            raise ValueError(f"unsupported meter {m!r}; expected one of {tuple(METERS)}")
    if req.force_bpm is not None and not (BPM_MIN <= int(req.force_bpm) <= BPM_MAX):
        raise ValueError("force_bpm outside 60..180")
    b0s, bpms = {}, {}
    for m in meters:
        b0 = meter_prior_bpm(req.tempo_prior_bpm, m)
        b0s[m] = b0
        if req.force_bpm is not None:
            bpms[m] = (int(req.force_bpm),)
        else:
            lo = max(BPM_MIN, math.ceil(b0 * (1 - req.prior_band) - 1e-9))
            hi = min(BPM_MAX, math.floor(b0 * (1 + req.prior_band) + 1e-9))
            bpms[m] = tuple(range(lo, hi + 1))
    return _Ctx(req.mode, sc.exact(pol.stretch_limit), sc.exact(pol.slew_limit), req.weights, b0s,
                req.prior_meter, meters, bpms, us_to_samples(req.duration_us))


def meter_prior_bpm(prior_quarter_bpm: float, meter: str) -> float:
    """The tempo prior is in quarter-note BPM; 6/8 counts dotted quarters, so its prior keeps the same 8th-note rate
    (x 2/3). Clamped to 60..180."""
    b = float(prior_quarter_bpm) * (Fraction(2, 3) if meter == "6/8" else 1)
    return float(min(max(b, BPM_MIN), BPM_MAX))


def _band(ctx) -> str:
    return ", ".join(f"{m} {ctx.bpms[m][0]}-{ctx.bpms[m][-1]} BPM" for m in ctx.meters if ctx.bpms[m])


def _node(h: GridHit, mode: str, is_zero: bool = False) -> _Node:
    mand = h.hit_class == "mandatory"
    tick_ok = mode == "precision" and (h.hit_class == "preferred" or h.snap == "subdivision")
    req_db = (h.snap in ("downbeat", "phrase") or (mode == "emotional" and not mand)
              or (mode == "scene_sync" and h.major))
    pref_db = h.major or h.kind in DOWNBEAT_PREF_KINDS
    if is_zero and req_db and not mand:       # a preferred hit at t=0 only prefers the downbeat
        req_db, pref_db = False, True
    return _Node(h, us_to_samples(h.t_us), tick_ok, req_db, pref_db, 1.0 if mand else float(h.weight))


def _min_gap_samples(ctx: _Ctx) -> int:
    """Necessary output gap between two anchors at ANY tempo/meter of the search (guaranteed-infeasible bound)."""
    g = min(Fraction(_gap_ticks(ctx.mode, *METERS[m]), METERS[m][1]) * SPM / max(ctx.bpms[m])
            for m in ctx.meters if ctx.bpms[m]) * (1 - ctx.L) - 2
    return max(MIN_SEGMENT_SAMPLES, math.floor(g))


def _classify(ctx, prefix, zero) -> str:
    """Which relaxation makes the infeasible prefix feasible (first match): anchor spacing -> DENSITY_CONFLICT,
    downbeat requirement -> DOWNBEAT_CONFLICT, slew (even with ramp points it failed) -> SLEW_LIMIT, else
    STRETCH_LIMIT (some interval needs a mean ratio outside the mode's stretch limit at every grid)."""
    for code, relax in ((DENSITY_CONFLICT, frozenset({"gap"})), (DOWNBEAT_CONFLICT, frozenset({"downbeat"}))):
        if _solve(ctx, prefix, zero, relax=relax)[0] is not None:
            return code
    if _search(ctx, prefix, zero, relax=frozenset({"slew"}))[0]:
        return SLEW_LIMIT
    return STRETCH_LIMIT


def _solve_top(ctx, nodes, zero, top):
    sols, _ = _search(ctx, nodes, zero, top=top)
    if sols:
        return sols
    rel, _ = _search(ctx, nodes, zero, relax=frozenset({"slew"}), top=RAMP_TOP)
    return _ramped(ctx, rel, nodes)[:top]


def _resolve_mandatory(ctx, mand: list, zero):
    """Isolate mandatory hits that make every grid impossible: the hit right after the longest feasible prefix
    (feasibility is monotone in the prefix; strict and slew-relaxed forward passes bound it, ramp-feasibility is
    binary-searched in between) is the culprit; repeat on the rest. Returns (placeable, [(node, code)])."""
    rest = list(mand)
    bad = []
    while rest:
        sol, ps, pr = _solve(ctx, rest, zero)
        if sol is not None:
            break
        lo, hi = ps, min(pr, len(rest) - 1)          # prefix of length lo is feasible
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _solve(ctx, rest[:mid], zero)[0] is not None:
                lo = mid
            else:
                hi = mid - 1
        culprit = rest[lo]
        bad.append((culprit, _classify(ctx, rest[:lo + 1], zero)))
        rest.pop(lo)
    return rest, bad


def plan_grid(req: GridRequest, *, alternatives: bool = True) -> GridPlan:
    ctx = _ctx_for(req)
    mode = req.mode
    hits = sorted(req.hits, key=lambda h: (h.t_us, h.id))
    if len({h.id for h in hits}) != len(hits):
        raise ValueError("hit ids must be unique")
    for h in hits:
        if h.hit_class not in ("mandatory", "preferred", "optional"):
            raise ValueError(f"unknown hit class {h.hit_class!r}")
    raw_conf = []           # (code, [hit ids], detail, anchor id)
    status0 = {}            # hit id -> (role, status, reason) for non-anchor hits decided before the search
    cand = []
    for h in hits:
        mand = h.hit_class == "mandatory"
        if h.t_us < 0 or h.t_us > req.duration_us:
            status0[h.id] = ("excluded", CONFLICT if mand else OUT_OF_CUE, "OUT_OF_CUE")
            if mand:
                raw_conf.append((OUT_OF_CUE_CONFLICT, [h.id], f"target {h.t_us} us outside cue [0, {req.duration_us}]",
                                 None))
            continue
        if h.hit_class == "optional":
            status0[h.id] = ("derived", None, "optional (not targeted)")
            continue
        if mode == "emotional" and not mand and h.kind not in EMOTIONAL_HIT_KINDS:
            status0[h.id] = ("excluded", EXCLUDED_BY_MODE, "Emotional targets climax/ending only")
            continue
        if 0 < us_to_samples(h.t_us) < MIN_SEGMENT_SAMPLES:
            status0[h.id] = ("derived", CONFLICT if mand else None, "SEGMENT_TOO_SHORT")
            if mand:
                raw_conf.append((SEGMENT_TOO_SHORT, [h.id], f"{h.t_us / 1000:.1f} ms after the cue start (< "
                                 f"{sc.MIN_RAMP_SPACING_S * 1000:.0f} ms): no warp segment can end here", None))
            continue
        cand.append(h)
    # t = 0 hit: the take start itself (mandatory first)
    zero = None
    zeros = [h for h in cand if us_to_samples(h.t_us) == 0]
    if zeros:
        zh = sorted(zeros, key=lambda h: (h.hit_class != "mandatory", -h.weight, h.id))[0]
        zero = _node(zh, mode, is_zero=True)
    gmin = _min_gap_samples(ctx)
    if zero is not None and zero.hit.hit_class != "mandatory" and any(
            h.hit_class == "mandatory" and 0 < us_to_samples(h.t_us) < gmin for h in cand):
        status0[zero.hit.id] = ("derived", None, "DENSITY: too close to a mandatory anchor at every tempo")
        zero = None
    for h in zeros:
        if zero is None or h.id != zero.hit.id:
            if h.hit_class == "mandatory":
                pass        # second mandatory hit at t = 0: density conflict below
            elif h.id not in status0:
                status0[h.id] = ("derived", None, "DENSITY: another hit is anchored at the cue start")
    mand_nodes, kept_t = [], ([0] if zero is not None else [])
    cluster = None
    for h in [h for h in cand if h.hit_class == "mandatory"]:
        if zero is not None and h.id == zero.hit.id:
            continue
        nd = _node(h, mode)
        last = kept_t[-1] if kept_t else None
        if last is not None and nd.t - last < gmin:
            if cluster is None:
                anchor_id = (zero.hit.id if (zero is not None and last == 0 and not mand_nodes)
                             else mand_nodes[-1].hit.id)
                cluster = [anchor_id, []]
                raw_conf.append(cluster)
            cluster[1].append(h.id)
            status0[h.id] = ("derived", CONFLICT, DENSITY_CONFLICT)
            continue
        cluster = None
        mand_nodes.append(nd)
        kept_t.append(nd.t)
    # finalise cluster conflicts
    fixed = []
    for c in raw_conf:
        if isinstance(c, list):
            beats = min(Fraction(_gap_ticks(mode, *METERS[m]), METERS[m][1]) for m in ctx.meters)
            fixed.append((DENSITY_CONFLICT, c[1], f"closer than {float(beats):g} beat(s) / "
                          f"{gmin / SR * 1000:.0f} ms to mandatory hit {c[0]} at every tempo in "
                          f"{_band(ctx)} (min anchor spacing)", c[0]))
        else:
            fixed.append(c)
    raw_conf = fixed
    # zero hit that is preferred but a mandatory hit is too close: handled like other preferred below
    pref_all = [h for h in cand if h.hit_class == "preferred" and not (zero is not None and h.id == zero.hit.id)]
    accepted_t = list(kept_t)
    pref_nodes = []
    for h in sorted(pref_all, key=lambda h: (-h.weight, h.t_us, h.id)):
        nd = _node(h, mode)
        if any(abs(nd.t - t) < gmin for t in accepted_t):
            status0[h.id] = ("derived", None, "DENSITY: too close to another anchor at every tempo")
            continue
        accepted_t.append(nd.t)
        pref_nodes.append(nd)
    pref_nodes.sort(key=lambda n: (n.t, n.hit.id))
    zero_is_mand = zero is not None and zero.hit.hit_class == "mandatory"

    # phase A
    phase = "A"
    all_nodes = sorted(mand_nodes + pref_nodes, key=lambda n: (n.t, n.hit.id))
    sol = _solve(ctx, all_nodes, zero)[0]
    chosen = all_nodes
    if sol is None:
        phase = "B"
        ok_mand, bad = _resolve_mandatory(ctx, mand_nodes, zero)
        for nd, code in bad:
            raw_conf.append((code, [nd.hit.id], _conf_detail(code, req, ctx), None))
            status0[nd.hit.id] = ("derived", CONFLICT, code)
        tops = _solve_top(ctx, ok_mand, zero, PHASE_B_TOP_COMBOS)
        if not tops and zero is not None and not zero_is_mand:
            status0[zero.hit.id] = ("derived", None, "not anchorable together with the mandatory hits")
            zero = None
            tops = _solve_top(ctx, ok_mand, zero, PHASE_B_TOP_COMBOS)
        best = None
        for s in tops:
            combo = {(s.b, s.meter, s.P)}
            cur_nodes, cur = list(ok_mand), s
            for p in sorted(pref_nodes, key=lambda n: (-n.w, n.t, n.hit.id)):
                trial = sorted(cur_nodes + [p], key=lambda n: (n.t, n.hit.id))
                r = _solve(ctx, trial, zero, combos=combo, ramp_top=1)[0]
                if r is not None:
                    cur_nodes, cur = trial, r
            score = (-round(sum(n.w for n in cur_nodes if n.hit.hit_class == "preferred"), 9),) + cur.key
            if best is None or score < best[0]:
                best = (score, cur, cur_nodes)
        if best is not None:
            sol, chosen = best[1], best[2]
        else:
            sol, chosen = None, []
        ids = {n.hit.id for n in chosen}
        for p in pref_nodes:
            if p.hit.id not in ids:
                status0[p.hit.id] = ("derived", None, "not anchorable together with the mandatory hits")
    plan = _build(req, ctx, sol, chosen, zero, hits, status0, raw_conf, phase)
    if alternatives and plan.conflicts:
        plan = replace(plan, conflicts=tuple(_with_alternatives(req, plan, c) for c in plan.conflicts))
    return plan


def _conf_detail(code: str, req: GridRequest, ctx: _Ctx) -> str:
    band = _band(ctx)
    pol = sc.policy_for(req.mode)
    return {
        DENSITY_CONFLICT: f"too close to neighbouring mandatory hits for the {req.mode} anchor spacing at every grid in "
                          f"{band}",
        DOWNBEAT_CONFLICT: f"cannot be on a required downbeat together with earlier mandatory hits ({band})",
        SLEW_LIMIT: f"needs a tempo step above the {pol.slew_limit * 100:g} % slew limit at every grid in {band}, "
                    "even with ramp points",
        STRETCH_LIMIT: f"needs a stretch above the {pol.stretch_limit * 100:g} % {req.mode} limit ({band})",
    }.get(code, code)


def _build(req, ctx, sol, chosen, zero, hits, status0, raw_conf, phase) -> GridPlan:
    mode = req.mode
    fps = float(req.fps)
    frame_ms = 1000.0 / fps
    conflicts = []
    hit_conf = {}
    for k, (code, ids, detail, anchor) in enumerate(raw_conf):
        cid = f"{req.cue_id}.c{k + 1}"
        conflicts.append(Conflict(cid, code, tuple(ids), detail, anchor))
        for i in ids:
            hit_conf[i] = cid
    if sol is None:          # nothing placeable at all (no grid even without preferred hits)
        pl = []
        for h in hits:
            mand = h.hit_class == "mandatory"
            if mand and h.id not in hit_conf:
                cid = f"{req.cue_id}.c{len(conflicts) + 1}"
                conflicts.append(Conflict(cid, STRETCH_LIMIT, (h.id,), _conf_detail(STRETCH_LIMIT, req, ctx)))
                hit_conf[h.id] = cid
            pl.append(Placement(h.id, h.hit_class, h.kind, h.t_us, "derived", CONFLICT if mand else OFF_GRID,
                                None, None, None, None, None, None, None, None, None,
                                tolerance_ms(mode, h.hit_class, fps), False, "no grid", hit_conf.get(h.id)))
        return GridPlan(req.cue_id, mode, False, None, None, None, None, None, None, None, (), None, (), (), (), 0.0,
                        0.0, (), tuple(pl), tuple(conflicts), (), (), None, {}, {"phase": phase}, fps, frame_ms,
                        sc.config_hash(), ("no feasible grid in the search space",))
    b, meter, P = sol.b, sol.meter, sol.P
    bpb, sub = METERS[meter]
    BT, Pt = bpb * sub, P * sub
    X = sol.ins[1] if sol.ins else None
    spt = Fraction(SPM, b * sub)
    if sol.warp is not None:
        music, video = list(sol.warp[0]), list(sol.warp[1])
    else:
        music = [0] + [tick_sample(q, b, sub) for q in sol.ticks]
        video = [0] + [n.t for n in chosen]
    viol = check_warp(music, video, float(ctx.L), float(ctx.S))
    if viol:
        raise RuntimeError(f"grid planner produced a policy-violating warp: {[v.to_dict() for v in viol]}")
    for q, n in zip(sol.ticks, chosen):        # every anchor is an exact breakpoint of the warp
        k = video.index(n.t)
        if music[k] != tick_sample(q, b, sub):
            raise RuntimeError(f"anchor {n.hit.id} is not a warp breakpoint")
    ratios = [Fraction(video[k + 1] - video[k], music[k + 1] - music[k]) for k in range(len(music) - 1)]
    slews = [abs(ratios[k] / ratios[k - 1] - 1) for k in range(1, len(ratios))]
    anchor_tick = {n.hit.id: (q, video.index(n.t) - 1) for n, q in zip(chosen, sol.ticks)}
    if zero is not None:
        anchor_tick[zero.hit.id] = (0, -1)
    unit_derived = 1 if mode == "precision" else sub

    def place_tick(q):
        bar, pos = _bar_pos(q, Pt, BT, sub, X)
        return bar, pos

    pl = []
    for h in hits:
        tol = tolerance_ms(mode, h.hit_class, fps)
        if h.id in anchor_tick:
            q, k = anchor_tick[h.id]
            pred = warp_forward(music, video, q * spt)
            bar, pos = place_tick(q)
            err = float(pred * 1_000_000 / SR - h.t_us) / 1000.0
            ratio = float(ratios[k]) if k >= 0 else None
            pl.append(Placement(h.id, h.hit_class, h.kind, h.t_us, "anchor", ANCHORED if abs(err) <= tol else OFF_GRID,
                                q, q / sub, bar, pos / sub, q % sub == 0, pos == 0 and bar >= 0, ratio,
                                float(pred * 1_000_000 / SR), err, tol, abs(err) <= tol, None, hit_conf.get(h.id)))
            continue
        role, st, reason = status0.get(h.id, ("derived", None, None))
        if st == OUT_OF_CUE or reason == "OUT_OF_CUE":
            pl.append(Placement(h.id, h.hit_class, h.kind, h.t_us, "excluded", st, None, None, None, None, None, None,
                                None, None, None, tol, False, reason, hit_conf.get(h.id)))
            continue
        v = Fraction(h.t_us * SR, 1_000_000)
        mpos = warp_inverse(music, video, v)
        q = max(0, _round_half_up(mpos / (spt * unit_derived)) * unit_derived)
        pred = warp_forward(music, video, q * spt)
        err = float(pred * 1_000_000 / SR - h.t_us) / 1000.0
        ok = abs(err) <= tol
        if st is None:
            st = ON_GRID if ok else OFF_GRID
        bar, pos = place_tick(q)
        pl.append(Placement(h.id, h.hit_class, h.kind, h.t_us, role, st, q, q / sub, bar, pos / sub, q % sub == 0,
                            pos == 0 and bar >= 0, None, float(pred * 1_000_000 / SR), err, tol, ok, reason,
                            hit_conf.get(h.id)))
    # duration / bars
    rL = ratios[-1] if ratios else Fraction(1)
    m_end = Fraction(music[-1]) + (ctx.D - video[-1]) / rL
    end_tick = m_end / spt
    bars = _bar_starts(Pt, BT, sub, X, end_tick)
    full_bars = sum(1 for s, ln in bars if not (Pt > 0 and s == 0 and ln == Pt))
    total_ticks = bars[-1][0] + bars[-1][1]
    req_s = max(MIN_REQUEST_S, round(float(total_ticks * spt) / SR + PAD_S, 6))
    ins = None
    if X is not None:
        ins = {"tick": X, "bar": _bar_pos(X, Pt, BT, sub, X)[0], "meter": "2/4"}
    # resolution: bar line nearest the cue end
    cands = [s for s, _ in bars] + [total_ticks]
    rq = min(cands, key=lambda s: (abs(s - end_tick), s))
    r_us = float(warp_forward(music, video, rq * spt) * 1_000_000 / SR)
    resolution = {"tick": rq, "bar": _bar_pos(rq, Pt, BT, sub, X)[0], "output_us": r_us,
                  "offset_from_end_ms": (r_us - req.duration_us) / 1000.0,
                  "end_on_bar_line": abs(r_us - req.duration_us) / 1000.0 <= frame_ms}
    phrases, dyn, pnotes = _phrases(req, mode, music, video, spt, bars, Pt, BT, sub, X, pl)
    cost = {"total": sol.cost, "dp": sol.dp_cost, "combo": sol.combo_cost,
            "weights": dict(req.weights.__dict__)}
    search = {"phase": phase, "bpm_range": {m: [ctx.bpms[m][0], ctx.bpms[m][-1]] for m in ctx.meters}, "meters": list(ctx.meters),
              "window_beats": SEARCH_WINDOW_BEATS, "anchors": len(chosen) + (1 if zero is not None else 0),
              "ramp_points": len(music) - 1 - len(chosen), "ramped": sol.warp is not None}
    mand = [p for p in pl if p.hit_class == "mandatory"]
    feasible = all(p.role == "anchor" for p in mand)
    notes = list(pnotes)
    if 0 < req.duration_us < MIN_CUE_S * 1e6:
        notes.append(f"cue shorter than {MIN_CUE_S:g} s minimum cue length")
    return GridPlan(req.cue_id, mode, feasible, b, meter, bpb, sub, P, ins, full_bars, tuple(bars), req_s,
                    tuple(music), tuple(video), tuple(float(r) for r in ratios),
                    round(max([float(abs(r - 1)) for r in ratios] or [0.0]) * 100, 6),
                    round(max([float(s) for s in slews] or [0.0]) * 100, 6), tuple(viol), tuple(pl),
                    tuple(conflicts), phrases, dyn, resolution, cost, search, fps, frame_ms, sc.config_hash(),
                    tuple(notes))


# ---------------------------------------------------------------- phrases / dynamics -------------------------------
def _phrases(req, mode, music, video, spt, bars, Pt, BT, sub, X, placements):
    """Phrase map (4-bar phrases, Emotional 8 then 4) with forced phrase starts on scene boundaries, major / recipe
    downbeat anchors and after an inserted bar; crescendo of 2-4 bars into the climax downbeat; diminuendo of up to 2
    bars before a fade_out_in phrase start."""
    full = [(s, ln) for s, ln in bars if not (Pt > 0 and s == 0 and ln == Pt)]
    notes = []
    if not full:
        return (), (), ("no full bar in the cue",)
    starts = [s for s, _ in full]

    def us_of(q):
        return float(warp_forward(music, video, q * spt) * 1_000_000 / SR)

    def bar_near(t_us):
        m = warp_inverse(music, video, Fraction(t_us * SR, 1_000_000)) / spt
        k = min(range(len(starts)), key=lambda i: (abs(starts[i] - m), i))
        ln = full[k][1]
        return k if abs(starts[k] - m) * 2 <= ln else None

    forced = {0: None}
    rec_at = {}
    for t, r in req.boundary_recipes:
        k = bar_near(t)
        if k is not None:
            rec_at[k] = r
    for t in req.scene_boundaries_us:
        k = bar_near(t)
        if k is not None:
            forced.setdefault(k, None)
    hits = {h.id: h for h in req.hits}
    for p in placements:
        if p.role == "anchor" and p.on_downbeat and p.bar is not None and p.bar >= 0:
            h = hits[p.hit_id]
            if h.major or h.recipe or h.kind in DOWNBEAT_PREF_KINDS:
                forced.setdefault(p.bar, None)
                if h.recipe:
                    rec_at.setdefault(p.bar, h.recipe)
    if X is not None:
        xb = _bar_pos(X, Pt, BT, sub, X)[0]
        if xb + 1 < len(full):
            forced.setdefault(xb + 1, None)
    fs = sorted(k for k in forced if 0 <= k < len(full))
    phrases = []
    sizes = (8, 4) if mode == "emotional" else (4,)
    for a, b_ in zip(fs, fs[1:] + [len(full)]):
        n = b_ - a
        chunks = []
        for sz in sizes:
            while n - sum(chunks) >= sz:
                chunks.append(sz)
        rem = n - sum(chunks)
        reg = [True] * len(chunks)
        if rem == 1 and chunks:
            chunks[-1] += 1
            reg[-1] = False
        elif rem:
            chunks.append(rem)
            reg.append(False)
        s = a
        for ln, rg in zip(chunks, reg):
            phrases.append(Phrase(s, ln, us_of(starts[s]), rec_at.get(s), rg))
            s += ln
    dyn = []
    climax = req.climax_us
    if climax is None:
        cl = [p for p in placements if p.kind == "climax" and p.role == "anchor"]
        if cl:
            climax = max(cl, key=lambda p: (hits[p.hit_id].weight, -p.target_us)).target_us
    if climax is not None and 0 <= climax <= req.duration_us:
        k = bar_near(climax)
        if k is None:
            notes.append("climax not near a bar line: no crescendo planned")
        elif k < 2:
            notes.append("CRESCENDO_TOO_EARLY: climax within the first 2 bars")
        else:
            n = min(4, k)
            dyn.append(Dynamics("crescendo", k - n, k, us_of(starts[k - n]), us_of(starts[k]), 4.0, "build"))
    for ph in phrases:
        if ph.recipe == "fade_out_in" and ph.start_bar >= 1:
            a = max(0, ph.start_bar - 2)
            dyn.append(Dynamics("diminuendo", a, ph.start_bar, us_of(starts[a]), us_of(starts[ph.start_bar]), -4.0,
                                "fade"))
    return tuple(phrases), tuple(dyn), tuple(notes)


# ---------------------------------------------------------------- alternatives ------------------------------------
def _cluster_fill(req, plan, anchor_id, ids):
    a = plan.placement(anchor_id)
    if a.role != "anchor":
        return None
    bpb, sub = plan.beats_per_bar, plan.ticks_per_beat
    k = list(plan.warp_video).index(us_to_samples(a.target_us)) if us_to_samples(a.target_us) in plan.warp_video else 0
    rs = plan.planned_ratios
    r = rs[k] if k < len(rs) else (rs[-1] if rs else 1.0)      # ratio of the segment leaving the anchor
    beat_us = 60e6 / plan.gen_bpm * r
    divs = (4, 3) if sub == 2 else (6, 3)
    best = None
    for d in divs:
        errs = []
        for i in ids:
            h = plan.placement(i)
            dt = h.target_us - a.target_us
            n = max(1, round(dt / (beat_us / d)))
            errs.append((i, n, (a.target_us + n * beat_us / d - h.target_us) / 1000.0, h.tolerance_ms))
        m = max(abs(e[2]) for e in errs)
        if best is None or m < best[0]:
            best = (m, d, errs)
    m, d, errs = best
    return {"division_per_beat": d, "figure": {4: "16ths", 3: "triplet 8ths", 6: "16ths (6/8)"}[d],
            "per_hit": [{"hit_id": i, "steps_after_anchor": n, "predicted_error_ms": round(e, 3),
                         "tolerance_ms": round(t, 3), "within_tolerance": abs(e) <= t} for i, n, e, t in errs],
            "max_abs_error_ms": round(m, 3), "layer": "accent", "requires_accent_ok": True}


def _alt_tempo_cluster(req, plan, anchor_id, ids):
    a = plan.placement(anchor_id)
    best = None
    for meter in METERS:
        sub = METERS[meter][1]
        for b in range(BPM_MIN, BPM_MAX + 1):
            tick_us = 60e6 / (b * sub)
            errs = []
            for i in ids:
                h = plan.placement(i)
                dt = h.target_us - a.target_us
                n = round(dt / tick_us)
                errs.append(abs(dt - n * tick_us) / 1000.0 if n >= 1 else INF)
            if all(e <= plan.placement(i).tolerance_ms for e, i in zip(errs, ids)):
                b0 = meter_prior_bpm(req.tempo_prior_bpm, meter)
                key = (round(max(errs), 6), round(abs(b - b0) / b0, 9), b, meter)
                if best is None or key < best[0]:
                    best = (key, b, meter)
    if best is None:
        return None
    _, b, meter = best
    p2 = plan_grid(replace(req, force_bpm=b, force_meter=meter), alternatives=False)
    return {"bpm": b, "meter": meter}, _plan_summary(p2, ids)


def _plan_summary(p: GridPlan, focus=()) -> dict:
    mand = [x for x in p.placements if x.hit_class == "mandatory"]
    pref = [x for x in p.placements if x.hit_class == "preferred"]
    return {"feasible": p.feasible, "gen_bpm": p.gen_bpm, "meter": p.meter, "cost": p.cost.get("total"),
            "mandatory_anchored": sum(1 for x in mand if x.role == "anchor"), "mandatory_total": len(mand),
            "preferred_on_grid": sum(1 for x in pref if x.on_grid), "preferred_total": len(pref),
            "conflicts": len(p.conflicts),
            "focus": [{"hit_id": x.hit_id, "role": x.role, "predicted_error_ms": x.predicted_error_ms,
                       "on_grid": x.on_grid} for x in p.placements if x.hit_id in set(focus)]}


def _alt_split(req, ts_us: int):
    if not (0 < ts_us < req.duration_us):
        return None
    left = tuple(h for h in req.hits if h.t_us < ts_us)
    right = tuple(replace(h, t_us=h.t_us - ts_us) for h in req.hits if h.t_us >= ts_us)
    pl = plan_grid(replace(req, cue_id=req.cue_id + "a", duration_us=ts_us, hits=left, climax_us=None,
                           scene_boundaries_us=(), boundary_recipes=()), alternatives=False)
    pr = plan_grid(replace(req, cue_id=req.cue_id + "b", duration_us=req.duration_us - ts_us, hits=right,
                           climax_us=None, scene_boundaries_us=(), boundary_recipes=()), alternatives=False)
    change = (abs(pr.gen_bpm / pl.gen_bpm - 1) * 100) if (pl.gen_bpm and pr.gen_bpm) else None
    return ({"split_at_us": ts_us},
            {"left": _plan_summary(pl), "right": _plan_summary(pr),
             "composed_tempo_change_pct": round(change, 4) if change is not None else None,
             "min_cue_length_ok": ts_us >= MIN_CUE_S * 1e6 and req.duration_us - ts_us >= MIN_CUE_S * 1e6,
             "both_feasible": pl.feasible and pr.feasible})


def _with_alternatives(req: GridRequest, plan: GridPlan, c: Conflict) -> Conflict:
    alts = []

    def add(kind, desc, params, pred):
        alts.append(Alternative(f"{c.id}.alt{len(alts) + 1}", kind, desc, params, pred))

    ids = list(c.hit_ids)
    first_t = min(plan.placement(i).target_us for i in ids)
    if c.code == DENSITY_CONFLICT and c.anchor_hit_id:
        fill = _cluster_fill(req, plan, c.anchor_hit_id, ids)
        if fill is not None:
            add("ALT_CLUSTER_FILL", f"keep {c.anchor_hit_id} on the grid; cover the cluster with a {fill['figure']} "
                "fill from the accent layer ending on the next beat (per-hit predicted error listed)",
                {"anchor_hit_id": c.anchor_hit_id, "hit_ids": ids}, fill)
        t = _alt_tempo_cluster(req, plan, c.anchor_hit_id, ids)
        if t is not None:
            add("ALT_TEMPO", f"generate at {t[0]['bpm']} BPM {t[0]['meter']}: the cluster spacing matches its "
                "subdivision; cost to the other hits shown", t[0], t[1])
    elif c.code in (STRETCH_LIMIT, SLEW_LIMIT, DOWNBEAT_CONFLICT):
        if req.force_bpm is None and req.prior_band < 1.0:
            p2 = plan_grid(replace(req, prior_band=1.0, meters=tuple(METERS)), alternatives=False)
            if all(p2.placement(i).role == "anchor" for i in ids):
                add("ALT_TEMPO", f"leave the tempo prior: {p2.gen_bpm} BPM {p2.meter} anchors the hit(s)",
                    {"bpm": p2.gen_bpm, "meter": p2.meter}, _plan_summary(p2, ids))
        if c.code == DOWNBEAT_CONFLICT:
            add("ALT_SNAP_BEAT", "allow the hit on any beat instead of a downbeat (user action)",
                {"hit_ids": ids, "snap": "beat"}, {})
    if c.code == SEGMENT_TOO_SHORT:
        h = plan.placement(ids[0])
        add("ALT_MOVE_CUE_START", "move the cue boundary onto the hit so it becomes the opening downbeat (user action)",
            {"hit_id": ids[0], "new_cue_start_offset_us": h.target_us}, {})
    elif c.code == OUT_OF_CUE_CONFLICT:
        add("ALT_MOVE_TO_CUE", "assign the hit to the cue that contains its target time (user action)",
            {"hit_ids": ids}, {})
    else:
        s = _alt_split(req, first_t)
        if s is not None:
            add("ALT_SPLIT_CUE", f"start a new cue at {first_t / 1e6:.3f} s (composed tempo change reported)", s[0],
                s[1])
    add("ALT_RECLASSIFY", "suggest reclassifying the listed hit(s) as preferred; never applied automatically",
        {"hit_ids": ids, "to": "preferred"}, {})
    return replace(c, alternatives=tuple(alts))


# ---------------------------------------------------------------- preflight ---------------------------------------
def preflight(req: GridRequest, *, events_per_minute_cap: Optional[float] = None) -> PreflightReport:
    """CPU preflight before any GPU call: grid plan + typed conflicts with computed alternatives. Never reclassifies,
    never drops a mandatory hit: every mandatory hit is either anchored or in a blocking conflict."""
    plan = plan_grid(req, alternatives=True)
    mand_ids = {h.id for h in req.hits if h.hit_class == "mandatory"}
    blocking = tuple(c for c in plan.conflicts if mand_ids & set(c.hit_ids))
    for h in req.hits:
        if h.hit_class == "mandatory":
            p = plan.placement(h.id)
            assert p.role == "anchor" or p.conflict_id is not None, f"mandatory hit {h.id} silently dropped"
    anchored = [p for p in plan.placements if p.role == "anchor"]
    summary = {"mandatory_total": len(mand_ids),
               "mandatory_anchored": sum(1 for p in anchored if p.hit_class == "mandatory"),
               "preferred_total": sum(1 for h in req.hits if h.hit_class == "preferred"),
               "preferred_anchored": sum(1 for p in anchored if p.hit_class == "preferred"),
               "preferred_on_grid": sum(1 for p in plan.placements if p.hit_class == "preferred" and p.on_grid),
               "gen_bpm": plan.gen_bpm, "meter": plan.meter, "requested_duration_s": plan.requested_duration_s}
    if events_per_minute_cap is not None:
        epm = len(anchored) / (req.duration_us / 60e6)
        summary["anchored_events_per_minute"] = round(epm, 3)
        summary["events_per_minute_cap"] = events_per_minute_cap
        summary["density_cap_exceeded"] = epm > events_per_minute_cap
    return PreflightReport(req.cue_id, req.mode, not blocking, blocking, plan.conflicts, plan, summary)
