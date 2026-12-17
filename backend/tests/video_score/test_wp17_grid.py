"""WP-17 grid-first cue planning: density/recipes, tempo/meter/pickup grid planner, preflight conflicts, phrases.

FIXTURE (maths only): every hit set here is synthetic; nothing is audio, nothing is AI output, nothing measures music.
These tests prove planner properties (optimality on small cases vs an independent brute force, policy compliance via
sync.policy.check_warp, honest on-grid claims, typed conflicts, determinism). They are NOT synchronisation evidence.
"""
from __future__ import annotations

import itertools
import json
import math
import random
import time
from fractions import Fraction
from types import SimpleNamespace

import pytest

from app.video_score import scoring_config as sc
from app.video_score.arrange import density as dn
from app.video_score.arrange import grid as g
from app.video_score.sync.policy import check_warp

EVIDENCE = "FIXTURE"
SR = 48000


def H(i, t_s, cls="mandatory", **kw):
    return g.GridHit(str(i), int(round(t_s * 1e6)), cls, **kw)


def req(hits, mode="precision", fps=25.0, bpm=120, dur_s=None, **kw):
    dur = int(round((dur_s if dur_s is not None else max([h.t_us for h in hits] + [0]) / 1e6 + 4.0) * 1e6))
    return g.GridRequest("c1", dur, tuple(hits), mode, fps, bpm, **kw)


def fwd(music, video, m):
    """Independent piecewise-linear evaluation (tail holds the last ratio)."""
    m = Fraction(m)
    if len(music) == 1:
        return Fraction(video[0]) + m - music[0]
    k = 0
    while k < len(music) - 2 and m > music[k + 1]:
        k += 1
    return Fraction(video[k]) + (m - music[k]) * Fraction(video[k + 1] - video[k], music[k + 1] - music[k])


def pred_us(plan, tick):
    spt = Fraction(SR * 60, plan.gen_bpm * plan.ticks_per_beat)
    return fwd(plan.warp_music, plan.warp_video, tick * spt) * 1_000_000 / SR


def assert_policy(plan):
    p = sc.policy_for(plan.mode)
    assert check_warp(plan.warp_music, plan.warp_video, p.stretch_limit, p.slew_limit) == []
    assert plan.policy_violations == ()


def assert_honest(plan, req_):
    """Never claims a hit on grid when it is not; mandatory never silently dropped; alternatives never applied."""
    conf = {c.id: c for c in plan.conflicts}
    for h in req_.hits:
        p = plan.placement(h.id)
        assert p.hit_class == h.hit_class                     # the planner never reclassifies
        if p.on_grid:
            assert p.tick is not None
            err_ms = float(pred_us(plan, p.tick) - h.t_us) / 1000.0
            assert abs(err_ms) <= p.tolerance_ms + 1e-9
            assert abs(err_ms - p.predicted_error_ms) < 1e-6
        if p.tick is not None and p.predicted_error_ms is not None and abs(p.predicted_error_ms) > p.tolerance_ms:
            assert not p.on_grid
        if h.hit_class == "mandatory":
            if p.role == "anchor":
                assert p.on_grid and p.status == g.ANCHORED
                assert p.on_beat or h.snap == "subdivision"
                if h.snap in ("downbeat", "phrase"):
                    assert p.on_downbeat
            else:
                assert p.conflict_id in conf and h.id in conf[p.conflict_id].hit_ids
    for c in plan.conflicts:
        assert c.alternatives, c
        assert all(a.auto_applied is False for a in c.alternatives)
        assert c.alternatives[-1].kind == "ALT_RECLASSIFY"
    assert plan.feasible == all(plan.placement(h.id).role == "anchor" for h in req_.hits if h.hit_class == "mandatory")


# ------------------------------------------------------------------ density.py -------------------------------------
def test_fixture_transition_importance_formula():
    tr = dn.Transition(0, "cut", 0.5, -0.4, 0.5, True)
    assert dn.transition_importance(tr) == pytest.approx(0.4 * 0.5 + 0.3 * 0.4 + 0.2 * 0.5 + 0.1)
    assert dn.transition_importance(dn.Transition(0, "cut", 0.0, hit_class="mandatory")) == 1.0
    assert dn.transition_importance(dn.Transition(0, "cut", 1.0, 1.0, 1.0, True)) == 1.0


def test_fixture_recipe_scoring_by_type_and_mode():
    big = dn.Transition(0, "cut", 1.0, 0.8, 1.0)
    assert dn.score_recipes(big, "precision")[0].recipe == "cut_hit"
    emo = dn.score_recipes(big, "emotional")
    assert emo[0].recipe != "cut_hit" and [s for s in emo if s.recipe == "cut_hit"][0].score == 0.0
    assert dn.score_recipes(dn.Transition(0, "dissolve", 0.9), "scene_sync")[0].recipe == "dissolve_swell"
    assert dn.score_recipes(dn.Transition(0, "fade", 0.9), "emotional")[0].recipe == "fade_out_in"
    assert dn.score_recipes(dn.Transition(0, "cut", 0.05), "precision")[0].recipe == "hold"
    plans = dn.plan_transitions([dn.Transition(2_000_000, "cut", 0.9, 0.5, 0.5), dn.Transition(1_000_000, "cut", 0.1)],
                                "scene_sync")
    assert [p.t_us for p in plans] == [1_000_000, 2_000_000] and plans[1].major and not plans[0].major
    with pytest.raises(ValueError):
        dn.score_recipes(big, "nope")


def test_fixture_transitions_from_scenes():
    sc_ = [SimpleNamespace(idx=0, start_us=0, end_us=2_000_000, boundary_type="start", boundary_conf=1.0,
                           motion_peak=2.0, vlm_intensity=0.2),
           SimpleNamespace(idx=1, start_us=2_000_000, end_us=5_000_000, boundary_type="cut", boundary_conf=0.8,
                           motion_peak=4.0, vlm_intensity=0.9),
           SimpleNamespace(idx=2, start_us=5_000_000, end_us=8_000_000, boundary_type="dissolve", boundary_conf=0.6,
                           motion_peak=None, vlm_intensity=None)]
    trs = dn.transitions_from_scenes(sc_, hit_class_at_us={5_000_000: "mandatory"})
    assert [t.t_us for t in trs] == [2_000_000, 5_000_000]
    assert trs[0].intensity_delta == pytest.approx(0.7) and trs[0].motion_peak_norm == 1.0
    assert trs[1].intensity_delta == 0.0 and dn.transition_importance(trs[1]) == 1.0


def test_fixture_density_classes_and_tempo_prior():
    assert dn.density_class_of(dn.visual_density(0.0, 0.2)) == "sparse"
    assert dn.density_class_of(dn.visual_density(0.25, 0.3)) == "moderate"
    assert dn.density_class_of(dn.visual_density(0.6, 0.5)) == "driving"
    tp = dn.tempo_prior("driving", 1.0)
    assert tp.lo <= tp.bpm <= tp.hi and tp.events_per_bar_cap == 8
    assert tp.events_per_minute_cap == pytest.approx(8 * tp.bpm / 4)
    assert dn.tempo_prior("sparse", 0.0).bpm == 64 and dn.tempo_prior("sparse", 0.5).bpm == 72
    assert dn.tempo_prior("moderate", 0.5, "3/4").events_per_minute_cap == pytest.approx(4 * 100 / 3)
    scenes = [SimpleNamespace(start_us=k * 1_000_000, end_us=(k + 1) * 1_000_000, boundary_type="cut" if k else "start",
                              motion_mean=1.0, motion_peak=2.0, vlm_intensity=0.5) for k in range(10)]
    est = dn.estimate_density(scenes, 0, 10_000_000)
    assert est.cuts_per_s == pytest.approx(0.9) and est.motion_norm == pytest.approx(0.5)
    assert est.density_class == "driving" and "percussion" in est.caption_hint
    assert dn.density_mismatch("sparse", 9.0, "precision")["suggest_regeneration"] is True
    m = dn.density_mismatch("sparse", 9.0, "emotional")
    assert m["suggest_regeneration"] is True and m["automatic"] is False
    assert dn.density_mismatch("moderate", 1.0, "precision")["suggest_regeneration"] is False


# ------------------------------------------------------------------ exact helpers ----------------------------------
def test_fixture_tick_sample_rounding_and_tolerances():
    assert g.tick_sample(1, 120, 2) == 12000 and g.tick_sample(2, 120, 2) == 24000
    assert g.tick_sample(1, 7 * 9, 2) == math.floor(Fraction(2_880_000, 126) + Fraction(1, 2))
    assert g.center_tick(12000, 120, 2) == 1 and g.center_tick(17999, 120, 2) == 1 and g.center_tick(18000, 120, 2) == 2
    assert g.tolerance_ms("precision", "mandatory", 24) == 40.0
    assert g.tolerance_ms("precision", "mandatory", 30) == pytest.approx(1000 / 30)
    assert g.tolerance_ms("precision", "preferred", 25) == pytest.approx(60.0)
    assert g.tolerance_ms("scene_sync", "mandatory", 25) == pytest.approx(80.0)
    assert g.tolerance_ms("emotional", "preferred", 25) == 250.0


# ------------------------------------------------------------------ brute force ------------------------------------
def brute_force(r: g.GridRequest):
    """Independent exhaustive search over the documented space (anchors-only warps). Returns min total cost."""
    p = sc.policy_for(r.mode)
    w = r.weights
    hits = sorted([h for h in r.hits if h.t_us > 0], key=lambda h: h.t_us)
    zero = [h for h in r.hits if h.t_us == 0]
    assert len(zero) <= 1
    best = math.inf
    for mi, meter in enumerate(r.meters):
        bpb, sub = g.METERS[meter]
        BT = bpb * sub
        b0 = g.meter_prior_bpm(r.tempo_prior_bpm, meter)
        lo = max(60, math.ceil(b0 * (1 - r.prior_band) - 1e-9))
        hi = min(180, math.floor(b0 * (1 + r.prior_band) + 1e-9))
        gap = {"precision": sub, "scene_sync": BT, "emotional": 2 * BT}[r.mode]
        for b in range(lo, hi + 1):
            combo = w.tempo_prior * abs(b - b0) / b0 + (w.meter_change if meter != r.prior_meter else 0.0)
            cand = []
            for h in hits:
                t = g.us_to_samples(h.t_us)
                c = g.center_tick(t, b, sub)
                tick_ok = r.mode == "precision" and (h.hit_class == "preferred" or h.snap == "subdivision")
                cand.append([q for q in range(c - 2 * sub, c + 2 * sub + 1) if q >= 1 and (tick_ok or q % sub == 0)])
            for qs in itertools.product(*cand):
                music = [0] + [g.tick_sample(q, b, sub) for q in qs]
                video = [0] + [g.us_to_samples(h.t_us) for h in hits]
                if any(music[k + 1] <= music[k] for k in range(len(music) - 1)):
                    continue
                if check_warp(music, video, p.stretch_limit, p.slew_limit):
                    continue
                if any(video[k + 1] - video[k] < g.MIN_SEGMENT_SAMPLES for k in range(len(video) - 1)):
                    continue
                prev = [0] + list(qs)
                if any(prev[k + 1] - prev[k] < gap for k in range(0 if zero else 1, len(qs))):
                    continue
                r_ = [Fraction(video[k + 1] - video[k], music[k + 1] - music[k]) for k in range(len(music) - 1)]
                base = sum(math.log(x) ** 2 for x in r_)
                base += w.slew * sum(math.log(r_[k] / r_[k - 1]) ** 2 for k in range(1, len(r_)))
                for P in range(bpb):
                    Pt = P * sub
                    ins_opts = [None]
                    if r.mode == "precision" and meter in g.INSERT_METERS:
                        ins_opts += list(range(1, len(qs) + 1))
                    for s in ins_opts:
                        if s is not None:
                            qa, qb = prev[s - 1], prev[s]
                            xl = (qb - 2 * sub) - ((qb - 2 * sub - Pt) % BT)
                            if xl < max(qa, Pt):
                                continue
                        cost = base + combo + (w.irregular_bar if s is not None else 0.0)
                        ok = True
                        nodes = [(0, zero[0])] if zero else []
                        nodes += list(zip(qs, hits))
                        for k, (q, h) in enumerate(nodes):
                            after = s is not None and (k if zero else k + 1) >= s
                            db = ((q - Pt - 2 * sub) % BT == 0 and q >= Pt + 2 * sub) if after else (q - Pt) % BT == 0
                            mand = h.hit_class == "mandatory"
                            req_db = h.snap in ("downbeat", "phrase") or (r.mode == "emotional" and not mand) or \
                                (r.mode == "scene_sync" and h.major)
                            pref_db = h.major or h.kind in g.DOWNBEAT_PREF_KINDS
                            if h.t_us == 0 and req_db and not mand:
                                req_db, pref_db = False, True
                            if req_db and not db:
                                ok = False
                                break
                            wt = 1.0 if mand else h.weight
                            if pref_db and not db:
                                cost += w.downbeat_miss * wt
                            tick_ok = r.mode == "precision" and (h.hit_class == "preferred" or h.snap == "subdivision")
                            if tick_ok and q % sub:
                                cost += w.subdivision
                        if ok:
                            best = min(best, cost)
    return best


CASES = [
    ("precision", [H("a", 0.0, major=True), H("b", 2.02), H("c", 3.27, "preferred", weight=0.8), H("d", 4.51)]),
    ("precision", [H("a", 1.5, snap="downbeat"), H("b", 3.5, "preferred"), H("c", 5.51, snap="downbeat")]),
    ("scene_sync", [H("a", 0.0), H("b", 2.02, major=True), H("c", 4.03)]),
    ("emotional", [H("a", 2.0, "preferred", kind="climax"), H("b", 6.1, "mandatory")]),
    ("precision", [H("a", 0.0, snap="downbeat"), H("b", 3.0, snap="downbeat")]),       # needs the 2/4 bar
]


@pytest.mark.parametrize("mode,hits", CASES)
def test_fixture_dp_optimal_vs_brute_force(mode, hits):
    r = req(hits, mode, bpm=120, prior_band=0.03)
    plan = g.plan_grid(r, alternatives=False)
    bf = brute_force(r)
    assert math.isfinite(bf), "case must be feasible anchors-only"
    assert plan.search["phase"] == "A" and not plan.search["ramped"]
    assert plan.cost["total"] == pytest.approx(bf, abs=1e-9)
    assert_policy(plan)
    assert_honest(plan, r)


@pytest.mark.parametrize("seed", range(16))
def test_fixture_dp_optimal_vs_brute_force_random(seed):
    rng = random.Random(500 + seed)
    mode = sc.MODES[seed % 3]
    beat, t, hits = 0.5, 0.0, []
    if seed % 2:
        hits.append(H("z", 0.0, rng.choice(["mandatory", "preferred"]), major=rng.random() < 0.5))
    for k in range(3):
        t += beat * rng.choice([2, 3, 4, 6, 8]) * (1 + rng.uniform(-0.02, 0.02))
        hits.append(H(f"h{k}", round(t, 3), rng.choice(["mandatory", "preferred"]),
                      kind=rng.choice(["cut", "climax"]), snap=rng.choice(["beat", "downbeat", "subdivision"]),
                      weight=0.5, major=rng.random() < 0.4))
    r = req(hits, mode, bpm=120, prior_band=0.025)
    plan = g.plan_grid(r)
    in_scope = all(h.hit_class == "mandatory" or mode != "emotional" or h.kind == "climax" or h.t_us == 0
                   for h in hits)
    bf = brute_force(r) if in_scope else math.inf
    if math.isfinite(bf):          # an anchors-only grid with every hit anchored exists: the DP must find the optimum
        assert plan.search["phase"] == "A" and not plan.search["ramped"]
        assert plan.cost["total"] == pytest.approx(bf, abs=1e-9)
    assert_honest(plan, r)
    if plan.gen_bpm is not None:
        assert_policy(plan)


def test_fixture_inserted_two_four_bar_only_in_precision():
    hits = [H("a", 0.0, snap="downbeat"), H("b", 3.0, snap="downbeat")]
    p = g.plan_grid(req(hits, "precision", force_bpm=120, force_meter="4/4"), alternatives=False)
    assert p.feasible and p.inserted_bar is not None and p.inserted_bar["meter"] == "2/4"
    assert p.placement("a").on_downbeat and p.placement("b").on_downbeat
    assert sum(1 for s, ln in p.bar_starts if ln == 2 * p.ticks_per_beat) == 1
    s = g.plan_grid(req(hits, "scene_sync", force_bpm=120, force_meter="4/4"), alternatives=True)
    assert not s.feasible and s.inserted_bar is None
    c = [c for c in s.conflicts if "b" in c.hit_ids][0]
    assert c.code == g.DOWNBEAT_CONFLICT
    assert {"ALT_SNAP_BEAT", "ALT_RECLASSIFY"} <= {a.kind for a in c.alternatives}
    assert_honest(s, req(hits, "scene_sync", force_bpm=120, force_meter="4/4"))


# ------------------------------------------------------------------ mandatory-on-grid proofs per fps ---------------
@pytest.mark.parametrize("fps", [24.0, 25.0, 30.0])
def test_fixture_mandatory_on_grid_per_fps(fps):
    rng = random.Random(int(fps))
    beat = 60 / 112
    t, nb, hits = 0.0, 0, []
    for k in range(10):
        step = rng.choice([2, 3, 4, 4, 6, 8])
        nb += step
        t += beat * step * (1 + rng.uniform(-0.01, 0.01))
        frame = round(t * fps)                                   # targets are frame-aligned
        hits.append(g.GridHit(f"m{k}", int(round(frame / fps * 1e6)), "mandatory",
                              snap="downbeat" if nb % 4 == 0 else "beat"))
    r = g.GridRequest("c", hits[-1].t_us + 3_000_000, tuple(hits), "precision", fps, 112)
    p = g.plan_grid(r)
    assert p.feasible, [c.to_dict() for c in p.conflicts]
    tol = min(1000 / fps, 40.0)
    for h in hits:
        pl = p.placement(h.id)
        assert pl.role == "anchor" and pl.on_beat
        err = abs(float(pred_us(p, pl.tick)) - h.t_us) / 1000.0
        assert err <= tol and err < 0.05             # anchors are breakpoints: error is sample rounding only
        if h.snap == "downbeat":
            assert pl.on_downbeat
    assert_policy(p)
    assert_honest(p, r)


# ------------------------------------------------------------------ conflicts ---------------------------------------
def test_fixture_density_cluster_conflict_with_alternatives():
    hits = [H("a", 0.0), H("b", 2.0), H("c", 4.1), H("d", 11.0), H("e", 11.2), H("f", 11.45),
            H("g", 14.0, "optional")]
    r = req(hits, "precision", bpm=120, dur_s=16.0)
    rep = g.preflight(r)
    assert rep.ok_for_gpu is False
    dens = [c for c in rep.conflicts if c.code == g.DENSITY_CONFLICT]
    assert len(dens) == 1 and dens[0].anchor_hit_id == "d" and "e" in dens[0].hit_ids
    kinds = [a.kind for a in dens[0].alternatives]
    assert kinds[0] == "ALT_CLUSTER_FILL" and "ALT_RECLASSIFY" in kinds and "ALT_SPLIT_CUE" in kinds
    fill = dens[0].alternatives[0].predicted
    assert {x["hit_id"] for x in fill["per_hit"]} == set(dens[0].hit_ids)
    for x in fill["per_hit"]:                           # honest per-hit error, recomputed
        assert x["within_tolerance"] == (abs(x["predicted_error_ms"]) <= x["tolerance_ms"])
    assert rep.plan.placement("d").role == "anchor"
    for i in dens[0].hit_ids:
        assert rep.plan.placement(i).status == g.CONFLICT and rep.plan.placement(i).hit_class == "mandatory"
    assert dens[0] in rep.blocking_conflicts
    assert_honest(rep.plan, r)
    json.dumps(rep.to_dict())


def test_fixture_hits_closer_than_a_beat_at_any_tempo():
    # 0.30 s apart: closer than one beat even at 180 BPM (0.333 s): no tempo can anchor both.
    r = req([H("a", 2.0), H("b", 2.3)], "precision", bpm=170, prior_band=1.0)
    p = g.plan_grid(r)
    c = [c for c in p.conflicts if c.code == g.DENSITY_CONFLICT]
    assert c and c[0].hit_ids == ("b",)
    assert p.placement("b").role != "anchor"
    assert_honest(p, r)


def test_fixture_stretch_conflict_offers_tempo_and_split():
    hits = [H("a", 0.0), H("b", 2.0), H("c", 3.25)]
    r = req(hits, "precision", force_bpm=120, force_meter="4/4", dur_s=8.0)
    p = g.plan_grid(r)
    c = [c for c in p.conflicts if "c" in c.hit_ids][0]
    assert c.code in (g.STRETCH_LIMIT, g.SLEW_LIMIT)
    assert "ALT_SPLIT_CUE" in {a.kind for a in c.alternatives}
    split = [a for a in c.alternatives if a.kind == "ALT_SPLIT_CUE"][0]
    assert split.params["split_at_us"] == 3_250_000 and "composed_tempo_change_pct" in split.predicted
    assert_honest(p, r)
    r2 = req(hits, "precision", bpm=120, dur_s=8.0)                       # free tempo in band: solvable
    p2 = g.plan_grid(r2)
    assert p2.feasible and not p2.conflicts
    assert_policy(p2)


def test_fixture_segment_too_short_and_out_of_cue():
    r = req([H("a", 0.1), H("b", 2.0), H("c", 9.0), H("o", 9.5, "preferred")], "precision", dur_s=8.0)
    p = g.plan_grid(r)
    codes = {c.code: c for c in p.conflicts}
    assert codes[g.SEGMENT_TOO_SHORT].hit_ids == ("a",)
    assert codes[g.OUT_OF_CUE_CONFLICT].hit_ids == ("c",)
    assert codes[g.SEGMENT_TOO_SHORT].alternatives[0].kind == "ALT_MOVE_CUE_START"
    assert p.placement("o").status == g.OUT_OF_CUE and not p.placement("o").on_grid
    assert p.placement("b").role == "anchor"
    assert_honest(p, r)


def test_fixture_slew_resolved_with_ramp_points_policy_checked():
    # mean interval ratios fit, but anchors alone would step > 3 %: ramp points (warp.solve_samples) are inserted
    hits = [H("a", 0.0), H("b", 4.0), H("c", 8.0 * 1.035), H("d", 8.28 + 4.0 * 1.035 * 1.035)]
    r = req(hits, "precision", force_bpm=120, force_meter="4/4")
    p = g.plan_grid(r)
    assert p.feasible
    assert p.search["ramped"] and p.search["ramp_points"] > 0
    assert_policy(p)
    assert_honest(p, r)


# ------------------------------------------------------------------ modes, meters, phrases --------------------------
def test_fixture_emotional_scope_and_mandatory_kept():
    hits = [H("c1", 1.0, "preferred"), H("cl", 8.0, "preferred", kind="climax"), H("m", 12.0, "mandatory")]
    r = req(hits, "emotional", bpm=96, dur_s=16.0)
    p = g.plan_grid(r)
    assert p.placement("c1").status == g.EXCLUDED_BY_MODE and p.placement("c1").role == "excluded"
    assert p.placement("cl").role == "anchor" and p.placement("cl").on_downbeat
    assert p.placement("m").role == "anchor" or p.placement("m").conflict_id
    assert_honest(p, r)
    assert_policy(p)


@pytest.mark.parametrize("meter,bpb", [("3/4", 3), ("6/8", 2)])
def test_fixture_meter_choice(meter, bpb):
    # downbeats every 2 bars plus a hit one beat after each: only the true meter puts all of them on beats/downbeats
    beat = 0.5 if meter == "3/4" else 0.75
    hits = [H(f"d{k}", k * bpb * beat * 2, snap="downbeat") for k in range(6)]
    hits += [H(f"x{k}", (k * bpb * 2 + 1) * beat) for k in range(5)]
    r = req(hits, "precision", bpm=120, prior_meter="4/4")
    p = g.plan_grid(r)
    assert p.feasible and p.meter == meter, (p.meter, p.gen_bpm)
    assert_policy(p)
    assert_honest(p, r)


def test_fixture_phrases_crescendo_and_resolution():
    beat = 0.5
    hits = [H("s", 0.0, major=True), H("b", 16 * beat, "preferred", major=True, recipe="cut_change"),
            H("cl", 32 * beat, "mandatory", kind="climax", snap="downbeat")]
    r = req(hits, "scene_sync", bpm=120, dur_s=20.0, scene_boundaries_us=(8_000_000,),
            boundary_recipes=((8_000_000, "cut_change"), (16_000_000, "fade_out_in")))
    p = g.plan_grid(r)
    assert p.feasible and p.meter == "4/4" and p.gen_bpm == 120
    starts = [ph.start_bar for ph in p.phrases]
    assert starts[0] == 0 and 4 in starts and 8 in starts
    cr = [d for d in p.dynamics if d.kind == "crescendo"]
    assert len(cr) == 1 and cr[0].end_bar == 8 and cr[0].start_bar == 4 and cr[0].gain_db <= 4.0
    dim = [d for d in p.dynamics if d.kind == "diminuendo"]
    assert dim and dim[0].end_bar == 8
    assert sum(ph.len_bars for ph in p.phrases) == p.bars
    assert p.requested_duration_s >= max(10.0, 20.0)
    assert p.resolution["end_on_bar_line"] is True
    early = g.plan_grid(req([H("cl", 1.0, kind="climax", snap="downbeat")], "precision", bpm=120, dur_s=12.0))
    assert not [d for d in early.dynamics if d.kind == "crescendo"]
    assert any("CRESCENDO_TOO_EARLY" in n for n in early.notes)


def test_fixture_requested_duration_covers_cue():
    for mode in sc.MODES:
        r = req([H("a", 0.0), H("b", 4.0, "preferred", kind="climax")], mode, bpm=90, dur_s=23.0)
        p = g.plan_grid(r)
        spt = Fraction(SR * 60, p.gen_bpm * p.ticks_per_beat)
        end_tick = p.bar_starts[-1][0] + p.bar_starts[-1][1]
        assert fwd(p.warp_music, p.warp_video, end_tick * spt) >= g.us_to_samples(r.duration_us)
        assert p.requested_duration_s >= 10.0


# ------------------------------------------------------------------ properties / determinism -----------------------
def random_hits(rng, n, dur_s):
    ts = sorted(rng.sample(range(1, int(dur_s * 10)), n))
    out = []
    for i, t in enumerate(ts):
        out.append(g.GridHit(f"h{i}", t * 100_000, rng.choice(["mandatory", "preferred", "preferred", "optional"]),
                             kind=rng.choice(["cut", "cut", "impact", "climax"]), weight=round(rng.random(), 2),
                             snap=rng.choice(["beat", "beat", "downbeat", "subdivision"]),
                             major=rng.random() < 0.3))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_fixture_property_random_hit_sets(seed):
    rng = random.Random(1000 + seed)
    mode = sc.MODES[seed % 3]
    fps = (24.0, 25.0, 30.0)[seed % 3]
    hits = random_hits(rng, rng.randint(2, 9), 20.0)
    r = g.GridRequest("c", 21_000_000, tuple(hits), mode, fps, rng.randint(70, 150))
    p = g.plan_grid(r)
    assert_honest(p, r)
    if p.gen_bpm is not None:
        assert_policy(p)
        pol = sc.policy_for(mode)
        assert p.max_dev_pct <= pol.stretch_limit * 100 + 1e-9 and p.max_slew_pct <= pol.slew_limit * 100 + 1e-9
        assert 60 <= p.gen_bpm <= 180 and isinstance(p.gen_bpm, int)


def test_fixture_determinism():
    rng = random.Random(7)
    hits = random_hits(rng, 14, 30.0)
    r = g.GridRequest("c", 31_000_000, tuple(hits), "precision", 25.0, 104)
    a = json.dumps(g.preflight(r).to_dict(), sort_keys=True)
    b = json.dumps(g.preflight(r).to_dict(), sort_keys=True)
    assert a == b
    assert g.plan_grid(r).config_hash == sc.config_hash()


def test_fixture_runtime_60_hits():
    rng = random.Random(3)
    beat, t, hits = 60 / 108, 0.0, []
    for k in range(60):
        t += beat * rng.choice([1, 2, 2, 3]) * (1 + rng.uniform(-0.004, 0.004))
        hits.append(g.GridHit(f"h{k}", int(t * 1e6), "mandatory" if k % 5 == 0 else "preferred"))
    r = g.GridRequest("c", int((t + 2) * 1e6), tuple(hits), "precision", 25.0, 108)
    t0 = time.perf_counter()
    p = g.plan_grid(r, alternatives=False)
    dt = time.perf_counter() - t0
    print(f"\nWP-17 FIXTURE runtime: 60 hits planned in {dt:.3f} s (phase {p.search['phase']}, "
          f"{p.gen_bpm} BPM {p.meter}, mandatory feasible={p.feasible})")
    assert p.feasible
    assert dt < 1.0
    assert_policy(p)
    assert_honest(p, r)


def test_fixture_bad_inputs_raise():
    with pytest.raises(ValueError):
        g.plan_grid(req([H("a", 1.0)], "nope"))
    with pytest.raises(ValueError):
        g.plan_grid(req([H("a", 1.0), H("a", 2.0)]))
    with pytest.raises(ValueError):
        g.plan_grid(req([H("a", 1.0)], force_bpm=200))
    with pytest.raises(ValueError):
        g.plan_grid(req([H("a", 1.0)], meters=("5/4",)))


def test_fixture_hits_from_models_adapter():
    from app.video_score.models import HitPoint
    hp = [HitPoint(id="x", cue_id="c", target_us=12_500_000, kind="impact", hit_class="mandatory", snap="downbeat"),
          HitPoint(id="y", cue_id="c", target_us=14_000_000, kind="cut", recipe="cut_change")]
    gh = g.hits_from_models(hp, 10_000_000, major_ids=("y",))
    assert gh[0] == g.GridHit("x", 2_500_000, "mandatory", "impact", "downbeat", 0.5, True, None)
    assert gh[1].t_us == 4_000_000 and gh[1].hit_class == "preferred" and gh[1].major and gh[1].recipe == "cut_change"
