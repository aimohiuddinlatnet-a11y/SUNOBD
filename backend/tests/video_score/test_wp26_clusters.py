"""WP-26 Priorities 2-4: dense-cut clusters (arrange/cluster.py), phrase gesture (accents.render_figure), frozen hit
classes, and separate coverage / accuracy / missing / disagreement metrics (report.aggregates).

FIXTURE NOTICE: all audio here is SYNTHETIC (click tracks, sines, synthetic accents at 48 kHz); no engine is called.
REPLAY tests read the saved report of the live run e2e_wp25prec060 (read only, skipped when absent) and re-run the
CPU cluster planning and report annotation on it; they do NOT re-measure audio and are not a live verification.
Nothing here is a listening judgement.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score.arrange import accents as A  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import cluster as CL  # noqa: E402
from app.video_score.arrange import report as RP  # noqa: E402
from test_wp19_arranger import clicks  # noqa: E402

R = AR.R
ROOT = Path(__file__).resolve().parents[4]
RUN060 = ROOT / "qa" / "evidence" / "5090" / "vid" / "e2e_wp25prec060" / "out" / "artifacts" / \
    "wp25prec060__arrangement.json"
OWNER_DECISION_HITS = ("hit-004", "hit-006", "hit-009", "hit-010", "hit-020", "hit-021", "hit-023", "hit-026")


def hp(hid, t, cls="mandatory", kind="cut", src="user", cue="c1", accent_ok=True):
    return NS(id=hid, cue_id=cue, hit_class=cls, kind=kind, target_us=int(round(t * 1e6)), tolerance_ms=40.0,
              accent_ok=accent_ok, recipe=None, weight=0.5, class_source=src, in_scope=True)


# clip_060s cue-001 / cue-002 cut times (s), all user-mandatory (spec all-cuts-mandatory)
CUE1 = [("hit-001", 4.20, "preferred"), ("hit-002", 6.72), ("hit-003", 7.00), ("hit-004", 7.16), ("hit-005", 7.40),
        ("hit-006", 7.64), ("hit-007", 7.84), ("hit-008", 8.08), ("hit-009", 8.24), ("hit-010", 8.48),
        ("hit-011", 8.72), ("hit-012", 11.68, "preferred")]


def cue1_hits():
    return [hp(x[0], x[1], x[2] if len(x) > 2 else "mandatory") for x in CUE1]


# =============================================================================== detection / rules
def test_clusters_of_clip060_cue001_and_rule_r1_keeps_individual_accents():
    cls = CL.find_clusters(cue1_hits(), "cue-001", 86.0)
    assert len(cls) == 1
    c = cls[0]
    assert c.hit_ids == tuple(f"hit-{k:03d}" for k in range(2, 12))
    assert c.id == "cue-001.cluster.hit-002..hit-011"
    assert c.min_gap_ms == pytest.approx(160.0) and c.sixteenth_ms == pytest.approx(174.419, abs=1e-3)
    assert c.sub_metric is True
    assert c.capacity == 3 and c.n_mandatory == 10            # 1 beat spacing at 86 BPM over a 2.0 s burst
    p = CL.plan_cluster(c, {h.id: h for h in cue1_hits()})
    assert (p.treatment, p.rule, p.source) == (CL.INDIVIDUAL_ACCENTS, CL.R1, "rule")
    assert sum(1 for r in p.roles.values() if r == CL.ROLE_ACCENT_POINT) == 3
    assert p.gesture is None


def test_rule_r2_phrase_for_dense_preferred_cuts_with_accents_at_required_points():
    hits = [hp("m", 6.0), hp("p1", 6.15, "preferred"), hp("p2", 6.30, "preferred"), hp("p3", 6.45, "preferred"),
            hp("p4", 6.90, "preferred")]
    (c,) = CL.find_clusters(hits, "c1", 120.0)
    p = CL.plan_cluster(c, {h.id: h for h in hits})
    assert (p.treatment, p.rule) == (CL.CONTINUOUS_PHRASE, CL.R2)
    assert p.roles == {"m": CL.ROLE_ANCHOR, "p1": CL.ROLE_PHRASE_MEMBER, "p2": CL.ROLE_PHRASE_MEMBER,
                       "p3": CL.ROLE_PHRASE_MEMBER, "p4": CL.ROLE_RESOLUTION}
    assert p.gesture["figure"] == "roll" and p.gesture["resolution_hit_id"] == "p4"
    assert p.gesture["division_s"] == pytest.approx(0.125)


def test_treatment_is_chosen_from_plan_facts_only_and_is_stable():
    """The treatment API takes no measurement: same plan -> identical plan hash; results cannot change it."""
    a = CL.plan_cue(cue1_hits(), "cue-001", 86.0)
    b = CL.plan_cue(cue1_hits(), "cue-001", 86.0)
    assert CL.plan_hash(a) == CL.plan_hash(b)
    rows = [{"hit_id": h.id, "hit_class": h.hit_class, "status": "UNRESOLVED", "reason_code": "NO_CONFIDENT_EVENT"}
            for h in cue1_hits()]
    CL.annotate_rows(rows, a)
    assert CL.plan_hash(a) == CL.plan_hash(b)                  # annotating outcomes never alters the plan


def test_owner_phrase_on_r1_cluster_accents_only_anchor_and_resolution_and_never_demotes():
    hits = cue1_hits()
    (c,) = CL.find_clusters(hits, "cue-001", 86.0)
    p = CL.plan_cluster(c, {h.id: h for h in hits}, owner=CL.CONTINUOUS_PHRASE)
    assert (p.treatment, p.source, p.rule) == (CL.CONTINUOUS_PHRASE, "owner", CL.R1)
    assert p.anchor == "hit-002" and p.resolution == "hit-011"
    assert [k for k, v in p.roles.items() if v == CL.ROLE_PHRASE_MEMBER] == [f"hit-{k:03d}" for k in range(3, 11)]
    assert all(h.hit_class == "mandatory" for h in hits if h.id != "hit-001" and h.id != "hit-012")
    bad = CL.plan_cluster(c, {h.id: h for h in hits}, owner="DROP_ALL")
    assert bad.source == "rule" and bad.notes                   # unknown owner value ignored, recorded


def test_density_conflict_merges_into_one_contiguous_cluster():
    hits = [hp("a", 1.0), hp("b", 1.9), hp("c", 2.8)]          # gaps 900 ms > 1 beat at 120 BPM: no gap cluster
    assert CL.find_clusters(hits, "c1", 120.0) == []
    conf = [{"id": "c1.c1", "code": "DENSITY_CONFLICT", "hit_ids": ["c"], "anchor_hit_id": "a"}]
    (c,) = CL.find_clusters(hits, "c1", 120.0, conf)
    assert c.hit_ids == ("a", "b", "c") and c.conflict_ids == ("c1.c1",)


# =============================================================================== frozen classes
def test_class_snapshot_detects_any_mutation():
    hits = cue1_hits()
    snap = CL.class_snapshot(hits)
    rows = [{"hit_id": h.id, "hit_class": h.hit_class, "class_source": "user"} for h in hits]
    ok = CL.verify_class_snapshot(snap, rows)
    assert ok["ok"] and ok["sha256_pre"] == ok["sha256_post"]
    rows[3]["hit_class"] = "preferred"
    bad = CL.verify_class_snapshot(snap, rows)
    assert not bad["ok"] and bad["mismatches"][0]["hit_id"] == "hit-004"


def test_arranger_and_regen_never_mutate_hit_class():
    """Run the full ladder (incl. a FIXTURE regen, phrase roles and annotation) and compare classes to the pre-run
    snapshot: unchanged, and every report row carries its class_source."""
    hits = [hp("m", 6.0), hp("p1", 6.15, "preferred", src="default"), hp("p2", 6.30, "preferred", src="default"),
            hp("p3", 6.45, "preferred", src="default"), hp("p4", 6.90, "preferred", src="default"), hp("x", 2.0)]
    snap = CL.class_snapshot(hits)
    specs = AR.hit_specs(hits, 0, "precision", 25.0)
    plans = CL.plan_cue(specs, "c1", 120.0)

    def regen(kind, src, window, purpose, seed):
        return src.copy(), {"ai_output": False, "fixture": True, "wall_s": 0.0}
    opts = AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=120, accents_enabled=True,
                             capabilities_repaint=True, cluster_roles=CL.roles_for(plans))
    a = AR.Arranger("c1", clicks(dur=12.0, bpm=120.0, gap=(5.6, 8.4)), R, opts, regen=regen,
                    budget=AR.Budget(6, 100.0))
    out = a.run(specs, phase_align=False)
    rows = RP.final_hits(a.state.music.T, R, specs, out, mode="precision", fps=25.0, baseline={}, alternatives={},
                         cue_start_us={"c1": 0})
    CL.annotate_rows(rows, plans)
    assert [s.hit_class for s in specs] == [h.hit_class for h in hits]
    assert {r["hit_id"]: r["class_source"] for r in rows}["m"] == "user"
    chk = CL.verify_class_snapshot(snap, rows)
    assert chk["ok"] and chk["sha256_pre"] == chk["sha256_post"], chk


# =============================================================================== phrase execution in the arranger
def test_phrase_members_get_no_accent_and_the_resolution_gets_the_gesture():
    hits = [hp("m", 6.0), hp("p1", 6.15, "preferred"), hp("p2", 6.30, "preferred"), hp("p3", 6.45, "preferred"),
            hp("p4", 6.90, "preferred")]
    specs = AR.hit_specs(hits, 0, "precision", 25.0)
    (plan,) = CL.plan_cue(specs, "c1", 120.0)
    g = plan.gesture
    gest = A.render_figure(g["figure"], R, pre_roll_s=g["pre_roll_s"], division_s=g["division_s"], seed=3)
    opts = AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=120, accents_enabled=True,
                             cluster_roles=CL.roles_for([plan]), phrase_gestures={"p4": gest})
    a = AR.Arranger("c1", clicks(dur=12.0, bpm=120.0, gap=(5.6, 8.4)), R, opts)
    by = {s.id: s for s in specs}
    for mem in ("p1", "p2", "p3"):
        assert "ACCENT" not in a.steps_for(by[mem]) and "REPAINT" not in a.steps_for(by[mem])
    assert "ACCENT" in a.steps_for(by["p4"]) and "ACCENT" in a.steps_for(by["m"])
    out = a.run(specs, phase_align=False)
    for mem in ("p1", "p2", "p3"):
        steps = [x["step"] for x in out[mem]["attempts"]]
        assert "ACCENT_SYNTH" not in steps
        assert any(x["reason"] == CL.R_PHRASE_MEMBER for x in out[mem]["attempts"])
        if out[mem]["step_status"] == "UNRESOLVED":
            assert out[mem]["reason_code"] == CL.R_PHRASE_MEMBER, out[mem]
        else:                                  # a roll tick may be a WP-13 event there: typed, never claimed by role
            assert out[mem]["step_status"] in ("HONOURED", "PLACED_NOT_VERIFIED") and out[mem]["reason_code"] in (
                None, AR.R_NO_CONFIRMED)
    assert out["m"]["step_status"] == "HONOURED", out["m"]["attempts"]
    kinds = [x.get("detail", {}).get("accent_kind") for x in out["p4"]["attempts"] if x["step"] == "ACCENT_SYNTH"]
    assert kinds and kinds[0] == "phrase_roll", out["p4"]["attempts"]
    if out["p4"]["step_status"] == "HONOURED":
        assert any(x["kind"] == "phrase_roll" for x in a.state.accents)


def test_render_figure_roll_is_deterministic_and_keeps_the_terminal_clean():
    f1 = A.render_figure("roll", R, pre_roll_s=1.0, division_s=0.174, seed=7)
    f2 = A.render_figure("roll", R, pre_roll_s=1.0, division_s=0.174, seed=7)
    assert f1.sha256 == f2.sha256 and f1.kind == "phrase_roll" and f1.provenance == A.PROVENANCE_SYNTH
    n_pre = f1.onset_index
    assert n_pre == R and f1.params["ticks"] == 4
    assert np.max(np.abs(f1.audio[n_pre - int(0.15 * R):n_pre])) < 0.05     # silence (decayed) before the terminal
    assert np.max(np.abs(f1.audio[n_pre:n_pre + int(0.05 * R)])) > 0.5
    assert A.detector_bias_samples(f1) is not None
    bed = 0.03 * np.sin(2 * np.pi * 110 * np.arange(4 * R) / R)
    res = A.place_accents(bed, R, [A.Placement(2 * R, f1, level_db=6.0)], mode="precision", max_over_music_db=6.0)
    assert res.records and abs(res.records[0].error_ms) <= 2.0
    with pytest.raises(ValueError):
        A.render_figure("roll", R, pre_roll_s=5.0, division_s=0.1)


# =============================================================================== annotation (no silent drop)
def test_unresolved_mandatory_cluster_members_end_cluster_treatment_required_with_options():
    hits = cue1_hits()
    plans = CL.plan_cue(hits, "cue-001", 86.0)
    rows = []
    for h in hits:
        st = "HONOURED" if h.id in ("hit-002", "hit-003", "hit-005") else "UNRESOLVED"
        rows.append({"hit_id": h.id, "hit_class": h.hit_class, "status": st, "reason_code": None if st == "HONOURED"
                     else "ACCENT_DENSITY_CAP", "alternatives": [], "detail": None})
    rows[6]["status"], rows[6]["reason_code"] = "PLACED_NOT_VERIFIED", "ACCENT_INAUDIBLE_IN_MIX"
    before = copy.deepcopy(rows)
    CL.annotate_rows(rows, plans)
    assert len(rows) == len(before)
    for r0, r in zip(before, rows):
        assert r["hit_class"] == r0["hit_class"] and r["status"] == r0["status"]
        if r["hit_id"] in ("hit-001", "hit-012"):
            assert "cluster" not in r
            continue
        assert r["cluster"]["cluster_id"] == "cue-001.cluster.hit-002..hit-011"
        if r0["status"] == "UNRESOLVED":
            assert r["reason_code"] == CL.R_CLUSTER and r["underlying_reason"] == "ACCENT_DENSITY_CAP"
        if r0["status"] != "HONOURED":
            opts = [o["id"] for a in r["alternatives"] if a.get("kind") == "CLUSTER_TREATMENT" for o in a["options"]]
            assert opts[:5] == ["A", "B", "C", "D", "DEFAULT"]
    assert rows[6]["reason_code"] == "ACCENT_INAUDIBLE_IN_MIX"            # typed status kept
    blk = CL.report_block(plans, rows)[0]
    assert blk["owner_decision_required"] and "hit-004" in blk["mandatory_unresolved"]
    assert next(o for o in blk["options"] if o["id"] == "C")["owner_only"] is True


def _saved060():
    if not RUN060.exists():
        pytest.skip(f"saved live run absent: {RUN060}")
    return json.loads(RUN060.read_text(encoding="utf-8"))["arrangement"]["report"]


def test_replay_wp25prec060_every_owner_decision_hit_is_reported_never_dropped():
    """REPLAY (saved live report, CPU only). FAILS before WP-26 (hit-023 ended ACCENT_DENSITY_CAP with no cluster
    block; no row carried cluster options), passes after. Honoured counts and classes must be unchanged."""
    rep = _saved060()
    rows = copy.deepcopy(rep["hits"])
    bpm = {c["cue_id"]: c["gen_bpm"] for c in rep["cues"]}
    plans = []
    for cid in bpm:
        hs = [NS(id=r["hit_id"], target_us=r["target_us"], hit_class=r["hit_class"], class_source="user",
                 in_scope=r["status"] != "EXCLUDED_BY_MODE") for r in rows if r["cue_id"] == cid]
        plans += CL.plan_cue(hs, cid, bpm[cid], [c for c in rep["conflicts"] if c["id"].startswith(cid + ".")])
    ids = {p.id for p in plans}
    assert {"cue-001.cluster.hit-002..hit-011", "cue-002.cluster.hit-018..hit-026"} <= ids
    agg0 = RP.aggregates(rows, "precision")
    CL.annotate_rows(rows, plans)
    by = {r["hit_id"]: r for r in rows}
    for hid in OWNER_DECISION_HITS:
        assert by[hid]["status"] == "UNRESOLVED" and by[hid]["reason_code"] == CL.R_CLUSTER, by[hid]
        assert any(a.get("kind") == "CLUSTER_TREATMENT" for a in by[hid]["alternatives"])
    assert by["hit-023"]["underlying_reason"] == "ACCENT_DENSITY_CAP"
    assert "cluster" not in by["hit-015"] and by["hit-015"]["status"] == "PLACED_NOT_VERIFIED"
    assert "cluster" not in by["hit-027"]
    agg1 = RP.aggregates(rows, "precision")
    for k in ("mandatory_honoured", "eligible_honoured", "mandatory_total", "eligible_total", "missing_event_count"):
        assert agg0[k] == agg1[k]
    assert [r["hit_class"] for r in rows] == [r["hit_class"] for r in rep["hits"]]


# =============================================================================== separate metrics (Priority 4)
def _rows(errs, statuses):
    return [{"hit_id": f"h{i}", "hit_class": "mandatory" if i < 6 else "preferred", "status": s, "error_ms": e,
             "tolerance_ms": 40.0, "method": "NATIVE"} for i, (e, s) in enumerate(zip(errs, statuses))]


def test_good_median_cannot_change_coverage_or_missing_fields():
    st = ["HONOURED"] * 5 + ["UNRESOLVED"] * 3 + ["HONOURED"] * 2
    good = RP.aggregates(_rows([0.1] * 5 + [None] * 3 + [0.1] * 2, st), "precision")
    poor = RP.aggregates(_rows([35.0] * 5 + [None] * 3 + [35.0] * 2, st), "precision")
    for k in ("mandatory_coverage_pct", "eligible_coverage_pct", "mandatory_coverage", "eligible_coverage",
              "missing_event_count", "missing_mandatory_count", "missing_event_ids", "mandatory_unresolved"):
        assert good[k] == poor[k], k
    assert good["median_abs_error_verified_ms"] == 0.1 and poor["median_abs_error_verified_ms"] == 35.0
    assert good["missing_event_count"] == 3 and good["missing_mandatory_count"] == 1
    assert good["acceptance"]["median_error_le_10ms"] is False       # events are missing: the median cannot pass
    assert good["acceptance"]["max_mandatory_error_within_tolerance"] is False
    assert good["backend_verifier_disagreements"] is None            # not measured in-backend, never a fake 0
    full = RP.aggregates(_rows([0.1] * 10, ["HONOURED"] * 10), "precision")
    assert full["acceptance"]["median_error_le_10ms"] is True and full["missing_event_count"] == 0
    for k in ("mandatory_total", "mandatory_honoured", "median_abs_error_ms", "max_mandatory_abs_error_ms",
              "eligible_coverage_pct", "methods", "placed_not_verified"):
        assert k in good                                             # existing field names kept


def test_verifier_disagreements_are_a_separate_field():
    rows = _rows([1.0, 1.0, None, 1.0], ["HONOURED", "HONOURED", "UNRESOLVED", "HONOURED"])
    ver = {"hits": [{"id": "h0", "event_ms": 10.0, "error_ms": 1.0, "within_declared_tol": True},
                    {"id": "h1", "event_ms": None, "error_ms": None, "within_declared_tol": False},
                    {"id": "h2", "event_ms": 5.0, "error_ms": -13.8, "within_declared_tol": True}]}
    agg = RP.aggregates(rows, "precision", verifier=ver)
    assert agg["backend_verifier_disagreements"] == 2                # h1 no event, h3 unknown to the verifier
    assert agg["backend_verifier_disagreement_ids"] == ["h1", "h3"]
    assert agg["verifier_finds_event_backend_not_honoured"] == ["h2"]
    assert agg["mandatory_honoured"] == 3                            # coverage untouched by the comparison
    rep = RP.attach_verifier({"hits": rows, "aggregates": {"mandatory_total": 4}}, ver)
    assert rep["aggregates"]["backend_verifier_disagreements"] == 2 and rep["aggregates"]["mandatory_total"] == 4


def test_no_take_and_out_of_cue_reasons_are_not_relabelled_by_the_cluster():
    """Regression (found by test_wp21 budget test): a NO_TAKE member must keep NO_TAKE (the more basic fact)."""
    hits = [hp("m", 6.0), hp("p1", 6.15, "preferred"), hp("p2", 6.30, "preferred"), hp("q", 6.45),
            hp("p4", 6.90, "preferred")]
    plans = CL.plan_cue(hits, "c1", 120.0)
    rows = [{"hit_id": h.id, "hit_class": h.hit_class, "status": "UNRESOLVED", "reason_code": "NO_TAKE",
             "alternatives": []} for h in hits]
    CL.annotate_rows(rows, plans)
    assert {r["reason_code"] for r in rows} == {"NO_TAKE"}
    assert all(r["cluster"]["cluster_id"] == plans[0].id for r in rows)
