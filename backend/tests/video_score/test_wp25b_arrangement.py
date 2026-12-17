"""WP-25B tests (docs/VID_WP25B_ARRANGEMENT_STRATEGY.md): accent level from the music context (B029 cause 1), repaint
budget triage + joint windows + fairness + early stop (package 1), paired-null repaint continuity with a level guard
(B027 cause 1), octave-folded grid and metric positions (package 4), mode gating unchanged.

FIXTURE NOTICE: unless a test says REAL-AI-OUTPUT, all audio is SYNTHETIC (sines, clicks, decaying bursts at 48 kHz)
and the "engine" is a labelled fake regen callback (FIXTURE / MOCK, not AI). REAL-AI-OUTPUT tests read saved ACE-Step
takes of the live run e2e_wp24prec060 (read only, skipped when absent) and assert MEASURED properties only. No GPU.
Passing the continuity guards is NOT evidence of musical continuity (B032); nothing here is a listening judgement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import accents as A  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import budget as BG  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.arrange import edit as E  # noqa: E402
from app.video_score.arrange import evaluate as EV  # noqa: E402
from app.video_score.arrange.plan import metric_position  # noqa: E402
from app.video_score.generate import AdapterRequest, HarnessAdapter  # noqa: E402
from app.video_score.sync.events import EventAnalysis, MusicalEvent  # noqa: E402
from test_wp19_arranger import clicks  # noqa: E402
from test_wp24_confirm import burst, pad  # noqa: E402

R = AR.R
ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "qa" / "evidence" / "5090" / "vid" / "e2e_wp24prec060"
TAKES = RUN / "data" / "video_score" / "takes" / "2992e471d1d145b5a43cb2ba6a1a6415"


def hp(hid, t, cls="mandatory", kind="cut", tol=40.0, accent_ok=False, recipe=None, cue="c1"):
    return NS(id=hid, cue_id=cue, hit_class=cls, kind=kind, target_us=int(round(t * 1e6)), tolerance_ms=tol,
              accent_ok=accent_ok, recipe=recipe, weight=0.5)


def _db(y, a, b):
    return 10 * np.log10(np.mean(np.asarray(y)[int(a * R):int(b * R)] ** 2) + 1e-12)


# =============================================================================== 1. accent level (B029 cause 1)
def gap_scene() -> np.ndarray:
    """MUSIC ONLY of the B029 fixture: near-silent bed (~ -55 dBFS) with loud musical hits 450 ms before and 250 ms
    after the target at 5.0 s (wp24prec060 hit-005 / hit-007 / hit-008 level relations)."""
    y = 0.014 * pad()
    y = burst(y, 4.55, 900, 0.5, ms=400, tau_ms=90)
    return burst(y, 5.25, 1100, 0.5, ms=400, tau_ms=90)


def test_accent_gain_reference_is_the_music_around_the_hit_not_the_gap_after_it():
    """FAILS before WP-25B (reference = the 200 ms after the target = the decay gap: the accent ended 9.9 dB under the
    music and was rejected ACCENT_BELOW_MUSIC), passes after."""
    y = gap_scene()
    res = A.place_accents(y, R, [A.Placement(5 * R, "impact", level_db=6.0)], mode="precision", measure=False,
                          max_over_music_db=sc.ACCENT_MAX_OVER_MUSIC_DB, peak_cap=sc.ACCENT_PEAK_CEILING)
    rec = res.records[0]
    ctx_db = 20 * np.log10(np.sqrt(np.mean(y[int(4.5 * R):int(5.5 * R)] ** 2)))
    assert rec.ref_context_s == pytest.approx(sc.ACCENT_REF_CONTEXT_S)
    assert rec.ref_dbfs == pytest.approx(ctx_db, abs=0.01)
    assert _db(y, 5.0, 5.2) < ctx_db - 20.0            # the fixture really has the gap after the target
    c = CF.confirm_hit(res.audio, R, 5 * R, 40.0, accent=True)
    assert c.confirmed, c
    assert c.post_dbfs - c.context_dbfs >= sc.ACCENT_MIN_OVER_CONTEXT_DB


def test_arranger_accent_in_a_decay_gap_is_honoured_at_musical_level():
    """Same fixture through the arranger's adaptive accent ladder: the accent is sized against the music around the
    hit and confirmed WITH the B029 context rule (it is not louder than the musical cap)."""
    y = gap_scene()
    specs = AR.hit_specs([hp("g", 5.0, accent_ok=True)], 0, "precision", 25.0)
    a = _isolate(AR.Arranger("c1", np.stack([y, y]), R, AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=120,
                                                                          accents_enabled=True)))
    out = a.run(specs, phase_align=False)
    assert out["g"]["step_status"] == "HONOURED" and out["g"]["method"] == "ACCENT_SYNTH", out["g"]["attempts"]
    assert a.state.accents[0]["level_db"] <= sc.ACCENT_MAX_OVER_MUSIC_DB
    c = AR.confirm_in_cue(a.state.cbuf, specs[0].target, 40.0, accent=True)
    assert c.confirmed and c.post_dbfs >= c.context_dbfs


def test_accent_context_margin_is_in_scoring_config_and_config_hash(monkeypatch):
    assert sc.confirm_dict()["accent_min_over_context_db"] == 0.0 == CF.ACCENT_MIN_OVER_CONTEXT_DB
    assert sc.arrangement_dict()["accent_ref_context_s"] == sc.CONFIRM_FLUX_CONTEXT_S
    h0 = sc.config_hash()
    monkeypatch.setattr(sc, "ACCENT_MIN_OVER_CONTEXT_DB", 3.0)
    assert sc.config_hash() != h0                       # the margin is covered by the config hash
    y = burst(gap_scene(), 5.0, 1000, 0.5, ms=200, tau_ms=40)      # post 40 ms is ~6 dB over its context
    monkeypatch.setattr(sc, "ACCENT_MIN_OVER_CONTEXT_DB", 30.0)
    c = CF.confirm_hit(y, R, 5 * R, 40.0, accent=True)
    assert c.confirmed is False and c.reason == CF.REASON_BELOW_CONTEXT    # the rule reads the config value
    monkeypatch.setattr(sc, "ACCENT_MIN_OVER_CONTEXT_DB", 0.0)
    assert CF.confirm_hit(y, R, 5 * R, 40.0, accent=True).confirmed is True


def test_level_margin_equals_the_frozen_calibration():
    p = ROOT / sc.REPAINT_LEVEL_CALIBRATION
    if not p.exists():
        pytest.skip(f"calibration file absent: {p}")
    fz = json.loads(p.read_text(encoding="utf-8"))
    assert round(fz["guards"]["level"]["margin"], 5) == sc.REPAINT_LEVEL_MARGIN_LU


# =============================================================================== 2. budget triage / joint windows
def _isolate(a):
    """Only NATIVE and REPAINT act (the cheaper CPU steps could also land these synthetic hits)."""
    a._try_warp = lambda h, hs: False
    a._try_bar_edit = lambda h, hs: False
    return a


def _regen(calls, times=(), tag="c1", level_db=0.0, amp=0.8):
    """FIXTURE engine (not AI): the source with clicks of `amp` at `times` (s) inside the window, window gain
    `level_db`."""
    def regen(kind, src, window, purpose, seed):
        calls.append((tag, tuple(window), seed))
        y = src.copy()
        a, b = window
        y[:, a:b] *= 10 ** (level_db / 20)
        ph = np.arange(int(0.03 * R)) / R
        for t in times:
            s = int(round(t * R))
            if a <= s < b - ph.size:
                y[:, s:s + ph.size] += amp * np.sin(2 * np.pi * 1000 * ph) * np.exp(-ph * 120)
        return y, {"ai_output": False, "fixture": True, "wall_s": 0.01}
    return regen


def _arr(hits, regen, budget, audio=None, conflicts=(), cue="c1", **opt):
    specs = AR.hit_specs(hits, 0, "precision", 25.0)
    a = AR.Arranger(cue, clicks(dur=12.0, gap=(5.6, 8.4)) if audio is None else audio, R,
                    AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=120, capabilities_repaint=True, **opt),
                    regen=regen, budget=budget, preflight_conflicts=conflicts)
    return _isolate(a), specs


def test_blocked_density_conflict_hits_make_no_engine_call_and_stay_typed():
    """FAILS before WP-25B (3 seeds per hit were spent on preflight-blocked cluster hits, B027), passes after."""
    calls: list = []
    conf = [{"id": "c1.c1", "code": "DENSITY_CONFLICT", "hit_ids": ["a", "b"], "anchor_hit_id": "n",
             "alternatives": [{"kind": "ALT_CLUSTER_FILL"}, {"kind": "ALT_TEMPO"}], "blocking": True}]
    a, specs = _arr([hp("a", 7.0), hp("b", 7.15)], _regen(calls, (7.0, 7.15)), BG.Budget(12, 420.0),
                    conflicts=conf)
    out = a.run(specs, phase_align=False)
    assert calls == []
    for hid in ("a", "b"):
        assert out[hid]["step_status"] == "UNRESOLVED" and out[hid]["reason_code"] == AR.R_CLUSTER
        rp = [x for x in out[hid]["attempts"] if x["step"] == "REPAINT"][-1]
        assert rp["detail"]["triaged"] is True and "ALT_CLUSTER_FILL" in rp["detail"]["treatments"]
        assert out[hid]["reason_code"] in AR.REASONS
    assert a.regen_report["calls_made"] == 0 and len(a.regen_report["triaged"]) == 2


def test_off_grid_target_is_triaged_without_a_call():
    """FAILS before WP-25B (the engine was called for a target 47-53 ms off the 16th grid), passes after."""
    calls: list = []
    a, specs = _arr([hp("o", 7.07)], _regen(calls, (7.07,)), BG.Budget(12, 420.0))
    out = a.run(specs, phase_align=False)
    assert calls == []
    assert out["o"]["reason_code"] == AR.R_TRIAGED
    mp = [x for x in out["o"]["attempts"] if x["step"] == "REPAINT"][-1]["detail"]["metric_position"]
    assert mp["off_grid"] is True and abs(mp["div_error_ms"]) > 40.0


def test_hits_sharing_a_window_get_one_call_and_are_verified_individually():
    """FAILS before WP-25B (one call per hit for the identical window), passes after."""
    probe, _ = _arr([hp("x", 7.0)], None, BG.Budget(0, 0.0))
    db = [int(d) for d in probe._grid(probe.state).downbeat_samples]
    d = next(x for x in db if 5.0 * R <= x <= 7.0 * R and x + 2 * R <= db[-1])
    t1, t2 = (d + 0.75 * R) / R, (d + 1.25 * R) / R           # 8th-grid targets sharing the window [d, d + 1 bar]
    calls: list = []
    # click level 0.3: two full-level (0.8) clicks would raise this near-quiet bar by 7.4 LU, which the level guard
    # rightly rejects (> 6.95 LU)
    a, specs = _arr([hp("p", t1), hp("q", t2)], _regen(calls, (t1, t2), amp=0.3), BG.Budget(12, 420.0))
    out = a.run(specs, phase_align=False)
    assert len(calls) == 1, calls
    assert out["p"]["method"] == "REPAINT" and out["q"]["method"] == "REPAINT"
    ed = [e for e in a.state.edits if e["kind"] == "repaint"]
    assert len(ed) == 1 and sorted(ed[0]["hit_ids"]) == ["p", "q"] and ed[0]["listening_approval"] == "pending"
    job = a.regen_report["jobs"][0]
    assert sorted(job["targets"]) == ["p", "q"] and job["seeds_used"] == 1 and job["result"] == "honoured"


def test_seeds_per_window_are_capped_at_two():
    assert sc.REPAINT_MAX_ATTEMPTS == 2
    calls: list = []
    a, specs = _arr([hp("r", 7.0)], _regen(calls), BG.Budget(12, 420.0))
    out = a.run(specs, phase_align=False)
    assert len(calls) == 2 and len({c[2] for c in calls}) == 2
    assert out["r"]["reason_code"] == AR.R_NO_EVENT_REPAINT


def test_budget_reservation_is_never_used_by_repaint():
    b = BG.Budget(3, 1e9)
    b.reserve(2)
    assert b.can_call("repaint") is True
    b.charge(1.0, "repaint")
    assert b.can_call("repaint") is False and b.can_call("generation") is True
    b.release()
    assert b.can_call("repaint") is True
    d = b.to_dict()
    assert d["repaint_calls"] == 1 and d["reserved_outstanding"] == 0


def test_calls_are_spread_round_robin_over_cues(monkeypatch):
    """FAILS before WP-25B (repaint ran cue by cue: cue-001 used 12 calls and starved cue-002), passes after."""
    monkeypatch.setattr(sc, "REGEN_STOP_AFTER_REJECTIONS", 99)
    calls: list = []
    budget = BG.Budget(3, 1e9)
    a1, s1 = _arr([hp("a1", 6.0, cue="A"), hp("a2", 8.0, cue="A")], _regen(calls, tag="A"), budget, cue="A")
    b1, s2 = _arr([hp("b1", 7.0, cue="B")], _regen(calls, tag="B"), budget, cue="B")
    a1.run_cpu(s1, phase_align=False)
    b1.run_cpu(s2, phase_align=False)
    rep = BG.run_regen_phase({"A": a1, "B": b1}, budget)
    a1.finish()
    b1.finish()
    assert [c[0] for c in calls] == ["A", "B", "A"]          # A job 1, B job 1, A job 2 (then the budget ends)
    assert rep["stop"] == "budget" and rep["prediction"]["predicted_gpu_calls_max"] == 6
    assert any(x["reason"] == AR.R_GPU_BUDGET for x in a1.outcomes["a1"]["attempts"] + b1.outcomes["b1"]["attempts"]
               + a1.outcomes["a2"]["attempts"])


def test_repaint_stops_after_consecutive_rejections():
    calls: list = []
    y = clicks(dur=20.0, gap=(4.0, 17.0))
    a, specs = _arr([hp(f"h{k}", t) for k, t in enumerate((5.0, 8.0, 11.0, 14.0))], _regen(calls),
                    BG.Budget(40, 1e9), audio=y)
    out = a.run(specs, phase_align=False)
    assert len(calls) == sc.REGEN_STOP_AFTER_REJECTIONS == 3
    assert a.regen_report["stop"] == "yield_low"
    assert sum(out[f"h{k}"]["reason_code"] == AR.R_YIELD_LOW for k in range(4)) >= 1
    assert all(out[f"h{k}"]["step_status"] == "UNRESOLVED" for k in range(4))     # never dropped


# =============================================================================== 3. repaint continuity (B027 RC1)
def staccato(dur=12.0, bpm=86.0):
    """FIXTURE like the gated AI take of B027: strong decaying attacks on every beat, louder on downbeats, near
    silence (-60 dBFS) before each attack."""
    y = 0.001 * np.random.default_rng(3).standard_normal(int(dur * R))
    per = 60.0 / bpm
    for k in range(int(dur / per)):
        y = burst(y, 0.3 + k * per, 220 if k % 4 == 0 else 440, 0.9 if k % 4 == 0 else 0.4, ms=250, tau_ms=40)
    return np.stack([y, y]), per


def test_paired_rule_passes_unedited_audio_that_the_envelope_rule_rejects():
    """FAILS before WP-25B on the old rule (the seam on a downbeat attack exceeds the random-position envelope even
    for the UNEDITED take), passes with the paired rule."""
    x, per = staccato()
    a, b = int(round((0.3 + 4 * per) * R)), int(round((0.3 + 8 * per) * R))      # two downbeats, one bar
    mono = x.mean(axis=0)
    env = AR.seam_envelope(mono)
    legacy = [AR._seam_metrics(mono, p) for p in (a, b)]
    assert any(s[0] > env["loudness_db"] or s[1] > env["spectral_db"] for s in legacy)   # old rule: rejected
    xf = int(round(sc.REPAINT_CROSSFADE_MS / 1000 * R))
    comp = AR.composite(x, x.copy(), a, b)
    chk = EV.repaint_continuity(x, comp, x.copy(), R, a, b, xfade=xf)
    assert chk["ok"], chk["failed"]
    assert "not proof" in chk["limitation"]


def test_level_collapse_inside_the_window_is_rejected():
    x, per = staccato()
    a, b = int(round((0.3 + 4 * per) * R)), int(round((0.3 + 12 * per) * R))
    xf = int(round(sc.REPAINT_CROSSFADE_MS / 1000 * R))
    db = [int(round((0.3 + k * per) * R)) for k in range(0, 13, 4)]
    for drop, fails in ((-12.0, True), (-3.0, False)):
        rep = x * 10 ** (drop / 20)
        chk = EV.repaint_continuity(x, AR.composite(x, rep, a, b), rep, R, a, b, xfade=xf, downbeats=db)
        assert (chk["level"]["check"] == "fail") is fails, chk["level"]
        assert abs(chk["level"]["worst_delta_lu"] - drop) < 1.0
    # B032: a 3 dB drop is NOT caught by the level guard at the calibrated margin (6.95 LU); documented, not hidden
    assert sc.REPAINT_LEVEL_MARGIN_LU > 3.0


def test_arranger_rejects_a_landing_repaint_with_a_14db_quieter_window():
    """The hit lands, but the window is 14 dB quieter than the original: rejected CONTINUITY_REJECTED by the paired
    guards (here at the seams: loudness jump 14 LU vs natural 0), audio reverted, never kept."""
    calls: list = []
    a, specs = _arr([hp("r", 7.0)], _regen(calls, (7.0,), level_db=-14.0), BG.Budget(12, 420.0))
    base0 = a.state.base.copy()
    out = a.run(specs, phase_align=False)
    assert calls and out["r"]["step_status"] != "HONOURED"
    rp = [x for x in out["r"]["attempts"] if x["step"] == "REPAINT"]
    assert rp and all(x["reason"] == AR.R_CONTINUITY and x["detail"]["failed"] for x in rp)
    assert "loudness_jump" in rp[0]["detail"]["failed"]
    assert np.array_equal(a.state.base, base0)


def test_real_wp24prec060_cue001_window_paired_rule():
    """REAL-AI-OUTPUT (wp24prec060 cue-001 arranged base, read only): the unedited take at the logged repaint window
    [6.695, 9.504] s fails the OLD envelope rule at both seams (B027u: 12/12) and passes the paired rule."""
    d = next(iter((RUN / "data" / "video_score" / "arrangements").glob("*/*/cues/cue-001_0")), None) \
        if RUN.exists() else None
    if d is None or not (d / "base.wav").exists():
        pytest.skip("saved wp24prec060 arrangement state absent")
    import soundfile as sf
    y, sr = sf.read(str(d / "base.wav"), dtype="float64", always_2d=True)
    x = AR.to_rate(y.T, sr)
    g = E.measure_grid(x, R, expected_bpm=86, expected_beats_per_bar=4)
    db = np.asarray(g.downbeat_samples)
    a = int(db[np.argmin(np.abs(db - 6.695 * R))])
    b = int(db[np.argmin(np.abs(db - 9.504 * R))])
    assert abs(a / R - 6.695) < 0.03 and abs(b / R - 9.504) < 0.03
    mono = x.mean(axis=0)
    env = AR.seam_envelope(mono)
    assert all(AR._seam_metrics(mono, p)[0] > env["loudness_db"] for p in (a, b))
    xf = int(round(sc.REPAINT_CROSSFADE_MS / 1000 * R))
    chk = EV.repaint_continuity(x, AR.composite(x, x.copy(), a, b), x.copy(), R, a, b, xfade=xf, downbeats=db)
    assert chk["ok"], chk


# =============================================================================== 4. octave fold / metric position
def _analysis(n_beats, period_s, weights, sr=R, bpm=None, iois=None, lowband_every=None, dur=None, low_fn=None):
    """FIXTURE EventAnalysis: tracker beats + one detector event on every beat with the given rise (dB)."""
    t = [0.5]
    for k in range(1, n_beats):
        t.append(t[-1] + (iois[k % len(iois)] if iois else period_s))
    beats = np.asarray(t)
    ev = []
    for k, bt in enumerate(beats):
        s = int(round(bt * sr))
        low = (lowband_every is not None and k % lowband_every == 0) or (low_fn is not None and low_fn(k))
        ev.append(MusicalEvent(s, int(round(bt * 1e6)), float(weights[k % len(weights)]) + (6.0 if low else 0.0),
                               0.9, "beat", "transient", ("low", "mid") if low else ("mid",), 5.0))
    d = dur or float(beats[-1] + 1.0)
    return EventAnalysis(sr=sr, duration_s=d, events=ev, bpm=bpm or 60.0 / period_s, beats_s=beats,
                         beats_backed=np.ones(len(beats), dtype=bool), downbeats_s=beats[0::4],
                         beat_confidence=0.8), d


def test_octave_fold_keeps_the_stronger_parity_and_refolds_downbeats():
    """FAILS before WP-25B (TEMPO_AMBIGUOUS for every ~2x tracker grid), passes after: editable, typed fold fields."""
    ea, d = _analysis(64, 60 / 166.0, (9.0, 3.0), lowband_every=8)
    g = E.measure_grid(np.zeros((2, int(d * R))), R, expected_bpm=83.0, expected_beats_per_bar=4, analysis=ea)
    assert g.editable and g.tempo_octave_folded and g.fold_factor == 0.5 and "tempo_octave_folded" in g.flags
    assert abs(g.bpm / 83.0 - 1) <= E.TEMPO_MATCH_TOL
    ev_s = np.asarray([e.sample for e in ea.events])
    assert set(g.beat_samples.tolist()) == set(ev_s[0::2].tolist())             # the strong parity
    assert set(g.downbeat_samples.tolist()) == set(ev_s[0::8].tolist())         # the low-band (bar) phase
    fold = g.detail["octave_fold"]
    assert fold["parity"] == 0 and fold["sign_test_p"] < E.FOLD_PARITY_ALPHA
    assert g.to_dict()["tempo_octave_folded"] is True


def test_folded_grid_with_split_half_downbeat_phase_is_not_editable_but_keeps_its_beats():
    """Bar accents move from phase 0 to phase 2 half way (as the downbeat estimate on the saved wp24prec060 cue-002
    arranged take did between source and base): beats folded and kept, bars refused for editing."""
    ea, d = _analysis(64, 60 / 166.0, (9.0, 3.0), low_fn=lambda k: (k % 8 == 0) if k < 32 else (k % 8 == 4))
    g = E.measure_grid(np.zeros((2, int(d * R))), R, expected_bpm=83.0, expected_beats_per_bar=4, analysis=ea)
    assert g.tempo_octave_folded and g.refusal == E.TEMPO_AMBIGUOUS and not g.editable
    assert "downbeats_unreliable" in g.flags and g.detail["octave_fold"]["refusal"] == "downbeat_phase_undecidable"
    assert len(g.beat_samples) == 32                                         # folded beats kept (beat-level use)
    mp = metric_position(g.beat_samples, int(g.beat_samples[10]) + int(0.09 * R), R, 40.0, 4)
    assert mp is not None and mp.off_grid


def test_octave_fold_with_undecidable_parity_is_still_refused():
    ea, d = _analysis(64, 60 / 166.0, (6.0,))
    g = E.measure_grid(np.zeros((2, int(d * R))), R, expected_bpm=83.0, analysis=ea)
    assert g.refusal == E.TEMPO_AMBIGUOUS and not g.tempo_octave_folded
    assert g.detail["octave_fold"]["refusal"] == "parity_undecidable"


def test_octave_fold_with_folded_drift_outside_tolerance_is_refused():
    ea, d = _analysis(64, None, (9.0, 3.0), bpm=166.0, iois=(0.6, 0.3))   # folded period 0.9 s = 66.7 BPM
    g = E.measure_grid(np.zeros((2, int(d * R))), R, expected_bpm=80.0, analysis=ea)
    assert g.refusal == E.TEMPO_AMBIGUOUS
    assert g.detail["octave_fold"]["refusal"] == "folded_drift_outside_tolerance"


def test_half_time_tracker_is_folded_with_midpoints():
    ea, d = _analysis(24, 60 / 41.5, (6.0,))
    g = E.measure_grid(np.zeros((2, int(d * R))), R, expected_bpm=83.0, analysis=ea)
    assert g.tempo_octave_folded and g.fold_factor == 2.0 and abs(g.bpm / 83.0 - 1) <= E.TEMPO_MATCH_TOL
    assert len(g.beat_samples) == 2 * 24 - 1


@pytest.mark.parametrize("name,gen,folded", [("vid_2992e471_cue-001_s1184265203_v0_e2c2c3.wav", 86, False),
                                             ("vid_2992e471_cue-002_s200500781_v0_08be07.wav", 82, True),
                                             ("vid_2992e471_cue-003_s1297280253_v0_b3648a.wav", 86, True)])
def test_real_wp24prec060_takes_fold(name, gen, folded):
    """REAL-AI-OUTPUT (read only): cue-002 / cue-003 were TEMPO_AMBIGUOUS in the live run (tracker 166.7 / 172.3 BPM
    vs 82 / 86 requested); folded they are editable with the drift inside TEMPO_MATCH_TOL. cue-001 is unchanged."""
    p = TAKES / name
    if not p.exists():
        pytest.skip(f"saved take absent: {p}")
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float64", always_2d=True)
    g = E.measure_grid(y.T, sr, expected_bpm=gen, expected_beats_per_bar=4)
    assert g.editable and g.tempo_octave_folded is folded
    assert abs(g.bpm / gen - 1) <= E.TEMPO_MATCH_TOL and g.confidence >= E.GRID_MIN_CONFIDENCE


def test_metric_position_classes_and_signed_error():
    beats = np.arange(0, 20) * (R // 2)                      # 120 BPM, 500 ms beats
    cases = {0.0: ("beat", 0.0), 250.0: ("8th", 0.0), 125.0: ("16th", 0.0), 135.0: ("16th", 10.0),
             60.0: ("off_grid", 60.0), 2000.0 + 310.0: ("off_grid", 60.0)}
    for ms, (name, err) in cases.items():
        mp = metric_position(beats, 2 * R + int(ms * R / 1000), R, 40.0, 4)
        assert mp.nearest_div == name and abs(mp.div_error_ms - err) < 0.1 and mp.off_grid == (name == "off_grid")
    assert metric_position(beats[:3], R, R, 40.0) is None


def test_real_wp24prec060_plan_triage_makes_no_repaint_call():
    """REAL-AI-OUTPUT (saved take + saved preflight of the live run, MOCK engine counting calls): the 4 cue-001 hits
    that consumed 12 repaint calls live (hit-004/006/009/010, all in blocking DENSITY_CONFLICTs) are triaged before any
    call. Full 3-cue replay: qa/evidence/5090/vid/wp25b_impl/wp25b_budget_replay.py."""
    art = RUN / "out" / "artifacts" / "wp24prec060__arrangement.json"
    src = TAKES / "vid_2992e471_cue-001_s1184265203_v0_e2c2c3.wav"
    if not (art.exists() and src.exists()):
        pytest.skip("saved wp24prec060 run absent")
    import soundfile as sf
    rep = json.loads(art.read_text(encoding="utf-8"))["arrangement"]["report"]
    sheet = json.loads((RUN / "out" / "artifacts" / "wp24prec060__cuesheet.json").read_text(encoding="utf-8"))
    blocking = {c["id"] for c in rep["preflight"]["blocking_conflicts"]}
    conf = [{**c, "blocking": c["id"] in blocking} for c in rep["conflicts"] if c["id"].startswith("cue-001.")]
    hits = [NS(**{k: h[k] for k in ("id", "cue_id", "hit_class", "kind", "target_us", "tolerance_ms", "accent_ok",
                                    "recipe", "weight")}) for h in sheet["cuesheet"]["hit_points"]
            if h["cue_id"] == "cue-001"]
    y, sr = sf.read(str(src), dtype="float64", always_2d=True)
    calls: list = []
    a = AR.Arranger("cue-001", y.T, sr, AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=86, accents_enabled=True,
                                                          repaint_enabled=True, capabilities_repaint=True),
                    regen=_regen(calls), budget=BG.Budget(18, 660.0), preflight_conflicts=conf)
    out = a.run(AR.hit_specs(hits, 0, "precision", 25.0))
    assert calls == []
    for hid in ("hit-004", "hit-006", "hit-009", "hit-010"):
        assert out[hid]["step_status"] == "UNRESOLVED" and out[hid]["reason_code"] == AR.R_CLUSTER


# =============================================================================== 5. mode gating / engine flags
def test_mode_gating_is_unchanged():
    specs = AR.hit_specs([hp("m", 7.0)], 0, "precision", 25.0)
    calls: list = []
    for mode, extra, want in (("emotional", {"repaint_enabled": True}, ("NATIVE", "WARP")),
                              ("scene_sync", {}, ("NATIVE", "WARP", "BAR_EDIT")),
                              ("scene_sync", {"repaint_enabled": True}, ("NATIVE", "WARP", "BAR_EDIT", "REPAINT")),
                              ("precision", {}, ("NATIVE", "WARP", "BAR_EDIT", "ACCENT", "REPAINT"))):
        a = AR.Arranger("c1", clicks(), R, AR.ArrangeOptions(mode=mode, fps=25.0, gen_bpm=120,
                                                             capabilities_repaint=True, **extra),
                        regen=_regen(calls), budget=BG.Budget(12, 420.0))
        assert a.steps_for(AR.hit_specs([hp("m", 7.0)], 0, mode, 25.0)[0]) == want
    a = AR.Arranger("c1", clicks(gap=(5.6, 8.4)), R, AR.ArrangeOptions(mode="scene_sync", fps=25.0, gen_bpm=120,
                                                                       capabilities_repaint=True),
                    regen=_regen(calls), budget=BG.Budget(12, 420.0))
    out = a.run(AR.hit_specs([hp("m", 7.0)], 0, "scene_sync", 25.0), phase_align=False)
    assert calls == [] and "REPAINT" not in [x["step"] for x in out["m"]["attempts"]]   # Scene Sync: no repaint
    assert out["m"]["step_status"] in AR.STATUSES
    assert specs[0].hit_class == "mandatory"


def test_repaint_mode_and_strength_are_forwarded_only_when_set():
    h = NS(python_exe=Path("py"), harness=Path("h.py"))
    base = dict(name="n", task="repaint", dit="acestep-v15-turbo", caption="c", lyrics="", instrumental=True,
                bpm=86, keyscale="", duration=10.0, seed=1, steps=8, guidance=1.0, out_dir=Path("."),
                src_audio=Path("s.wav"), repaint_start=2.0, repaint_end=4.0)
    cmd = HarnessAdapter.build_command(h, AdapterRequest(**base, repaint_mode="conservative", repaint_strength=0.3))
    assert "--repaint-mode=conservative" in cmd and "--repaint-strength=0.3" in cmd
    cmd0 = HarnessAdapter.build_command(h, AdapterRequest(**base))
    assert not any(x.startswith(("--repaint-mode", "--repaint-strength")) for x in cmd0)   # harness defaults
    assert sc.REPAINT_MODES == ("conservative", "balanced", "aggressive")
