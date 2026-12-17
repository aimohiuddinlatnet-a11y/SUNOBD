"""WP-19 tests: the arranger's mode-gated, measurement-verified correction ladder (CPU only).

FIXTURE NOTICE: all audio here is SYNTHETIC (a click track over a quiet sine at 48 kHz) and the "engine" is a labelled
fake regen callback (FIXTURE, not AI). These tests check the ladder logic, verification and typed outcomes; they are
not evidence of musical quality or of sync on real model output. No GPU, no ACE-Step.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.generate import AdapterRequest, HarnessAdapter  # noqa: E402
from app.video_score.planner import grid_controls, repaint_window  # noqa: E402

R = AR.R
BPM = 120


def clicks(dur=10.0, bpm=BPM, gap=None, extra=()):
    """FIXTURE: click track (1 kHz bursts on every beat) over a quiet 110 Hz sine; `gap` = (s, e) without clicks."""
    n = int(dur * R)
    y = 0.03 * np.sin(2 * np.pi * 110 * np.arange(n) / R)
    per = 60.0 / bpm
    times = [k * per for k in range(int(dur / per) + 1) if not (gap and gap[0] <= k * per < gap[1])] + list(extra)
    for t0 in times:
        s = int(round(t0 * R))
        m = min(n - s, int(0.03 * R))
        if m > 0:
            ph = np.arange(m) / R
            y[s:s + m] += 0.8 * np.sin(2 * np.pi * 1000 * ph) * np.exp(-ph * 120)
    return np.stack([y, y])


def hp(hid, t, cls="mandatory", kind="cut", tol=40.0, accent_ok=True, recipe=None):
    return NS(id=hid, cue_id="c1", hit_class=cls, kind=kind, target_us=int(round(t * 1e6)), tolerance_ms=tol,
              accent_ok=accent_ok, recipe=recipe, weight=0.5)


def arranger(mode, hits, audio=None, regen=None, budget=None, **opt):
    specs = AR.hit_specs(hits, 0, mode, 25.0)
    a = AR.Arranger("c1", clicks(gap=(5.6, 8.4)) if audio is None else audio, R,
                    AR.ArrangeOptions(mode=mode, fps=25.0, gen_bpm=BPM, **opt), regen=regen, budget=budget)
    return a, specs


def steps(out, hid):
    return [x["step"] for x in out[hid]["attempts"]]


HITS = [hp("n", 2.0), hp("w", 4.04), hp("a", 7.0)]


# --- ladder per mode -----------------------------------------------------------------------------------------
def test_precision_ladder_native_warp_accent_with_verified_reverts():
    a, specs = arranger("precision", HITS, accents_enabled=True)
    out = a.run(specs, phase_align=False)
    assert out["n"]["step_status"] == "HONOURED" and out["n"]["method"] == "NATIVE"
    assert out["w"]["method"] == "WARP"
    assert out["a"]["method"] == "ACCENT_SYNTH"
    # candidates that did not MEASURE within tolerance were rejected and are not claimed: exactly one accent placed
    acc_att = [x for x in out["a"]["attempts"] if x["step"] == "ACCENT_SYNTH"]
    assert acc_att[-1]["result"] == "honoured"
    assert all(x["result"] == "rejected" for x in acc_att[:-1])
    assert len(a.state.accents) == 1 and a.state.accents[0]["provenance"] == "synthetic accent"
    # the claim is the measurement: a confident event within tolerance of each honoured hit
    for h in specs:
        e = AR.measure(a.state.events, h.target, h.tolerance_ms, sc.policy_for("precision").min_hit_confidence)
        assert e is not None and abs(e.sample - h.target) / R * 1000 <= h.tolerance_ms
    st = a.stretch_stats()
    assert st["violations"] == 0 and st["max_dev_pct"] <= 8.0 + 1e-9


def test_scene_sync_has_no_accent_or_repaint_unless_enabled():
    a, specs = arranger("scene_sync", HITS)
    out = a.run(specs, phase_align=False)
    assert out["a"]["step_status"] == "UNRESOLVED" and out["a"]["reason_code"]
    assert set(steps(out, "a")) <= {"NATIVE", "WARP", "BAR_EDIT"}
    assert not a.state.accents
    a2, specs2 = arranger("scene_sync", HITS, accents_enabled=True)
    out2 = a2.run(specs2, phase_align=False)
    assert out2["a"]["method"] == "ACCENT_SYNTH"
    assert a2.steps_for(specs2[2]) == ("NATIVE", "WARP", "BAR_EDIT", "ACCENT")


def test_emotional_never_accents_and_scopes_to_arc():
    hits = [hp("cut", 2.0, cls="preferred"), hp("clx", 7.0, cls="preferred", kind="climax"),
            hp("end", 9.5, cls="preferred", kind="ending")]
    a, specs = arranger("emotional", hits, accents_enabled=True, ai_accents=True, repaint_enabled=True)
    out = a.run(specs, phase_align=False)
    assert out["cut"]["step_status"] == "EXCLUDED_BY_MODE"
    for hid in ("clx", "end"):
        assert set(steps(out, hid)) <= {"NATIVE", "WARP"}
        assert out[hid]["method"] in (None, "NATIVE", "WARP")
    assert not a.state.accents and not np.any(a.state.layer)
    assert a.steps_for(specs[1]) == ("NATIVE", "WARP")
    # the hard guard: even a direct call cannot place an accent in Emotional
    assert a._try_accent(specs[1], specs) is False
    assert a.attempts["clx"][-1]["reason"] == "ACCENT_FORBIDDEN"


def test_optional_hits_are_measured_never_corrected():
    a, specs = arranger("precision", [hp("o", 7.0, cls="optional")], accents_enabled=True)
    out = a.run(specs, phase_align=False)
    assert steps(out, "o") == ["NATIVE"]
    assert out["o"]["reason_code"] == "OPTIONAL_NOT_TARGETED" and not a.state.accents


def test_mandatory_never_dropped_and_typed_reasons():
    hits = HITS + [hp("x", 12.5), hp("y", 7.02)]           # x outside the take; y collides with a's accent
    a, specs = arranger("precision", hits, accents_enabled=True)
    out = a.run(specs, phase_align=False)
    assert set(out) == {h.id for h in specs}
    assert out["x"]["step_status"] == "UNRESOLVED" and out["x"]["reason_code"] == "OUT_OF_CUE"
    for v in out.values():
        if v["step_status"] != "HONOURED":
            assert v["reason_code"] in AR.REASONS


def test_warp_respects_stretch_limit_exactly():
    # event 120 ms early, 0.5 s after an honoured event: 24 % stretch -> typed STRETCH_LIMIT, nothing rendered
    a, specs = arranger("precision", [hp("n", 2.0), hp("far", 2.62)])
    out = a.run(specs, phase_align=False)
    warp = [x for x in out["far"]["attempts"] if x["step"] == "WARP"]
    assert warp and warp[0]["result"] == "rejected" and warp[0]["reason"] == "STRETCH_LIMIT"
    assert a.state.warp is None


def test_tolerance_is_never_loosened():
    s = AR.hit_specs([hp("t", 1.0, tol=500.0)], 0, "precision", 25.0)[0]
    assert s.tolerance_ms == s.tolerance_policy_ms < 500.0 and s.tolerance_hit_ms == 500.0
    s2 = AR.hit_specs([hp("t", 1.0, tol=5.0)], 0, "precision", 25.0)[0]
    assert s2.tolerance_ms == 5.0


def test_phase_alignment_is_trim_or_pad_and_labelled():
    a, specs = arranger("precision", HITS, accents_enabled=True)
    a.run(specs)
    if a.phase["applied"]:
        sh = a.phase["shift_samples"]
        assert -sc.PHASE_MAX_TRIM_S * R <= sh <= sc.PHASE_MAX_PAD_MS / 1000 * R
        assert a.state.edits[0]["kind"] == "phase_shift" and a.state.edits[0]["label"] == "edit of AI take"


# --- repaint, budget, composite ------------------------------------------------------------------------------
def _fake_regen(calls, mode="good"):
    """FIXTURE engine (not AI): returns the source with a click at the hit (good) or loud noise (bad seams)."""
    def regen(kind, src, window, purpose, seed):
        calls.append((kind, window, purpose, seed))
        y = src.copy()
        a, b = window
        if mode == "good":
            s = 7 * R
            ph = np.arange(int(0.03 * R)) / R
            y[:, s:s + ph.size] += 0.8 * np.sin(2 * np.pi * 1000 * ph) * np.exp(-ph * 120)
        else:
            y[:, a:b] = np.random.default_rng(seed).normal(0, 0.9, (y.shape[0], b - a))
        return y, {"ai_output": False, "fixture": True, "wall_s": 0.01}
    return regen


def test_repaint_honours_hit_composited_over_original():
    calls: list = []
    a, specs = arranger("precision", [hp("a", 7.0, accent_ok=False)], regen=_fake_regen(calls),
                        budget=AR.Budget(12, 420.0), capabilities_repaint=True, focus_hit="a",
                        strategy="repaint")
    base0 = a.state.base.copy()
    out = a.run(specs, phase_align=False)
    assert steps(out, "a")[:2] == ["NATIVE", "REPAINT"]
    assert out["a"]["method"] == "REPAINT", out["a"]["attempts"]
    assert len(calls) == 1 and calls[0][0] == "repaint"
    w0, w1 = calls[0][1]
    assert w1 - w0 >= sc.REPAINT_MIN_WINDOW_S * R - 1
    assert np.array_equal(a.state.base[:, :w0], base0[:, :w0])         # bit-exact outside the window
    assert np.array_equal(a.state.base[:, w1:], base0[:, w1:])
    ed = [e for e in a.state.edits if e["kind"] == "repaint"][0]
    assert ed["label"] == "FIXTURE stub (not AI)" and ed["composited_over_original"] is True


def test_repaint_seam_outside_envelope_is_rejected():
    calls: list = []
    a, specs = arranger("precision", [hp("a", 7.0, accent_ok=False)], regen=_fake_regen(calls, "bad"),
                        budget=AR.Budget(12, 420.0), capabilities_repaint=True, focus_hit="a", strategy="repaint")
    base0 = a.state.base.copy()
    out = a.run(specs, phase_align=False)
    assert out["a"]["step_status"] == "UNRESOLVED" and out["a"]["reason_code"] == "CONTINUITY_REJECTED"
    assert len(calls) == sc.REPAINT_MAX_ATTEMPTS and len({c[3] for c in calls}) == len(calls)    # fresh seeds
    assert np.array_equal(a.state.base, base0)                           # reverted


def test_gpu_budget_exhausted_is_typed_and_engine_not_called():
    calls: list = []
    b = AR.Budget(0, 0.0)
    a, specs = arranger("precision", [hp("a", 7.0, accent_ok=False)], regen=_fake_regen(calls), budget=b,
                        capabilities_repaint=True, focus_hit="a", strategy="repaint")
    out = a.run(specs, phase_align=False)
    assert not calls
    assert out["a"]["reason_code"] == "GPU_BUDGET_EXHAUSTED"
    d = b.to_dict()
    assert d["exceeded"] is True and d["code"] == "GPU_BUDGET_EXCEEDED"


def test_repaint_unavailable_without_probe():
    calls: list = []
    a, specs = arranger("precision", [hp("a", 7.0, accent_ok=False)], regen=_fake_regen(calls),
                        budget=AR.Budget(12, 420.0), capabilities_repaint=False, focus_hit="a",
                        strategy="repaint")
    out = a.run(specs, phase_align=False)
    assert not calls and out["a"]["reason_code"] == "REPAINT_UNAVAILABLE"


def test_gpu_budget_tiers():
    assert sc.gpu_budget(15) == (12, 420) and sc.gpu_budget(30) == (12, 420)
    assert sc.gpu_budget(60) == (18, 660) and sc.gpu_budget(180) == (40, 1500)


def test_composite_is_bit_exact_outside_window():
    rng = np.random.default_rng(0)
    base, rep = rng.normal(size=(2, R * 3)), rng.normal(size=(2, R * 3))
    out = AR.composite(base, rep, R, 2 * R)
    assert np.array_equal(out[:, :R], base[:, :R]) and np.array_equal(out[:, 2 * R:], base[:, 2 * R:])
    x = int(sc.REPAINT_CROSSFADE_MS / 1000 * R)
    assert np.array_equal(out[:, R + x:2 * R - x], rep[:, R + x:2 * R - x])


# --- determinism / persistence -------------------------------------------------------------------------------
def test_deterministic():
    r = []
    for _ in range(2):
        a, specs = arranger("precision", HITS, accents_enabled=True)
        out = a.run(specs)
        r.append((AR._sha(a.state.music), AR._sha(a.state.layer),
                  {k: (v["step_status"], v["method"], v["step_sample"]) for k, v in out.items()}))
    assert r[0] == r[1]


def test_state_roundtrip(tmp_path):
    a, specs = arranger("precision", HITS, accents_enabled=True)
    a.run(specs, phase_align=False)
    AR.save_state(a.state, tmp_path / "s")
    st = AR.load_state(tmp_path / "s")
    b = AR.Arranger("c1", st.base, R, a.opts, state=st)
    assert np.allclose(b.state.music, a.state.music, atol=1e-6)
    assert np.allclose(b.state.layer, a.state.layer, atol=1e-6)


def test_density_conflict_is_reported_not_forced():
    hits = [hp("a", 7.0), hp("b", 7.15)]
    a, specs = arranger("precision", hits, accents_enabled=True)
    a._try_bar_edit = lambda h, hs: False          # isolate the accent step (bar edits could also land these)
    out = a.run(specs, phase_align=False)
    assert out["a"]["method"] == "ACCENT_SYNTH"
    if out["b"]["step_status"] != "HONOURED":
        assert "ACCENT_DENSITY_CAP" in [x["reason"] for x in out["b"]["attempts"]]
    assert len(a.state.accents) <= 1


# --- planner / adapter plumbing ------------------------------------------------------------------------------
def test_pulse_caption_and_meter_only_for_pulse_modes():
    ctl = {"caption": "quiet ambient pads", "bpm": 90}
    grid = {"gen_bpm": 104, "meter": "4/4"}
    for mode in ("scene_sync", "precision"):
        o = grid_controls(ctl, grid, mode)
        assert o["bpm"] == 104 and o["timesignature"] == "4"
        assert o["caption"].startswith(sc.PULSE_CAPTION) and "clear drums" in o["caption"]
    e = grid_controls(ctl, grid, "emotional")
    assert e["caption"] == "quiet ambient pads" and e["bpm"] == 104
    assert sc.PLAN_METERS == ("4/4",)


def test_build_command_flags():
    h = NS(python_exe=Path("py"), harness=Path("h.py"))
    req = AdapterRequest(name="n", task="repaint", dit="acestep-v15-turbo", caption="c", lyrics="", instrumental=True,
                         bpm=104, keyscale="", duration=10.0, seed=1, steps=8, guidance=1.0, out_dir=Path("."),
                         src_audio=Path("s.wav"), repaint_start=2.0, repaint_end=4.0, timesignature="4",
                         chunk_mask_mode="explicit")
    cmd = HarnessAdapter.build_command(h, req)
    assert "--timesignature=4" in cmd and "--chunk-mask-mode=explicit" in cmd and "--bpm=104" in cmd
    req2 = AdapterRequest(name="n", task="text2music", dit="d", caption="c", lyrics="", instrumental=True, bpm=None,
                          keyscale="", duration=10.0, seed=1, steps=8, guidance=1.0, out_dir=Path("."))
    cmd2 = HarnessAdapter.build_command(h, req2)
    assert not any(x.startswith(("--timesignature", "--chunk-mask-mode")) for x in cmd2)


def test_repaint_window_bounds():
    a, b = repaint_window(7 * R, 10 * R, R, bpm=120)
    assert a < 7 * R < b and b - a >= 2 * R and 0 <= a and b <= 10 * R
    a, b = repaint_window(int(0.1 * R), 10 * R, R, bpm=120)
    assert a == 0 and b - a >= 2 * R
    with pytest.raises(Exception):
        repaint_window(11 * R, 10 * R, R, bpm=120)
