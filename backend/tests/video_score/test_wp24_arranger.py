"""WP-24 tests: the arranger's 'honoured' must survive a conservative measurement on the MIX (B026), adaptive accent
gain with a musical cap, repaint gated by the capability probe + mix criterion, measured grid facts for
BAR_EDIT_INFEASIBLE, and the ARRANGEMENT_CONFLICT / GPU_BUDGET_EXCEEDED error codes.

FIXTURE NOTICE: unless a test says REAL-AI-OUTPUT, all audio is SYNTHETIC (sines, noise, clicks at 48 kHz) and the
"engine" is a labelled fake regen callback (FIXTURE, not AI). REAL-AI-OUTPUT tests read ACE-Step takes saved by the
live run arrss030 (qa/evidence/5090/audio, read only, skipped when absent) and assert MEASURED properties only. No GPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.l23 import errors as l23_errors  # noqa: E402
from app.l23.errors import ErrorCode, L23Error  # noqa: E402
from app.video_score import jobs, planner  # noqa: E402
from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.arrange import edit as E  # noqa: E402
from app.video_score.sync.events import detect_events, nearest_event  # noqa: E402

R = AR.R
ROOT = Path(__file__).resolve().parents[4]
AUDIO = ROOT / "qa" / "evidence" / "5090" / "audio"


def pad(dur=10.0, amp=0.25, noise=0.0, seed=5):
    """FIXTURE: sustained low pad (80/160/240 Hz) + optional white noise; no onsets."""
    t = np.arange(int(dur * R)) / R
    y = amp * (np.sin(2 * np.pi * 80 * t) + 0.5 * np.sin(2 * np.pi * 160 * t + 0.3)
               + 0.3 * np.sin(2 * np.pi * 240 * t + 1.0)) / 1.8
    if noise:
        y = y + noise * np.random.default_rng(seed).standard_normal(y.size)
    return y


def burst(y, t0, f, amp, ms=30.0, tau_ms=5.0):
    s = int(round(t0 * R))
    ph = np.arange(int(ms / 1000 * R)) / R
    y = y.copy()
    y[s:s + ph.size] += amp * np.sin(2 * np.pi * f * ph) * np.exp(-ph * 1000 / tau_ms)
    return y


def hp(hid, t, cls="preferred", kind="cut", tol=40.0, accent_ok=True, recipe=None):
    return NS(id=hid, cue_id="c1", hit_class=cls, kind=kind, target_us=int(round(t * 1e6)), tolerance_ms=tol,
              accent_ok=accent_ok, recipe=recipe, weight=0.5)


def run(mode, y, hits, **opt):
    specs = AR.hit_specs(hits, 0, mode, 25.0)
    a = AR.Arranger("c1", np.stack([y, y]), R, AR.ArrangeOptions(mode=mode, fps=25.0, gen_bpm=120, **opt))
    return a, specs, a.run(specs, phase_align=False)


def acc_attempts(out, hid):
    return [x for x in out[hid]["attempts"] if x["step"] in ("ACCENT_SYNTH", "ACCENT_AI")]


# --- B026: adaptive accent gain, verified on the mix ------------------------------------------------------------
def test_accent_is_raised_step_by_step_until_confirmed_on_the_mix_and_reports_the_audible_kind():
    a, specs, out = run("precision", pad(amp=0.1, noise=0.005), [hp("a", 6.0)], accents_enabled=True)
    o = out["a"]
    assert o["step_status"] == "HONOURED" and o["method"] == "ACCENT_SYNTH", o["attempts"]
    hon = [x for x in acc_attempts(out, "a") if x["result"] == "honoured"][0]["detail"]
    assert hon["audible_kind"] in sc.ACCENT_CANDIDATE_KINDS
    assert hon["level_db"] <= sc.ACCENT_MAX_OVER_MUSIC_DB
    for att in acc_attempts(out, "a"):
        for t in (att.get("detail") or {}).get("trials", []):
            assert t["level_db"] <= sc.ACCENT_MAX_OVER_MUSIC_DB + 1e-9          # never above the musical cap
    levels = [t["level_db"] for t in hon["trials"]]
    assert levels == sorted(levels) and levels[0] == sc.ACCENT_GAIN_LADDER_DB[0]  # raised step by step
    # the claim survives the conservative criterion on the cue mix
    st = a.state
    assert AR.confirm_in_cue(st.cbuf, specs[0].target, specs[0].tolerance_ms).confirmed
    assert st.accents[0]["verified"] is True and st.accents[0]["level_db"] == hon["level_db"]


def test_accent_at_cap_without_confirmation_is_placed_not_verified_and_not_loud():
    """Loud bed (peak ceiling binds): the accent cannot be confirmed within the cap. It is kept at the FIRST ladder
    level (never the loud cap level), the mandatory hit is PLACED_NOT_VERIFIED, never HONOURED, never dropped."""
    a, specs, out = run("precision", pad(amp=0.6, noise=0.03), [hp("m", 6.0, cls="mandatory")], accents_enabled=True)
    o = out["m"]
    assert o["step_status"] == AR.PLACED_NOT_VERIFIED and o["reason_code"] == AR.R_ACCENT_INAUDIBLE
    assert "m" not in a.honoured
    assert [x["result"] for x in acc_attempts(out, "m")][-1] == "placed_not_verified"
    kinds = {x["detail"]["accent_kind"] for x in acc_attempts(out, "m") if x["result"] == "rejected"}
    assert set(sc.ACCENT_CANDIDATE_KINDS) <= kinds                      # every suited kind was tried
    assert len(a.state.accents) == 1
    acc = a.state.accents[0]
    assert acc["verified"] is False and acc["level_db"] == sc.ACCENT_GAIN_LADDER_DB[0]
    cr = a.cue_report()
    assert cr["placed_not_verified"] == ["m"] and cr["accents"][0]["verified"] is False


def test_native_requires_both_detectors():
    """A soft band-limited event at the hit: WP-13 alone would honour it; the arranger does not (NO_CONFIRMED_EVENT),
    and with no further step that lands the outcome is PLACED_NOT_VERIFIED."""
    y = burst(pad(), 6.0, 7000, 0.05)
    e = nearest_event(detect_events(y, R, track_beats=False).events, 6.0, 40.0, min_confidence=0.6)
    assert e is not None
    a, specs, out = run("scene_sync", y, [hp("s", 6.0, tol=80.0)])
    o = out["s"]
    nat = o["attempts"][0]
    assert nat["step"] == "NATIVE" and nat["result"] == "rejected" and nat["reason"] == AR.R_NO_CONFIRMED
    assert nat["detail"]["confirm"]["confirmed"] is False
    assert o["step_status"] == AR.PLACED_NOT_VERIFIED and o["reason_code"] == AR.R_NO_CONFIRMED
    assert a.baseline["s"]["wp13_event"] is True and a.baseline["s"]["honoured"] is False


# --- REPAINT: capability probe + mix criterion + seams ----------------------------------------------------------
def _clickbed(dur=10.0, gap=(5.6, 8.4)):
    y = pad(dur, amp=0.08)
    for k in range(int(dur / 0.5) + 1):
        t0 = k * 0.5
        if not (gap[0] <= t0 < gap[1]) and t0 < dur - 0.05:
            y = burst(y, t0, 1000, 0.8)
    return y


def _regen(calls, kind):
    def regen(k, src, window, purpose, seed):
        calls.append((k, window, seed))
        y = src.copy()
        s = 7 * R
        ph = np.arange(int(0.03 * R)) / R
        if kind == "loud":
            y[:, s:s + ph.size] += 0.8 * np.sin(2 * np.pi * 1000 * ph) * np.exp(-ph * 200)
        else:                        # soft band-limited event: WP-13 may see it, the mix criterion does not
            y[:, s:s + ph.size] += 0.03 * np.sin(2 * np.pi * 7000 * ph) * np.exp(-ph * 200)
        return y, {"ai_output": False, "fixture": True, "wall_s": 0.01}
    return regen


@pytest.mark.parametrize("kind,honoured", [("loud", True), ("soft", False)])
def test_repaint_is_accepted_only_when_the_mix_criterion_confirms(kind, honoured):
    calls: list = []
    specs = AR.hit_specs([hp("r", 7.0, cls="mandatory", accent_ok=False)], 0, "precision", 25.0)
    y = _clickbed()
    a = AR.Arranger("c1", np.stack([y, y]), R, AR.ArrangeOptions(
        mode="precision", fps=25.0, gen_bpm=120, capabilities_repaint=True, focus_hit="r", strategy="repaint"),
        regen=_regen(calls, kind), budget=AR.Budget(12, 420.0))
    out = a.run(specs, phase_align=False)
    rp = [x for x in out["r"]["attempts"] if x["step"] == "REPAINT"]
    assert calls and rp
    if honoured:
        assert out["r"]["method"] == "REPAINT" and rp[-1]["result"] == "honoured"
        assert AR.confirm_in_cue(a.state.cbuf, specs[0].target, specs[0].tolerance_ms).confirmed
    else:
        assert out["r"]["step_status"] != "HONOURED" and all(x["result"] != "honoured" for x in rp)
        assert len(calls) == sc.REPAINT_MAX_ATTEMPTS                  # every seed tried, none accepted


def test_repaint_probe_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv(sc.REPAINT_PROBE_ENV, raising=False)
    monkeypatch.setattr(planner, "WORKSPACE_ROOT", tmp_path)
    assert planner.resolve_repaint_probe(None) == (None, "none")       # default absent -> nothing
    probe = tmp_path / sc.REPAINT_PROBE_DEFAULT
    probe.parent.mkdir(parents=True)
    probe.write_text(json.dumps({"models": {"acestep-v15-turbo": {"repaint": {"ok": True}}}}), encoding="utf-8")
    p, src = planner.resolve_repaint_probe(None)
    assert p == probe and src.startswith("default:") and str(tmp_path) not in src     # label, never a path
    other = tmp_path / "x.json"
    other.write_text(json.dumps({"models": {"m": {"repaint": {"ok": False}}}}), encoding="utf-8")
    monkeypatch.setenv(sc.REPAINT_PROBE_ENV, str(other))
    assert planner.resolve_repaint_probe(None) == (other, "env:" + sc.REPAINT_PROBE_ENV)
    assert planner.resolve_repaint_probe("cfg.json") == (Path("cfg.json"), "config")
    # jobs: the arranger's repaint capability comes from the probe; generation capabilities are unchanged
    monkeypatch.delenv(sc.REPAINT_PROBE_ENV, raising=False)
    monkeypatch.delenv("VS_CAPABILITIES", raising=False)
    monkeypatch.setattr(jobs.config, "capabilities_path", None)
    caps, label = jobs._repaint_caps()
    assert caps is not None and caps.supports("acestep-v15-turbo", "repaint") and label.startswith("default:")
    assert jobs._caps() is None
    probe.unlink()
    assert jobs._repaint_caps() == (None, "none")


def test_real_capability_probe_says_repaint_ok_for_the_default_model():
    """The evidence probe (RTX 5090 run) that the default resolves to, when present: repaint ok for the planner's
    default model. Availability only; G3/G4 limits are enforced by the mix criterion and the seam envelope."""
    p = ROOT / sc.REPAINT_PROBE_DEFAULT
    if not p.is_file():
        pytest.skip("capability probe evidence not present")
    caps = planner.load_capabilities(p)
    assert caps.source == "probe" and caps.supports(planner.DEFAULT_MODEL, "repaint")


# --- grid facts / meter ---------------------------------------------------------------------------------------
def test_planned_meter_is_passed_to_the_grid_and_refusal_is_explained():
    y = _clickbed(gap=(5.6, 8.4))
    specs = AR.hit_specs([hp("b", 7.0, cls="mandatory", accent_ok=False)], 0, "scene_sync", 25.0)
    a = AR.Arranger("c1", np.stack([y, y]), R, AR.ArrangeOptions(mode="scene_sync", fps=25.0, gen_bpm=120,
                                                                  beats_per_bar=3))
    out = a.run(specs, phase_align=False)
    be = [x for x in out["b"]["attempts"] if x["step"] == "BAR_EDIT"]
    assert be and be[0]["reason"] == AR.R_BAR_INFEASIBLE and be[0]["detail"]["grid_refusal"] == E.METER_UNSUPPORTED
    gf = a.cue_report()["grid_facts"]
    assert gf["expected_beats_per_bar"] == 3 and gf["refusal"] == E.METER_UNSUPPORTED
    assert gf["gen_bpm"] == 120 and abs(gf["drift_pct"]) < 2.0 and gf["min_confidence"] == E.GRID_MIN_CONFIDENCE


def _real(prefix):
    hits = sorted(AUDIO.glob(prefix + "*/*.wav"))
    if not hits:
        pytest.skip(f"REAL-AI-OUTPUT take {prefix} not present")
    import soundfile as sf
    y, sr = sf.read(str(hits[0]), dtype="float64", always_2d=True)
    return AR.to_rate(y, sr)


@pytest.mark.parametrize("prefix,gen_bpm,shift", [("vid_8f4b33a0_cue-001", 110, -44830),
                                                  ("vid_8f4b33a0_cue-002", 94, -16421)])
def test_real_ai_takes_grid_is_editable_before_and_after_phase_shift(prefix, gen_bpm, shift):
    """REAL-AI-OUTPUT (arrss030 source takes, ACE-Step turbo, measured properties only): the grid the BAR_EDIT step
    uses is editable on the take and on the phase-shifted take the arranger edits (shift = the live run's phase
    trim). So the 5 BAR_EDIT_INFEASIBLE in arrss030 are not caused by measuring the trimmed / padded take."""
    x = _real(prefix)
    g0 = E.measure_grid(x, R, expected_bpm=gen_bpm, expected_beats_per_bar=4)
    g1 = E.measure_grid(AR._shift_start(x, shift), R, expected_bpm=gen_bpm, expected_beats_per_bar=4)
    for g in (g0, g1):
        assert g.editable, g.refusal
        assert abs(g.bpm / gen_bpm - 1) < 0.01
    assert abs(g0.confidence - g1.confidence) < 0.1


def test_real_ai_take_bar_edit_refusal_is_geometric_and_reported():
    """REAL-AI-OUTPUT (arrss030 cue-001 take, phase trim as live): the dense cut cluster at 11.2-12.6 s is closer than
    one measured bar to the nearest honoured event, so no whole-bar edit can move one hit without moving the honoured
    one. Every such refusal carries the numbers (gap < bar) and the cue report carries the measured grid facts."""
    x = _real("vid_8f4b33a0_cue-001")
    x = AR._shift_start(x, -44830)
    ts = (2.68, 11.2, 11.4, 11.64, 11.84, 12.04, 12.28, 12.44, 12.6, 13.05, 16.28)
    hits = [hp(f"h{i:02d}", t, tol=80.0) for i, t in enumerate(ts)]
    specs = AR.hit_specs(hits, 0, "scene_sync", 25.0)
    a = AR.Arranger("c1", x, R, AR.ArrangeOptions(mode="scene_sync", fps=25.0, gen_bpm=110, beats_per_bar=4))
    out = a.run(specs, phase_align=False)
    gf = a.cue_report()["grid_facts"]
    assert gf is not None and gf["gen_bpm"] == 110 and abs(gf["drift_pct"]) < 1.0
    geo = [x["detail"] for o in out.values() for x in o["attempts"]
           if x["step"] == "BAR_EDIT" and x["reason"] == AR.R_BAR_INFEASIBLE and "gap_ms" in (x.get("detail") or {})]
    assert geo, "expected geometric BAR_EDIT refusals in the dense cluster"
    for d in geo:
        assert d["grid_editable"] is True and d["editable_downbeats_in_gap"] == 0
        # either the hit sits less than one bar after an honoured event, or only bar 0 precedes it (not editable)
        assert d["gap_ms"] < d["bar_ms"] + 1e-6 or d["downbeat_index_before_hit"] in (None, 0)
    cluster = [d for d in geo if 11000 <= d["hit_ms"] <= 12700]
    assert cluster and all(d["gap_ms"] < d["bar_ms"] for d in cluster)
    for o in out.values():                                              # nothing claimed without confirmation
        assert o["step_status"] in AR.STATUSES


# --- error codes / budget / persistence -------------------------------------------------------------------------
def test_error_codes_registered_with_409_and_hints():
    for c in (ErrorCode.ARRANGEMENT_CONFLICT, ErrorCode.GPU_BUDGET_EXCEEDED):
        assert l23_errors.HTTP_STATUS[c] == 409 and l23_errors.DEFAULT_HINTS[c]
        e = L23Error(c, "x")
        assert e.status == 409 and e.to_dict()["error"]["code"] == c.value
    assert AR.Budget(0, 0.0).to_dict()["code"] is None
    b = AR.Budget(0, 0.0)
    b.can_call()
    assert b.to_dict()["code"] == ErrorCode.GPU_BUDGET_EXCEEDED.value


def test_export_gate_check_raises_arrangement_conflict(monkeypatch):
    from app.video_score.arrange import report as RP
    gate = {"blocked": True, "unresolved_mandatory": [{"hit_id": "h1"}], "arrangement_id": "a"}
    monkeypatch.setattr(RP, "export_gate", lambda pid: dict(gate))
    with pytest.raises(L23Error) as ei:
        jobs.export_gate_check("p", False, actor="t")
    assert ei.value.code == ErrorCode.ARRANGEMENT_CONFLICT and ei.value.status == 409


def test_state_roundtrip_keeps_accent_level_and_verification(tmp_path):
    a, specs, out = run("precision", pad(amp=0.6, noise=0.03), [hp("m", 6.0, cls="mandatory")], accents_enabled=True)
    AR.save_state(a.state, tmp_path / "s")
    st = AR.load_state(tmp_path / "s")
    assert [(x["level_db"], x["verified"]) for x in st.accents] == [(x["level_db"], x["verified"])
                                                                     for x in a.state.accents]
    b = AR.Arranger("c1", st.base, R, a.opts, state=st)
    assert np.allclose(b.state.layer, a.state.layer, atol=1e-6)


def test_confirm_criterion_is_own_implementation():
    """The independent verifier (scripts/vid_sync_verify.py) must stay independent: nothing here imports it."""
    lines = Path(CF.__file__).read_text(encoding="utf-8").splitlines()
    imports = [x for x in lines if x.startswith(("import ", "from "))]
    assert not [x for x in imports if "vid_sync_verify" in x or "scripts" in x]
