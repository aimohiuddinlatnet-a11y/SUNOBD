"""WP-15: central scoring config + HARD stretch/slew policy (boundary, ramp, tail-hold, blocking, doc consistency).

All audio is synthetic DSP fixture; these tests prove the policy maths, not AI music quality.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.l23 import errors as l23_errors
from app.l23.errors import ErrorCode, L23Error, install_error_handlers
from app.video_score import scoring_config as sc
from app.video_score.models import HitPoint
from app.video_score.router import router
from app.video_score.sync import render_plan as rp
from app.video_score.sync.policy import CEILING, SLEW_LIMIT, STRETCH_LIMIT, assert_warp, check_warp
from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan
from app.video_score.sync.warp import WarpMap, WarpPair, WarpResult, build_warp, solve_samples

from .test_wp06_synth import SR, click_track

ROOT = Path(__file__).resolve().parents[4]
LIMITS = {"emotional": 3, "scene_sync": 6, "precision": 6}          # percent, documented DEFAULT values (Precision 8 is opt-in)
MODES = list(LIMITS)


# ----------------------------------------------------------------------------- central config
def test_config_values_are_the_documented_ones():
    for mode, pct in LIMITS.items():
        p = sc.policy_for(mode)
        assert abs(p.stretch_limit * 100 - pct) < 1e-12 and p.slew_limit == 0.03
    assert sc.SCENE_SYNC_STRETCH_LIMIT == 0.06                       # owner requirement
    assert sc.PRECISION_STRETCH_LIMIT == 0.08 and sc.PRECISION_DEFAULT_STRETCH_LIMIT == 0.06
    assert sc.PRECISION_STRETCH_LIMIT_STATUS == "OWNER_AUTHORISED_OPTIONAL_8PCT"
    assert sc.policy_for("precision").stretch_limit == 0.06 and not sc.policy_for("precision").extended
    ext = sc.policy_for("precision", extended=True)
    assert ext.stretch_limit == 0.08 and ext.extended and ext.stretch_limit_status == sc.PRECISION_STRETCH_LIMIT_STATUS
    assert sc.policy_for("scene_sync", extended=True).stretch_limit == 0.06      # opt-in reaches Precision only
    assert sc.policy_for("emotional", extended=True).stretch_limit == 0.03
    with sc.extended_stretch(True):
        assert sc.policy_for("precision").stretch_limit == 0.08 and sc.policy_for("scene_sync").stretch_limit == 0.06
    assert sc.policy_for("precision").stretch_limit == 0.06                       # scope restored
    assert sc.extended_requested("precision", {"precision_extended_stretch": True})
    assert not sc.extended_requested("scene_sync", {"precision_extended_stretch": True})
    assert not sc.extended_requested("precision", {}) and not sc.extended_requested("precision", {"precision_extended_stretch": "yes"})
    assert sc.ABSOLUTE_STRETCH_CEILING == 0.12 and sc.SLEW_LIMIT == 0.03
    with pytest.raises(ValueError):
        sc.policy_for("nonsense")                                    # no silent default mode


def test_policy_objects_reject_values_beyond_the_ceilings():
    with pytest.raises(ValueError):
        sc.ModePolicy("x", 0.1201, 0.03, 0, 0.5)
    with pytest.raises(ValueError):
        sc.ModePolicy("x", 0.05, 0.0301, 0, 0.5)
    sc.ModePolicy("x", 0.12, 0.03, 0, 0.5)                           # exactly the ceilings is allowed


def test_config_hash_is_deterministic_canonical_and_sensitive():
    h = sc.config_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", h) and h == sc.ScoringConfig().config_hash == sc.CONFIG.config_hash
    assert sc.CONFIG.canonical_json() == sc.ScoringConfig().canonical_json()
    pol = tuple(dataclasses.replace(p, stretch_limit=0.07) if p.mode == "precision" else p
                for p in sc.CONFIG.policies)
    assert sc.ScoringConfig(policies=pol).config_hash != h           # a limit change is visible in the hash


def test_build_warp_overrides_can_only_tighten():
    with pytest.raises(L23Error) as e:
        build_warp([WarpPair("a", 2.0, 2.1)], 5.0, mode="emotional", max_change=0.06)
    assert e.value.code == ErrorCode.POLICY_VIOLATION
    with pytest.raises(L23Error):
        build_warp([WarpPair("a", 2.0, 2.1)], 5.0, mode="precision", slew=0.04)
    r = build_warp([WarpPair("a", 2.0, 2.1)], 5.0, mode="precision", max_change=0.04)   # 5 % > tightened 4 %
    assert r.unreachable and "cap" in r.unreachable[0].reason


def test_error_code_registered_with_status_and_hint():
    assert ErrorCode.POLICY_VIOLATION in l23_errors.HTTP_STATUS and ErrorCode.POLICY_VIOLATION in l23_errors.DEFAULT_HINTS


# ----------------------------------------------------------------------------- stretch boundary (exact, integer samples)
@pytest.mark.parametrize("mode", MODES)
def test_stretch_at_limit_passes_and_one_sample_over_fails(mode):
    L = sc.policy_for(mode).stretch_limit
    dm = 100000
    at = round(dm * (1 + L))
    below = round(dm * (1 - L))
    for dv in (at, below):                                           # +L and -L, exactly at the limit
        assert check_warp([0, dm], [0, dv], L) == []
    over = check_warp([0, dm], [0, at + 1], L)
    assert [v.code for v in over] == [STRETCH_LIMIT] and over[0].value > L
    assert [v.code for v in check_warp([0, dm], [0, below - 1], L)] == [STRETCH_LIMIT]


@pytest.mark.parametrize("mode", MODES)
def test_build_warp_pair_at_limit_honoured_and_limit_plus_epsilon_rejected(mode):
    L = sc.policy_for(mode).stretch_limit
    at = 2.0 * (1 + L)
    assert build_warp([WarpPair("p", 2.0, at)], 6.0, mode=mode).honoured == ["p"]
    r = build_warp([WarpPair("p", 2.0, at + 1 / 48000)], 6.0, mode=mode)           # one sample more
    assert r.honoured == [] and r.unreachable[0].hit_id == "p" and "cap" in r.unreachable[0].reason
    assert r.max_ratio_deviation == 0.0                                           # nothing rendered out of policy


def test_absolute_ceiling_is_reported_separately():
    codes = {v.code for v in check_warp([0, 100000], [0, 112001], 0.12)}
    assert codes == {STRETCH_LIMIT, CEILING} or codes == {STRETCH_LIMIT} | {CEILING}
    assert check_warp([0, 100000], [0, 112000], 0.12) == []


# ----------------------------------------------------------------------------- slew boundary
def test_slew_exactly_at_limit_passes_over_fails_both_directions():
    m = [0, 48000, 96000]
    assert check_warp(m, [0, 48000, 48000 + 49440], 0.06) == []                   # r 1.00 -> 1.03: s = 3.000 %
    assert check_warp(m, [0, 48000, 48000 + 46560], 0.06) == []                   # r 1.00 -> 0.97: s = 3.000 %
    over = check_warp(m, [0, 48000, 48000 + 49441], 0.06)
    assert [v.code for v in over] == [SLEW_LIMIT] and 0.03 < over[0].value < 0.0301
    assert [v.code for v in check_warp(m, [0, 48000, 48000 + 46559], 0.06)] == [SLEW_LIMIT]
    assert check_warp(m, [0, 48000, 48000 + 49439], 0.06) == []                   # 2.998 %


def test_slew_is_relative_not_absolute_and_interior_only():
    # r 1.06 -> 1.0918 would be 0.0318 absolute but 3.0 % relative -> allowed; relative definition is exact
    dm = 100000
    v1 = round(dm * 1.06)
    assert check_warp([0, dm, 2 * dm], [0, v1, v1 + round(dm * 1.06 * 1.03)], 0.12) == []
    assert check_warp([0, dm], [0, round(dm * 1.06)], 0.06) == []               # a single segment has no interior bp


def test_slew_over_limit_triggers_ramp_insertion_not_a_warning():
    nodes = [(0, 0), (96000, 96000), (192000, 96000 + round(96000 * 1.0301))]    # anchors alone: s = 3.01 %
    assert check_warp([n[0] for n in nodes], [n[1] for n in nodes], 0.06)
    sol = solve_samples(nodes, 0.06, 0.03, 48000)
    assert sol is not None and len(sol) > len(nodes)                             # ramp points inserted
    assert check_warp([n[0] for n in sol], [n[1] for n in sol], 0.06, 0.03) == []
    assert {n for n in nodes} <= {tuple(map(int, n)) for n in sol}               # every anchor kept exactly


@pytest.mark.parametrize("mode", MODES)
def test_ramped_warp_is_compliant_for_every_mode(mode):
    L = sc.policy_for(mode).stretch_limit
    r = build_warp([WarpPair("a", 4.0, 4.0 * (1 + 0.9 * L)), WarpPair("b", 8.0, 8.0 * (1 - 0.0))], 12.0, mode=mode)
    mm, vv = r.map.samples(48000)
    assert check_warp(mm, vv, L, 0.03) == []
    assert r.max_slew <= 0.03 and r.max_ratio_deviation <= L + 1e-12
    if r.honoured == ["a", "b"]:
        assert r.ramp_points > 0                                                 # 0.9 L -> 1.0 step needs a ramp


def test_infeasible_chain_rejects_hit_with_typed_slew_reason_never_warns():
    r = build_warp([WarpPair("a", 0.4, 0.42), WarpPair("b", 0.6, 0.61)], 5.0)
    assert r.honoured == ["a"] and r.unreachable[0].hit_id == "b"
    assert "slew" in r.unreachable[0].reason and r.warnings == []
    mm, vv = r.map.samples(48000)
    assert check_warp(mm, vv, 0.06) == []


def test_b020_regression_6p5_percent_step_is_no_longer_emitted():
    r = build_warp([WarpPair("a", 2.0, 2.04), WarpPair("b", 4.0, 3.95)], 6.0)     # old output: ratios 1.02 -> 0.955
    assert r.max_slew <= 0.03 + 1e-12
    assert r.map.ratios()[0] != pytest.approx(1.02) or r.max_slew == 0.0


# ----------------------------------------------------------------------------- tail hold
def test_tail_holds_last_ratio_instead_of_snapping_to_one():
    r = build_warp([WarpPair("a", 2.0, 2.1)], 10.0)
    assert r.map.hold_ratio == pytest.approx(1.05)
    assert float(r.map.music_to_video(10.0)) == pytest.approx(2.1 + 1.05 * 8.0)
    assert float(r.map.video_to_music(2.1 + 1.05 * 8.0)) == pytest.approx(10.0)
    ratios = r.map.ratios()
    assert ratios[-1] == pytest.approx(1.05)                                      # no trailing ratio-1 segment


def test_no_anchor_is_identity():
    r = build_warp([], 5.0)
    assert r.map.hold_ratio == 1.0 and float(r.map.music_to_video(3.0)) == 3.0 and r.max_ratio_deviation == 0.0


def test_rendered_tail_is_stretched_at_held_ratio():
    sr = SR
    y = click_track(120, 14.0)
    r = build_warp([WarpPair("a", 2.0, 2.1)], 14.0, sr=sr)
    from app.video_score.sync.stretch import apply_warp
    out = apply_warp(y[None, :] if y.ndim == 1 else y, sr, r.map, int(15 * sr))
    # clicks every 0.5 s of music -> 0.525 s of output after the anchor: 6th click after anchor at 2.1 + 0.525 * k
    env = np.abs(out[0])
    peaks = [t for t in np.arange(2.1 + 0.525, 12.0, 0.525)
             if env[int((t - 0.015) * sr): int((t + 0.015) * sr)].max() > 0.1]
    assert len(peaks) >= 15                                                       # tail clicks land on the held grid


# ----------------------------------------------------------------------------- determinism / hard gate
def test_build_warp_deterministic():
    pairs = [WarpPair("a", 2.0, 2.04), WarpPair("b", 4.0, 3.95), WarpPair("c", 7.0, 7.1)]
    a, b = build_warp(pairs, 9.0, mode="precision"), build_warp(pairs, 9.0, mode="precision")
    assert np.array_equal(a.map.music_s, b.map.music_s) and np.array_equal(a.map.video_s, b.map.video_s)
    assert a.honoured == b.honoured and a.config_hash == b.config_hash == sc.config_hash()


def test_assert_warp_raises_typed_policy_violation_with_details():
    with pytest.raises(L23Error) as e:
        assert_warp([0, 48000], [0, 60000], "scene_sync")
    assert e.value.code == ErrorCode.POLICY_VIOLATION and e.value.status == 422
    assert {v["code"] for v in e.value.violations} == {STRETCH_LIMIT, CEILING}
    assert_warp([0, 48000], [0, 50880], "scene_sync")                             # exactly 6 %: allowed


def test_violating_warp_blocks_render(monkeypatch):
    bad = WarpResult(WarpMap(np.array([0.0, 4.0]), np.array([0.0, 5.0])), ["x"], [], [], 0.06, 0.03, "scene_sync",
                     48000, 0, sc.config_hash())                                   # r = 1.25
    monkeypatch.setattr(rp, "build_warp", lambda *a, **k: bad)
    with pytest.raises(L23Error) as e:
        render_plan([MusicSegment(click_track(120, 12.0), SR)], [], [], 10.0, RenderSettings(mode="scene_sync"))
    assert e.value.code == ErrorCode.POLICY_VIOLATION


def test_render_settings_no_longer_carry_policy_knobs():
    s = RenderSettings()
    assert not hasattr(s, "max_tempo_change") and not hasattr(s, "enforce_slew")


BASE = [2.0, 6.0, 9.5, 15.0, 20.5]


def _hits(offsets, snap="beat"):
    return [HitPoint(id=f"h{i}", cue_id="c", target_us=int(round((b + o) * 1e6)), kind="cut", weight=0.8, snap=snap,
                     tolerance_ms=40) for i, (b, o) in enumerate(zip(BASE, offsets))]


@pytest.mark.parametrize("mode", MODES)
def test_render_stamps_policy_and_respects_mode_limit(mode):
    r = render_plan([MusicSegment(click_track(120, 32.0), SR)], _hits([0.03, -0.03, 0.04, -0.04, 0.02]), [], 30.0,
                    RenderSettings(mode=mode, sync_strength=0.8))
    p = r.report.policy
    L = sc.policy_for(mode).stretch_limit
    assert p["config_hash"] == sc.config_hash() and p["mode"] == mode and p["violations"] == 0
    assert p["max_stretch_deviation"] <= L + 1e-9 and p["max_slew"] <= 0.03 + 1e-9
    assert r.report.to_dict()["policy"]["config_hash"] == sc.config_hash()


def test_render_hits_needing_more_than_limit_are_reported_with_typed_reason():
    hp = _hits([0.03, -0.03, 0.04, -0.04, 0.02])
    hp[2] = hp[2].model_copy(update={"target_us": int(round((9.5 + 0.35) * 1e6)), "tolerance_ms": 400})
    r = render_plan([MusicSegment(click_track(120, 32.0), SR)], hp, [], 30.0,
                    RenderSettings(mode="scene_sync", sync_strength=0.8))
    for h in r.report.hits:
        assert h.status != "HONOURED" or abs(h.error_ms) <= h.tolerance_ms
    assert r.report.policy["max_stretch_deviation"] <= 0.06 + 1e-9


def test_precision_8pct_is_opt_in_and_reaches_a_hit_the_6pct_default_cannot():
    hp = [HitPoint(id="h0", cue_id="c", target_us=int(round(3.2e6)), kind="cut", weight=0.9, snap="beat", tolerance_ms=40)]
    seg = [MusicSegment(click_track(120, 32.0), SR)]
    d = render_plan(seg, hp, [], 30.0, RenderSettings(mode="precision", sync_strength=0.8))
    e = render_plan(seg, hp, [], 30.0, RenderSettings(mode="precision", sync_strength=0.8, extended_stretch=True))
    assert d.report.hits[0].status == "SYNC_UNREACHABLE" and d.report.policy["stretch_limit"] == 0.06
    assert d.report.policy["precision_extended_stretch"] is False and d.report.policy["max_stretch_deviation"] <= 0.06
    assert e.report.hits[0].status == "HONOURED" and abs(e.report.hits[0].error_ms) <= 40
    p = e.report.policy
    assert p["precision_extended_stretch"] is True and p["stretch_limit"] == 0.08 and 0.06 < p["max_stretch_deviation"] <= 0.08
    # the flag never loosens another mode, and the 8 % ceiling is never exceeded
    sy = render_plan(seg, hp, [], 30.0, RenderSettings(mode="scene_sync", sync_strength=0.8, extended_stretch=True))
    assert sy.report.policy["stretch_limit"] == 0.06 and sy.report.policy["precision_extended_stretch"] is False
    with pytest.raises(L23Error):                                      # a 7 % warp is a POLICY_VIOLATION without the opt-in
        assert_warp([0, 48000, 96000], [0, 48000 + 3360, 96000 + 3360 + 48000 * 0.07 // 1], "precision")
    with sc.extended_stretch(True):
        assert_warp([0, 48000, 96000], [0, 48000 + 3360, 96000 + 3360 + 48000 * 0.07 // 1], "precision") is None
    with pytest.raises(L23Error):
        with sc.extended_stretch(True):
            assert_warp([0, 48000], [0, 48000 + 48000 * 0.09 // 1], "precision")      # 9 % exceeds even the opt-in


# ----------------------------------------------------------------------------- read-only route
def test_scoring_config_route():
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(router)
    c = TestClient(app)
    j = c.get("/api/video-score/scoring-config").json()
    assert j["config_hash"] == sc.config_hash() and j["config"]["modes"]["scene_sync"]["stretch_limit"] == 0.06
    assert j["pending_owner_approval"] == []
    assert j["precision_opt_in"]["stretch_limit"] == 0.08 and j["precision_opt_in"]["default_stretch_limit"] == 0.06
    assert j["precision_opt_in"]["listening_approval"] is None
    assert c.post("/api/video-score/scoring-config", json={}).status_code == 405   # read-only


# ----------------------------------------------------------------------------- docs == code
def _table_after(text: str, heading_prefix: str) -> list[tuple]:
    start = text.index(heading_prefix)
    nxt = re.search(r"\n#{2,3} ", text[start + len(heading_prefix):])
    block = text[start: start + len(heading_prefix) + (nxt.start() if nxt else len(text))]
    rows = []
    for ln in block.splitlines():
        if ln.startswith("|") and not re.match(r"^\|[-| ]+\|$", ln):
            rows.append(tuple(c.strip() for c in ln.strip().strip("|").split("|")))
    return rows[1:]                                                              # drop the header row


def test_design_doc_table_equals_code():
    text = (ROOT / "docs" / "VID_PRECISION_DESIGN.md").read_text(encoding="utf-8")
    assert _table_after(text, "### 2.2") == sc.table_rows()


def test_architecture_doc_policy_table_equals_code_and_has_no_12_percent_budget():
    text = (ROOT / "docs" / "VID_ARCHITECTURE.md").read_text(encoding="utf-8")
    assert _table_after(text, "### 7.1") == sc.architecture_rows()
    assert "+/-12 percent" not in text and "budget +/-12" not in text
    assert "PENDING_OWNER_APPROVAL" in text
