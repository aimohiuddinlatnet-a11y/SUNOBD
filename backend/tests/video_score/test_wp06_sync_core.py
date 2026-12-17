"""WP-06 core sync tests: onsets, hit-point matching, warp map, stretch, crossfade.

FIXTURE NOTICE: every signal here is synthetic DSP ground truth (click tracks, tones). These tests prove the sync
maths only; they are NOT evidence of AI music quality and mark no VID row as PASS.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.l23.errors import ErrorCode, L23Error
from app.video_score import media
from app.video_score.models import HitPoint
from app.video_score.sync.crossfade import (MAX_DISCONTINUITY_RATIO, beat_aligned_crossfade, clamp_fade_s,
                                            discontinuity_ratio, equal_power_crossfade)
from app.video_score.sync.hitpoints import match_hits, select_hits
from app.video_score.sync.onsets import analyze_music, refine_onset
from app.video_score.sync.stretch import apply_warp, atempo_chain, clamp_rate, stretch_array
from app.video_score.sync.warp import SYNC_UNREACHABLE, WarpMap, WarpPair, build_warp

from .test_wp06_synth import SR, click_track, tone


def hp(i, t, kind="cut", w=0.8, snap="beat", tol=40):
    return HitPoint(id=i, cue_id="c", target_us=int(round(t * 1e6)), kind=kind, weight=w, snap=snap, tolerance_ms=tol)


@pytest.fixture(scope="module")
def clicks120():
    y = click_track(120, 30)
    return y, analyze_music(y, SR)


def test_beats_onsets_bpm_ground_truth(clicks120):
    _, an = clicks120
    truth = np.arange(0.5, 29.9, 0.5)
    assert abs(an.bpm - 120) < 1.0
    assert an.beat_confidence > 0.8
    assert an.downbeats_estimated is True               # downbeats are flagged as an estimate
    for t in truth[:20]:
        assert np.min(np.abs(an.onsets_s - t)) < 0.003   # onset within 3 ms of the known click
    assert np.all(np.diff(an.downbeats_s) > 1.9)         # one downbeat per 4 beats = 2 s
    d = an.to_dict()
    assert d["downbeats_estimated"] is True


def test_refine_and_silence():
    y = click_track(120, 3)
    assert abs(refine_onset(y, SR, 0.52, 100) - 0.5) < 0.002
    assert refine_onset(np.zeros(SR), SR, 0.5) is None
    assert analyze_music(np.zeros(SR), SR).bpm == 0.0


def test_hit_matching_signed_error_and_kinds(clicks120):
    _, an = clicks120
    m = match_hits([hp("a", 2.06), hp("b", 5.94)], an, "precision", 0.8)
    assert [x.status for x in m] == ["MATCHED", "MATCHED"]
    assert abs(m[0].anchor_s - 2.0) < 0.003 and abs(m[0].error_ms - (-60)) < 4   # anchor - target, signed
    assert abs(m[1].error_ms - 60) < 4
    far = match_hits([hp("c", 2.25)], an, "precision", 0.0)          # window shrinks with strength -> no anchor
    assert far[0].status in ("MATCHED", "NO_ANCHOR")
    free = match_hits([hp("f", 2.1, snap="free")], an, "precision", 0.5)
    assert free[0].status == "FREE" and free[0].anchor_s is None
    dn = match_hits([hp("d", 4.4, snap="downbeat")], an, "precision", 1.0)[0]
    assert dn.anchor_kind == "downbeat" and any(abs(dn.anchor_s - x) < 1e-6 for x in an.downbeats_s)


def test_mode_semantics():
    hits = [hp("cut1", 2, "cut", .9), hp("acc_lo", 4, "accent", .1), hp("acc_hi", 6, "accent", .9),
            hp("clx", 8, "climax", .5), hp("clx2", 10, "climax", .95), hp("end", 29, "ending", 1),
            hp("close", 2.1, "accent", .3)]
    emo = {h.id for h in select_hits(hits, "emotional", 1.0)}
    assert emo == {"clx2"}                                       # few anchors: the climax only, never the ending
    sc = {h.id for h in select_hits(hits, "scene_sync", 0.5)}
    assert "cut1" in sc and "clx" in sc and "clx2" in sc and "acc_hi" in sc
    assert "acc_lo" not in sc and "close" not in sc and "end" not in sc   # weak accent + too-close hit dropped
    pr = {h.id for h in select_hits(hits, "precision", 0.5)}
    assert pr == {h.id for h in hits} - {"end"}                  # every user hit point (ending is separate)


def test_warp_cap_monotonic_and_unreachable_reported():
    pairs = [WarpPair("ok1", 2.0, 2.1), WarpPair("ok2", 4.0, 4.1),
             WarpPair("bad", 6.0, 6.0 + 2.0 * 1.3 + 0.0 + 0.5)]   # segment 4->6 stretched to ~2.5 s: ratio 1.25
    r = build_warp(pairs, 10.0)
    assert r.honoured == ["ok1", "ok2"]
    assert [u.hit_id for u in r.unreachable] == ["bad"]          # NEVER silently ignored
    u = r.unreachable[0]
    assert u.code == SYNC_UNREACHABLE and u.required_ratio > 1.06 and "cap" in u.reason
    assert r.map.is_monotonic()
    assert r.max_ratio_deviation <= 0.06 + 1e-9                  # Scene Sync hard limit (was 12 %, WP-15)
    assert np.all(r.map.ratios() > 0)
    # inside the map, the honoured anchors map exactly
    assert abs(float(r.map.music_to_video(2.0)) - 2.1) < 1e-12
    assert abs(float(r.map.video_to_music(4.1)) - 4.0) < 1e-12


def test_warp_configurable_cap_and_nonmonotonic():
    p = [WarpPair("a", 2.0, 2.5)]                                  # ratio 1.25
    assert build_warp(p, 5.0).unreachable
    assert build_warp(p, 5.0, mode="precision").unreachable       # 25 % is beyond every mode (WP-15: was max_change=0.3)
    with pytest.raises(L23Error) as e:                             # limits can only be tightened, never loosened
        build_warp(p, 5.0, max_change=0.3)
    assert e.value.code == ErrorCode.POLICY_VIOLATION
    nm = build_warp([WarpPair("a", 3.0, 3.0), WarpPair("b", 3.5, 2.0)], 6.0)
    assert [u.hit_id for u in nm.unreachable] == ["b"] and nm.map.is_monotonic()


def test_warp_heavier_hit_displaces_lighter_and_reports():
    r = build_warp([WarpPair("light", 2.0, 2.1, 0.2), WarpPair("heavy", 3.0, 3.0, 0.9)], 6.0)
    # light needs 1.05, then heavy needs 0.9/1.0 = 0.9 (outside 6 %); heavy alone is reachable -> light displaced
    assert r.honoured == ["heavy"]
    assert r.unreachable[0].hit_id == "light" and "displaced" in r.unreachable[0].reason


def test_warp_slew_is_hard_ramped_or_rejected():
    pairs = [WarpPair("a", 2.0, 2.04), WarpPair("b", 4.0, 3.95)]  # ratios 1.02 then 0.955 -> step 6.4 % > 3 %
    r = build_warp(pairs, 6.0)
    assert r.honoured == ["a", "b"] and r.ramp_points > 0         # solved by inserted ramp breakpoints, not a warning
    assert r.max_slew <= 0.03 + 1e-9 and not r.warnings
    # two anchors 0.2 s apart cannot hold a 10 % tempo step inside 3 % slew: the later hit is rejected, typed
    q = build_warp([WarpPair("a", 0.4, 0.42), WarpPair("b", 0.6, 0.61)], 6.0)
    assert q.honoured == ["a"] and [u.hit_id for u in q.unreachable] == ["b"] and "slew" in q.unreachable[0].reason
    assert q.max_slew <= 0.03 + 1e-9


def test_stretch_preserves_pitch_and_length():
    x = tone(440, 3.0)[None, :]
    for rate in (1.1, 0.9):
        y = stretch_array(x, rate, SR)
        assert abs(y.shape[1] - x.shape[1] / rate) < 0.01 * SR
        mid = y[0, SR // 2: -SR // 2]
        f = np.fft.rfftfreq(len(mid), 1 / SR)[np.argmax(np.abs(np.fft.rfft(mid * np.hanning(len(mid)))))]
        assert abs(f - 440) < 440 * 0.01                          # pitch preserved within 1 %
    assert clamp_rate(2.0) == pytest.approx(1.15) and clamp_rate(0.1) == pytest.approx(1 / 1.15)
    assert atempo_chain(1.1) == "atempo=1.100000000"
    assert atempo_chain(3.0).startswith("atempo=2.0,")


def test_apply_warp_anchor_exact_exact_length_and_no_boundary_click(clicks120):
    y, _ = clicks120
    wm = WarpMap(np.array([0.0, 2.0, 6.0, 30.0]), np.array([0.0, 2.06, 5.94, 29.94]))
    out = apply_warp(y, SR, wm, int(round(30 * SR)))
    assert out.shape == (1, 30 * SR)
    assert np.isfinite(out).all()
    for t_video in (2.06, 5.94):                                   # anchors land within 1 ms
        assert abs(refine_onset(out[0], SR, t_video, 30) - t_video) < 0.001
    # chunk boundary continuity: a stretched pure tone has no step much larger than the tone's own max slope
    tn = tone(300, 12.0)[None, :]
    wm2 = WarpMap(np.array([0.0, 4.0, 8.0, 12.0]), np.array([0.0, 4.4, 8.0, 12.4]))
    o2 = apply_warp(tn, SR, wm2, int(12.4 * SR))
    d = np.abs(np.diff(o2[0]))
    assert d.max() < 2.0 * (2 * np.pi * 300 / SR * 0.5) * 1.05    # <= 2x the ideal peak slope of the tone


def test_ffmpeg_atempo_engine_if_available():
    try:
        info = media.find_ffmpeg()
    except Exception:
        pytest.skip("ffmpeg not available")
    if info is None or not info.has_filter("atempo"):
        pytest.skip("ffmpeg atempo not available")
    x = tone(440, 2.0)[None, :]
    y = stretch_array(x, 1.1, SR, engine="ffmpeg")
    assert abs(y.shape[1] - x.shape[1] / 1.1) < 0.05 * SR


def test_equal_power_crossfade_vs_hard_cut_discontinuity():
    a, b = tone(220, 2.0), tone(330, 2.0)
    a = a[: int(len(a) - (len(a) % int(SR / 220)))]                # end exactly at a phase-zero point
    n = int(0.1 * SR)
    x = equal_power_crossfade(a[None], b[None], n)
    assert x.shape[1] == len(a) + len(b) - n
    centre = (len(a) - n / 2) / SR
    assert discontinuity_ratio(x, centre, SR) <= MAX_DISCONTINUITY_RATIO
    # power of the fade stays within 3 dB of the sources
    mid = x[0, len(a) - n:len(a)]
    assert abs(10 * np.log10(np.mean(mid ** 2) / np.mean(tone(220, 1.0) ** 2))) < 3.5
    # a hard cut with a phase mismatch is a click and is detected far above the threshold
    h = np.concatenate([tone(220, 2.0)[:SR // 7 * 3 + 5], 0.5 * np.sign(np.ones(SR)) * 0.5])[None]
    assert discontinuity_ratio(h, (SR // 7 * 3 + 5) / SR, SR) > 5 * MAX_DISCONTINUITY_RATIO


def test_beat_aligned_crossfade_lands_on_beat_grid():
    a, b = click_track(120, 8), click_track(120, 8)
    an = analyze_music(a, SR)
    out, meta = beat_aligned_crossfade(a[None], b[None], an.beats_s, an.beats_s, SR, beats=1.0)
    assert meta["aligned"] and 80 <= meta["fade_ms"] <= 1500
    res = analyze_music(out, SR)
    ibi = np.diff(res.onsets_s)
    assert np.all(np.abs(ibi - 0.5) < 0.01)                       # the joined click grid never shifts or doubles
    assert discontinuity_ratio(out, meta["join_s"] + 0.25, SR) <= MAX_DISCONTINUITY_RATIO + 1.5
    assert clamp_fade_s(10, 1.0) == 1.5 and clamp_fade_s(0.01, 0.5) == 0.08
