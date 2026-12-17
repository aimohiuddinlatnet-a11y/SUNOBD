"""WP-06 DSP tests: intensity shaping, ducking, ending, exact duration, metrics.

FIXTURE NOTICE: synthetic tones/noise with known ground truth only. Proves the DSP maths; it is NOT evidence of AI
music quality and marks no VID row as PASS.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from app.video_score.sync.duration import force_exact_length, frame_count, parse_fps, target_samples
from app.video_score.sync.ducking import (apply_ducking, duck_envelope_db, merge_regions,
                                          sidechain_filter_description)
from app.video_score.sync.ending import apply_ending, resolve_end_marker
from app.video_score.sync.intensity_shape import apply_intensity, limit_peaks
from app.video_score.sync.metrics import HitResult, SyncReport, audio_sanity, finalize_stats

from .test_wp06_synth import SR, noise_bed, rms_db, tone


def test_ducking_depth_within_1db_at_region_centre_and_dialogue_untouched():
    music = noise_bed(20.0)[None, :]
    dialogue = [(5.0, 9.0), (12.0, 13.5)]
    for depth in (6.0, 9.0, 14.0):
        out, g = apply_ducking(music, SR, dialogue, depth_db=depth, attack_ms=80, release_ms=400, lookahead_ms=120)
        for a, b in dialogue:
            c = int((a + b) / 2 * SR)
            sl = slice(c - SR // 20, c + SR // 20)
            measured = rms_db(music[0, sl]) - rms_db(out[0, sl])
            assert abs(measured - depth) <= 1.0                       # within 1 dB of the requested depth
        free = slice(int(16 * SR), int(18 * SR))
        assert np.allclose(out[0, free], music[0, free])              # outside regions: untouched
    assert 0.0 < g.min() <= 1.0 and g.max() <= 1.0


def test_ducking_attack_release_lookahead_timing():
    env = duck_envelope_db(10 * SR, SR, [(4.0, 6.0)], depth_db=12, attack_ms=100, release_ms=500, lookahead_ms=150)
    at = lambda t: env[int(round(t * 1000))]
    assert at(3.80) == pytest.approx(0.0, abs=0.01)                   # not yet
    assert at(3.85 + 0.100) == pytest.approx(-12.0, abs=0.01)         # fully down exactly attack_ms after lookahead start
    assert at(4.0) == pytest.approx(-12.0, abs=0.01)                  # already down when speech starts (lookahead)
    assert at(6.0 + 0.5) == pytest.approx(0.0, abs=0.01) and -12 < at(6.25) < 0  # release ramp
    assert float(env.max()) <= 0.0


def test_ducking_overlap_merge_and_short_region_partial_and_deterministic():
    assert merge_regions([(1, 3), (2, 4), (6, 7)]) == [(1, 4), (6, 7)]
    env = duck_envelope_db(4 * SR, SR, [(1.0, 1.04)], depth_db=12, attack_ms=100, lookahead_ms=0)
    assert env.min() > -12.0                                          # a 40 ms word cannot reach full depth (documented)
    a = apply_ducking(noise_bed(3.0)[None], SR, [(1, 2)])[0]
    b = apply_ducking(noise_bed(3.0)[None], SR, [(1, 2)])[0]
    assert a.tobytes() == b.tobytes()
    assert "sidechaincompress" in sidechain_filter_description()
    same, g = apply_ducking(noise_bed(1.0)[None], SR, [])
    assert np.all(g == 1.0)


def test_intensity_gain_direction_crescendo_and_no_clipping():
    bed = (tone(220, 20.0, 0.25) + tone(5000, 20.0, 0.1))[None, :]
    low, _ = apply_intensity(bed, SR, [0.1] * 200, 10)
    high, _ = apply_intensity(bed, SR, [0.9] * 200, 10)
    mid = slice(8 * SR, 12 * SR)
    assert rms_db(high[0, mid]) - rms_db(low[0, mid]) > 3.0           # editable curve changes level gently
    assert rms_db(high[0, mid]) - rms_db(low[0, mid]) < 12.0
    cres, info = apply_intensity(bed, SR, [0.5] * 200, 10, climax_s=15.0, build_s=5.0, climax_db=3.0)
    assert rms_db(cres[0, int(14.5 * SR):int(15.5 * SR)]) > rms_db(cres[0, int(5 * SR):int(6 * SR)]) + 1.5
    loud = np.clip(tone(300, 5.0, 1.0)[None, :] * 1.0, -1, 1)
    out, _ = apply_intensity(loud, SR, [1.0] * 50, 10, climax_s=3.0)
    assert np.isfinite(out).all() and np.abs(out).max() <= 0.98 + 1e-9   # never clips
    assert np.abs(limit_peaks(tone(100, 1.0, 5.0)[None], SR)).max() <= 0.98 + 1e-9


def test_ending_styles_land_exactly_on_video_end():
    total = target_samples(20.0, SR)
    bed = tone(200, 25.0, 0.5)[None, :]                                # music longer than the video
    fade, i1 = apply_ending(bed, SR, total, resolve_end_marker(20.0), "fade", fade_s=2.0)
    assert fade.shape[1] == total and fade[0, -1] == 0.0 and abs(fade[0, total - 2 * SR - 10]) > 0 \
        and np.abs(fade[0, :total - 2 * SR]).max() > 0.45
    ring, i2 = apply_ending(bed, SR, total, resolve_end_marker(20.0, last_cut_s=17.0, style="ring_out"), "ring_out",
                            ring_out_s=1.5)
    assert ring.shape[1] == total and ring[0, -1] == 0.0
    assert np.abs(ring[0, int(16.9 * SR):int(17.0 * SR)]).max() > 0.45 and np.abs(ring[0, int(18.6 * SR):]).max() == 0.0
    near, _ = apply_ending(bed, SR, total, 19.0, "ring_out", ring_out_s=1.5)   # decay lands exactly on last sample
    assert near[0, -1] == 0.0 and np.abs(near[0, int(19.0 * SR) + 1000]) > 0.0
    hard, i3 = apply_ending(bed, SR, total, 18.0, "hard_stop")
    assert np.abs(hard[0, int(18.0 * SR):]).max() == 0.0 and np.abs(hard[0, int(17.9 * SR):int(17.99 * SR)]).max() > 0
    assert abs(np.diff(hard[0, int(17.98 * SR):int(18.0 * SR)])).max() < 0.05      # fade, no click
    short, _ = apply_ending(tone(200, 5.0)[None], SR, total, 10.0, "fade")
    assert short.shape[1] == total                                      # never exceeds nor falls short
    assert resolve_end_marker(20.0) == 18.0 and resolve_end_marker(20.0, user_end_s=99) == 20.0
    assert resolve_end_marker(20.0, last_cut_s=16.5) == 16.5 and resolve_end_marker(20.0, style="hard_stop") == 20.0


@pytest.mark.parametrize("dur", [15.0, 30.0, 40.0, 60.0, 180.0])
def test_exact_length_for_all_target_durations(dur):
    for src in (dur - 0.37, dur + 0.37, dur):
        y = tone(330, src, 0.5)[None, :]
        out, info = force_exact_length(y, SR, dur, "25/1")
        assert out.shape[1] == round(dur * SR) == info.target_samples and info.error_samples == 0
        assert np.isfinite(out).all()
        if src != dur:
            assert abs(out[0, -1]) == 0.0                              # tail faded inside the last 8 ms: no click
            assert np.abs(np.diff(out[0, -int(0.02 * SR):])).max() < 0.05


@pytest.mark.parametrize("fps,num", [("24/1", 24), ("25/1", 25), ("30/1", 30), ("30000/1001", 29.97)])
def test_frame_accurate_duration(fps, num):
    out, info = force_exact_length(tone(100, 10.0)[None], SR, 10.0, fps)
    assert info.frames == round(10.0 * parse_fps(fps)) == frame_count(10.0, fps)
    assert abs(info.audio_vs_frames_ms) <= info.frame_duration_ms     # within one video frame
    assert info.fps == fps


def test_metrics_report_json_and_sanity_checks():
    rep = SyncReport(mode="precision", sample_rate=SR, fps="25/1")
    rep.hits = [HitResult("a", "cut", 1000.0, 1010.0, 10.0, "HONOURED"), HitResult("b", "cut", 2000.0, 1980.0, -20.0,
                "HONOURED"), HitResult("c", "cut", 3000.0, 3500.0, 500.0, "SYNC_UNREACHABLE", detail="cap")]
    finalize_stats(rep)
    assert rep.hits_honoured == 2 and rep.hits_total == 3
    assert rep.max_abs_error_ms == 20.0 and rep.mean_abs_error_ms == 15.0 and 19.0 < rep.p95_abs_error_ms <= 20.0
    d = json.loads(rep.to_json())
    assert d["hits"][2]["status"] == "SYNC_UNREACHABLE"               # unreachable hit stays visible
    assert "fixture" in d["note"].lower() or "synthetic" in d["note"].lower()
    assert json.loads(rep.to_json()) == d
    ok = audio_sanity(tone(100, 1.0, 0.5)[None], SR)
    assert ok["ok"] and ok["nan_count"] == 0 and ok["clip_samples"] == 0 and ok["true_peak_dbtp"] < 0
    bad = tone(100, 1.0, 1.5)[None]
    bad[0, 10] = np.nan
    s = audio_sanity(bad, SR)
    assert not s["ok"] and s["nan_count"] == 1 and s["clip_samples"] > 0
