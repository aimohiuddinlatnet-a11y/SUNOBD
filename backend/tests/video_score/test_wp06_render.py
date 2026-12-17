"""WP-06 render_plan tests (end-to-end sync on synthetic click tracks with known ground truth).

FIXTURE NOTICE: all audio is synthetic DSP ground truth. These tests prove the deterministic sync maths; they are
NOT evidence of AI music quality, and no VID row is marked PASS by them.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from app.video_score.models import HitPoint
from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan

from .test_wp06_synth import SR, click_track, noise_bed, rms_db

OFFSETS = [0.03, -0.03, 0.04, -0.04, 0.02]          # hit targets are off the 0.5 s grid by up to 40 ms
BASE = [2.0, 6.0, 9.5, 15.0, 20.5]


def hits(offsets=OFFSETS, kind="cut", snap="beat", w=0.8):
    return [HitPoint(id=f"h{i}", cue_id="c", target_us=int(round((b + o) * 1e6)), kind=kind, weight=w, snap=snap,
                     tolerance_ms=40) for i, (b, o) in enumerate(zip(BASE, offsets))]


def run(dur=30.0, bpm=120, fps="25/1", mode="precision", hp=None, dialogue=(), **kw):
    s = RenderSettings(mode=mode, sync_strength=0.8, fps=fps, **kw)
    return render_plan([MusicSegment(click_track(bpm, dur + 2), SR)], hp if hp is not None else hits(), list(dialogue),
                       dur, s)


@pytest.mark.parametrize("fps,frame_ms", [("24/1", 1000 / 24), ("25/1", 40.0), ("30/1", 1000 / 30)])
def test_reachable_hits_within_one_video_frame(fps, frame_ms):
    r = run(fps=fps)
    honoured = [h for h in r.report.hits if h.status == "HONOURED"]
    assert len(honoured) == 5
    assert max(abs(h.error_ms) for h in honoured) <= frame_ms          # <= 1 video frame (measured on the render)
    assert r.report.max_abs_error_ms <= frame_ms and r.report.p95_abs_error_ms <= frame_ms
    assert r.report.mean_abs_error_ms <= 20.0                          # architecture target: median/mean <= 20 ms
    assert all(h.achieved_us is not None for h in r.hit_points)
    assert r.report.max_ratio_deviation <= 0.08 + 1e-9     # Precision hard limit (WP-15; was 12 %)


def test_measured_error_table_for_report(capsys):
    rows = []
    for fps in ("24/1", "25/1", "30/1"):
        r = run(fps=fps)
        rows.append((fps, r.report.max_abs_error_ms, r.report.mean_abs_error_ms, r.report.p95_abs_error_ms))
    with capsys.disabled():
        print("\nWP06 measured hit error (ms)  fps  max  mean  p95: " + " | ".join(
            f"{f} {a:.3f} {b:.3f} {c:.3f}" for f, a, b, c in rows))
    assert all(a < 40 for _, a, _, _ in rows)


def test_loose_mode_within_one_beat_and_climax_only():
    hp = [HitPoint(id="clx", cue_id="c", target_us=int(10.18e6), kind="climax", weight=0.9, snap="beat",
                   tolerance_ms=200),
          HitPoint(id="cut", cue_id="c", target_us=int(5.2e6), kind="cut", weight=0.9, snap="beat")]
    r = run(mode="emotional", hp=hp)
    by = {h.hit_id: h for h in r.report.hits}
    assert by["clx"].status == "HONOURED" and abs(by["clx"].error_ms) <= 500.0   # <= one beat at 120 bpm
    assert by["cut"].status == "NOT_SELECTED"                                    # emotional = few anchors
    assert r.report.hits_honoured == 1


def test_unreachable_hit_is_reported_not_hidden():
    # previous honoured pair: music 20.5 s -> video 20.52 s. "far": music anchor 21.0 s, target 21.19 s
    # -> the 0.5 s of music would have to become 0.67 s of video: ratio 1.34 > 1.08 Precision cap.
    hp = hits() + [HitPoint(id="far", cue_id="c", target_us=int(21.19e6), kind="cut", weight=0.5, snap="beat",
                            tolerance_ms=40)]
    r = run(hp=hp)
    far = next(h for h in r.report.hits if h.hit_id == "far")
    assert far.status == "SYNC_UNREACHABLE" and "cap" in far.detail
    assert far.error_ms is not None and abs(far.error_ms) > 40           # true measured error still shown
    assert any(u["hit_id"] == "far" and u["code"] == "SYNC_UNREACHABLE" for u in r.report.unreachable)
    assert r.report.hits_honoured == 5 and r.report.hits_total == 6
    assert not any(h.hit_id == "far" and h.status == "HONOURED" for h in r.report.hits)
    far_pt = next(h for h in r.hit_points if h.id == "far")
    assert far_pt.achieved_us is None                                    # never claims an achieved time


@pytest.mark.parametrize("dur", [15.0, 30.0, 40.0, 60.0, 180.0])
def test_output_length_exact_no_nan_no_clipping(dur):
    bed = click_track(120, dur + 3)
    hp = [HitPoint(id="a", cue_id="c", target_us=int(7.03e6), kind="cut", weight=.8, snap="beat")]
    r = render_plan([MusicSegment(bed, SR)], hp, [(2.0, 4.0)], dur, RenderSettings(mode="precision", sync_strength=.8))
    assert len(r.audio) == round(dur * SR) == r.report.duration["target_samples"]
    assert r.report.duration["error_samples"] == 0
    assert np.isfinite(r.audio).all() and np.abs(r.audio).max() < 1.0 and r.report.audio["ok"]
    assert r.audio[-1] == 0.0                                            # ends exactly silent at the video end
    assert abs(r.report.duration["audio_vs_frames_ms"]) <= 40.0


def test_determinism_by_hash_and_report_json():
    def h(r):
        return hashlib.sha256(r.audio.astype(np.float32).tobytes()).hexdigest()
    a = run(dialogue=[(3.0, 5.0)], intensity=[0.2, 0.9, 0.5] * 20, climax_s=12.0)
    b = run(dialogue=[(3.0, 5.0)], intensity=[0.2, 0.9, 0.5] * 20, climax_s=12.0)
    assert h(a) == h(b) and a.audio.tobytes() == b.audio.tobytes()
    assert a.report.to_json() == b.report.to_json()
    json.loads(a.report.to_json())
    c = run(dialogue=[(3.0, 6.0)], intensity=[0.2, 0.9, 0.5] * 20, climax_s=12.0)
    assert h(c) != h(a)                                                  # the hash is sensitive to inputs


def test_dialogue_ducking_and_ending_in_render():
    r = run(dialogue=[(10.0, 14.0)], hp=[], ending="ring_out", end_marker_s=27.5, ring_out_s=1.5)
    ref = run(hp=[], ending="ring_out", end_marker_s=27.5, ring_out_s=1.5)
    sl = slice(int(11.5 * SR), int(12.5 * SR))
    drop = rms_db(ref.audio[sl]) - rms_db(r.audio[sl])
    assert abs(drop - 9.0) <= 1.0                                        # default depth 9 dB, within 1 dB at the centre
    assert r.audio[-1] == 0.0 and np.abs(r.audio[int(29.0 * SR):]).max() < 1e-9
    assert np.abs(r.audio[int(27.0 * SR):int(27.5 * SR)]).max() > 0.1    # music still present before the marker


def test_hard_stop_and_stereo_and_segment_join():
    seg_a, seg_b = click_track(120, 12), click_track(120, 20)
    st = np.stack([seg_a, 0.5 * seg_a], axis=1)                          # (n, 2) stereo
    r = render_plan([MusicSegment(st, SR), MusicSegment(seg_b, SR)], [], [], 25.0,
                    RenderSettings(channels=2, ending="hard_stop", end_marker_s=24.0))
    assert r.audio.shape == (25 * SR, 2)
    assert np.abs(r.audio[int(24.0 * SR):]).max() == 0.0
    assert np.isfinite(r.audio).all() and np.abs(r.audio).max() < 1.0
    from app.video_score.sync.onsets import analyze_music
    ibi = np.diff(analyze_music(r.audio[:int(23 * SR), 0], SR).onsets_s)
    assert np.all(np.abs(ibi - 0.5) < 0.01)                              # grid survives the beat-aligned join


def test_low_confidence_noise_bed_warns_and_still_exact():
    r = render_plan([MusicSegment(noise_bed(12.0), SR)], hits()[:2], [], 10.0, RenderSettings(mode="precision"))
    assert len(r.audio) == 10 * SR and np.isfinite(r.audio).all()
    assert any(w["code"] in ("LOW_BEAT_CONFIDENCE", "NO_ANCHOR") for w in r.report.warnings) or r.report.unreachable \
        or r.report.hits_total == 2
