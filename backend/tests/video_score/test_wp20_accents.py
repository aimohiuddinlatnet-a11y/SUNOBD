"""WP-20 separate accent / percussion layer (arrange/accents.py).

FIXTURE NOTICE: all signals are deterministic synthetic fixtures (synthetic accents, a sustained sine bed and synthetic
percussion stems). They prove placement timing, gain/density/limiter maths, determinism and labels only. They are not
evidence of musical suitability; accents that are not distracting need human listening. No AI audio is used here.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.video_score.arrange.accents import (PROVENANCE_AI_SLICED, PROVENANCE_SYNTH, SYNTH_KINDS, AccentForbidden,
                                             DensityLimits, Placement, place_accents, slice_ai_stem, synth_accent)
from app.video_score.sync.events import detect_events

SR = 48000
FPS_CASES = (24, 25, 30)
ONSET_TOL_SAMPLES = 0.001 * SR         # 1 ms
DUR_S = 8.0


def _bed(amp: float = 0.1, dur_s: float = DUR_S, sr: int = SR) -> np.ndarray:
    """Sustained sine chord, no onsets (the music buffer that accents are placed onto)."""
    t = np.arange(int(dur_s * sr)) / sr
    return amp * (np.sin(2 * np.pi * 220 * t) + 0.7 * np.sin(2 * np.pi * 330 * t) + 0.5 * np.sin(2 * np.pi * 440 * t)) / 2.2


def _frame_targets(fps: int, frames=(1.3, 3.1, 5.7)) -> list[int]:
    return [int(round(f * fps)) * SR // fps for f in frames]


# ------------------------------------------------------------------------------------------- synthesis

@pytest.mark.parametrize("kind", SYNTH_KINDS)
def test_synth_provenance_peak_and_bandlimit(kind):
    a = synth_accent(kind, SR, seed=3)
    assert a.provenance == PROVENANCE_SYNTH == "synthetic accent"
    assert "AI" not in a.provenance
    assert abs(float(np.max(np.abs(a.audio))) - 1.0) < 1e-12          # normalised before the placement gain
    assert a.audio.dtype == np.float64 and np.all(np.isfinite(a.audio))
    assert 0 <= a.onset_index < a.audio.size
    if kind == "riser":
        assert a.onset_index == int(round(1.0 * SR))                  # pre-roll precedes the terminal hit
    else:
        assert a.onset_index == 0


def test_synth_parameters_change_the_sound():
    base = synth_accent("impact", SR, seed=1, pitch_hz=110.0, brightness=0.5)
    low = synth_accent("impact", SR, seed=1, pitch_hz=55.0, brightness=0.5)
    dull = synth_accent("impact", SR, seed=1, pitch_hz=110.0, brightness=0.0)
    assert base.sha256 != low.sha256 and base.sha256 != dull.sha256
    short = synth_accent("impact", SR, seed=1, decay_s=0.2)
    assert short.audio.size < base.audio.size


def test_synth_rejects_unknown_kind_and_bad_seed():
    with pytest.raises(ValueError):
        synth_accent("sample_library_hit", SR)
    with pytest.raises(ValueError):
        synth_accent("impact", SR, seed=-1)


# ------------------------------------------------------------------------------------------- placement

@pytest.mark.parametrize("fps", FPS_CASES)
@pytest.mark.parametrize("kind", SYNTH_KINDS)
def test_exact_placement_within_1ms(kind, fps):
    music = _bed()
    targets = _frame_targets(fps)
    res = place_accents(music, SR, [Placement(t, kind) for t in targets], mode="precision")
    assert not res.rejected, res.rejected
    assert len(res.records) == len(targets)
    for r in res.records:
        assert r.measured_onset_sample is not None, f"{kind} at {fps} fps: no measurable onset"
        assert abs(r.error_samples) <= ONSET_TOL_SAMPLES, (
            f"{kind} at {fps} fps: target {r.target_sample} measured {r.measured_onset_sample} "
            f"error {r.error_samples} samples")
        assert r.start_sample == r.target_sample - r.pre_roll_samples - r.detector_bias_samples
        assert r.onset_nominal_sample == r.target_sample
        assert abs(r.detector_bias_samples) <= 0.005 * SR      # calibration stays within 5 ms (sanity bound)


def test_placement_gain_is_relative_to_local_music_rms():
    quiet = _bed(amp=0.02)
    loud = _bed(amp=0.4)
    t = [int(3.0 * SR)]
    g_quiet = place_accents(quiet, SR, [Placement(t[0], "impact")], mode="precision").records[0].gain
    g_loud = place_accents(loud, SR, [Placement(t[0], "impact")], mode="precision").records[0].gain
    # gain follows the local music RMS: 20x louder music (0.02 -> 0.4) gives ~20x larger accent gain (peak cap inactive)
    ratio = g_loud / g_quiet
    assert 15.0 < ratio < 25.0, ratio


def test_gain_cap_over_music_rms_is_enforced():
    music = _bed(amp=0.1)
    res = place_accents(music, SR, [Placement(int(3 * SR), "cymbal", level_db=12.0)], mode="precision")
    r = res.records[0]
    w = int(0.2 * SR)
    t = r.target_sample
    music_rms = float(np.sqrt(np.mean(music[t:t + w] ** 2)))
    layer_rms = float(np.sqrt(np.mean(res.layer[t:t + w] ** 2)))
    assert layer_rms <= music_rms * 10 ** (3.0 / 20.0) * 1.001       # never more than +3 dB over music in 200 ms
    assert r.gain_db < 12.0                                          # the +12 dB request was capped


def test_absolute_peak_cap_enforced():
    res = place_accents(_bed(amp=0.9), SR, [Placement(int(3 * SR), "impact", level_db=6.0)], mode="precision")
    assert res.records[0].peak <= 0.6 + 1e-9


def test_no_clipping_with_dense_accents_on_hot_music():
    music = _bed(amp=0.97)                                           # hot bed, no headroom left
    placements = [Placement(int((1.0 + 0.6 * k) * SR), kind) for k, kind in
                  enumerate(["impact", "sub_boom", "tick", "cymbal", "impact", "sub_boom", "tick"] * 2)]
    res = place_accents(music, SR, placements, mode="precision", density=DensityLimits(
        min_spacing_s=0.5, max_per_10s=20, max_per_minute=60))
    assert res.clipped_samples == 0
    assert res.max_abs_mix <= res.ceiling + 1e-12
    assert float(np.max(np.abs(res.audio))) <= 0.98 + 1e-12


# ------------------------------------------------------------------------------------------- determinism

def test_same_seed_is_byte_identical():
    a1 = synth_accent("riser", SR, seed=7)
    a2 = synth_accent("riser", SR, seed=7)
    assert a1.sha256 == a2.sha256
    assert np.array_equal(a1.audio, a2.audio)
    assert synth_accent("cymbal", SR, seed=7).sha256 != synth_accent("cymbal", SR, seed=8).sha256


def test_placement_output_is_deterministic():
    music = _bed()
    pl = [Placement(int(2.0 * SR), "impact"), Placement(int(4.5 * SR), "tick")]
    r1 = place_accents(music, SR, pl, mode="precision", seed=11)
    r2 = place_accents(music, SR, pl, mode="precision", seed=11)
    assert np.array_equal(r1.audio, r2.audio)
    assert np.array_equal(r1.layer, r2.layer)
    assert [r.sha256 for r in r1.records] == [r.sha256 for r in r2.records]


# ------------------------------------------------------------------------------------------- mode gating

def test_emotional_mode_refuses_automatic_accents():
    with pytest.raises(AccentForbidden) as ei:
        place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="emotional")
    assert ei.value.code == "ACCENT_FORBIDDEN"


def test_emotional_forced_needs_reason_and_is_recorded():
    with pytest.raises(AccentForbidden):
        place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="emotional", forced=True)
    with pytest.raises(AccentForbidden):
        place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="emotional", forced=True,
                      forced_reason="   ")
    res = place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="emotional", forced=True,
                        forced_reason="user asked for a single climax hit")
    r = res.records[0]
    assert r.forced is True and r.forced_reason == "user asked for a single climax hit"


def test_scene_sync_is_a_user_toggle_default_off():
    with pytest.raises(AccentForbidden):
        place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="scene_sync")
    res = place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="scene_sync", user_enabled=True)
    assert len(res.records) == 1 and res.records[0].forced is False


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        place_accents(_bed(), SR, [Placement(int(2 * SR), "impact")], mode="cinematic")


# ------------------------------------------------------------------------------------------- density and bounds

def test_min_spacing_refuses_close_hits_with_alternatives():
    res = place_accents(_bed(), SR, [Placement(int(2.0 * SR), "impact"), Placement(int(2.2 * SR), "tick")],
                        mode="precision")
    assert len(res.records) == 1
    assert len(res.rejected) == 1
    rej = res.rejected[0]
    assert rej["reason"] == "DENSITY_CONFLICT" and rej["alternatives"]


def test_max_per_10s_cap():
    # spacing 0.6 s satisfies min spacing; 6 per 10 s allowed, the 7th inside the same 10 s is refused
    pl = [Placement(int((1.0 + 0.6 * k) * SR), "tick") for k in range(8)]
    res = place_accents(_bed(dur_s=12.0), SR, pl, mode="precision", density=DensityLimits(
        min_spacing_s=0.5, max_per_10s=6, max_per_minute=100))
    assert len(res.records) == 6
    assert sum(1 for r in res.rejected if r["reason"] == "DENSITY_CONFLICT") == 2


def test_max_per_minute_cap():
    pl = [Placement(int((0.5 + 1.0 * k) * SR), "tick") for k in range(5)]
    res = place_accents(_bed(dur_s=12.0), SR, pl, mode="precision", density=DensityLimits(
        min_spacing_s=0.5, max_per_10s=100, max_per_minute=3))
    assert len(res.records) == 3
    assert all(r["reason"] == "DENSITY_CONFLICT" for r in res.rejected)


def test_pre_roll_before_start_and_target_outside_are_refused():
    res = place_accents(_bed(), SR, [Placement(100, "riser"), Placement(int(DUR_S * SR) + 10, "impact")],
                        mode="precision")
    reasons = sorted(r["reason"] for r in res.rejected)
    assert reasons == ["PRE_ROLL_BEFORE_START", "TARGET_OUTSIDE_MUSIC"]
    assert res.records == []


def test_truncation_at_music_end_is_flagged():
    res = place_accents(_bed(), SR, [Placement(int(DUR_S * SR) - 5000, "sub_boom")], mode="precision")
    assert res.records[0].truncated_at_end is True
    # onset too close to the end: refused rather than placed as an empty slice
    res2 = place_accents(_bed(), SR, [Placement(int(DUR_S * SR) - 100, "sub_boom")], mode="precision")
    assert res2.records == [] and res2.rejected[0]["reason"] == "TARGET_OUTSIDE_MUSIC"


def test_ducking_is_optional_and_recorded():
    music = _bed(amp=0.3)
    pl = [Placement(int(3 * SR), "impact")]
    plain = place_accents(music, SR, pl, mode="precision")
    ducked = place_accents(music, SR, pl, mode="precision", duck=True, duck_depth_db=6.0)
    assert plain.records[0].duck_db == 0.0 and ducked.records[0].duck_db == 6.0
    # music bus = mix - layer. Compare RMS over a window (a single sample can sit on a zero crossing of the sine bed).
    a, b = int(3.02 * SR), int(3.08 * SR)
    music_plain = plain.audio[a:b] - plain.layer[a:b]
    music_ducked = ducked.audio[a:b] - ducked.layer[a:b]
    ratio = np.sqrt(np.mean(music_ducked ** 2)) / np.sqrt(np.mean(music_plain ** 2))
    assert 0.45 < ratio < 0.55                                       # 6 dB down (gain 0.5) under the accent


# ------------------------------------------------------------------------------------------- labels and layout

def test_records_and_layer_are_labelled_and_separate():
    music = _bed()
    res = place_accents(music, SR, [Placement(int(2 * SR), "impact"), Placement(int(4 * SR), "riser")],
                        mode="precision")
    assert {r.provenance for r in res.records} == {"synthetic accent"}
    assert all("AI generated" not in r.provenance for r in res.records)
    assert res.layer.shape == (music.size,)
    assert np.max(np.abs(res.layer)) > 0.0
    assert res.audio.shape == (music.size,)                          # mono in, mono out


def test_multichannel_input_keeps_channels():
    m = np.stack([_bed(), _bed(amp=0.05)])                            # (ch, n)
    res = place_accents(m, SR, [Placement(int(2 * SR), "impact")], mode="precision")
    assert res.audio.shape == m.shape


# ------------------------------------------------------------------------------------------- AI stem slicer

def _stem_with_hits(hit_times_s, pad_start_s=None):
    """Percussion-only FIXTURE stem: decaying impacts at known times; optional sustained pad with an abrupt start."""
    n = int(DUR_S * SR)
    y = np.zeros(n)
    for t in hit_times_s:
        h = synth_accent("impact", SR, seed=int(t * 1000), decay_s=0.35).audio
        i = int(round(t * SR))
        y[i:i + h.size] += 0.8 * h
    if pad_start_s is not None:
        i = int(round(pad_start_s * SR))
        tt = np.arange(n - i) / SR
        y[i:] += 0.3 * np.sin(2 * np.pi * 220 * tt)
    return y


def test_slicer_cuts_decaying_hits_at_their_onsets_and_rejects_sustained_pad():
    hits = [0.5, 1.6, 2.7, 3.8]
    stem = _stem_with_hits(hits, pad_start_s=5.0)
    slices, rep = slice_ai_stem(stem, SR, max_slices=12, post_ms=1500.0)
    assert len(slices) >= 3, rep
    assert all(s.provenance == PROVENANCE_AI_SLICED == "AI generated accent (sliced)" for s in slices)
    assert all(s.kind == "ai_sliced" for s in slices)
    for s in slices:
        src = s.meta["source_sample"]
        # raw sync.events onset of the stem (not calibrated here): within the detector's ~5 ms bias. The 1 ms claim is
        # made for the PLACED accent (test_sliced_one_shot_places_on_target_within_1ms).
        assert min(abs(src - int(round(h * SR))) for h in hits) <= 0.005 * SR, s.meta
        assert src < int(5.0 * SR) - 1, "sustained pad start must not be sliced"
        assert s.meta["decay_db"] >= 20.0
    ranks = [s.meta["rank"] for s in slices]
    assert ranks == list(range(1, len(slices) + 1))


def test_slicer_ranks_and_caps_and_silence_gives_nothing():
    stem = _stem_with_hits([0.5, 1.6, 2.7, 3.8])
    top2, rep2 = slice_ai_stem(stem, SR, max_slices=2)
    assert len(top2) <= 2
    none, rep0 = slice_ai_stem(np.zeros(int(DUR_S * SR)), SR)
    assert none == [] and rep0["detected"] == 0


def test_sliced_one_shot_places_on_target_within_1ms():
    stem = _stem_with_hits([0.5, 1.6, 2.7])
    slices, _ = slice_ai_stem(stem, SR, max_slices=3)
    assert slices
    music = _bed()
    pl = [Placement(int((2.0 + 0.8 * k) * SR), s) for k, s in enumerate(slices[:3])]
    res = place_accents(music, SR, pl, mode="precision", density=DensityLimits(min_spacing_s=0.5))
    assert not res.rejected, res.rejected
    for r in res.records:
        assert r.provenance == PROVENANCE_AI_SLICED
        assert r.measured_onset_sample is not None
        assert abs(r.error_samples) <= ONSET_TOL_SAMPLES
