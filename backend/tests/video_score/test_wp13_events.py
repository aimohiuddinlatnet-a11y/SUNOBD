"""WP-13 musical-event detector (sync/events.py).

FIXTURE NOTICE: everything except the REAL-AI-OUTPUT section uses deterministic synthetic signals with exact ground
truth (_wp13_fixtures.py). They prove the detector's maths and its sustained-note rejection only; they are not
evidence of AI music quality and mark no VID row PASS.

REAL-AI-OUTPUT section: qa/fixtures/vid/real_take_excerpt (bit-exact excerpt of a real ACE-Step take). There is NO
human annotation, so those tests assert only properties that do not need one (no window-edge results, events are real
detector events, low occupancy of random positions = the B020 regression), never accuracy.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.video_score.sync.events import (EventAnalysis, MusicalEvent, detect_events, match_events,
                                         nearest_event)

from . import _wp13_fixtures as FX

ROOT = Path(__file__).resolve().parents[4]
REAL = ROOT / "qa" / "fixtures" / "vid" / "real_take_excerpt" / \
    "REAL-AI-OUTPUT_acestep-v15-turbo_cue001_10.0-17.0s.wav"
TOL = 20.0


@functools.lru_cache(maxsize=None)
def _run(name: str, sr: int):
    f = getattr(FX, name)(sr)
    return f, detect_events(f.y, f.sr)


def _times(r: EventAnalysis):
    return [e.time_s for e in r.events]


# ----------------------------------------------------------------------------- false-positive probes (truth = none)

def test_silence_gives_nothing():
    for fn in (FX.silence, FX.silence_dither):
        f = fn()
        r = detect_events(f.y, f.sr)
        assert r.events == [] and "silent" in r.notes


@pytest.mark.parametrize("sr", [48000, 44100, 24000])
@pytest.mark.parametrize("name", ["sustained_strings", "strings_tremolo", "swell", "crossfade", "stationary_noise"])
def test_sustained_and_stationary_material_yields_no_event(name, sr):
    """Slow attacks, vibrato, tremolo, swells, a 300 ms crossfade and stationary noise: an arbitrary point in sustained
    music is never an onset. Zero events at ANY confidence, not just above a threshold."""
    f, r = _run(name, sr)
    assert f.truth_s == []
    assert r.events == [], [e.to_dict() for e in r.events]


def test_sustained_rejection_is_explicit_not_silent():
    """The rejections are counted per reason (diagnosable), e.g. the tremolo / crossfade candidates are rejected as
    'slow_attack_still_rising', not simply never looked at."""
    _, r = _run("crossfade", 48000)
    _, r2 = _run("strings_tremolo", 48000)
    assert r.rejected.get("slow_attack_still_rising", 0) >= 1
    assert r2.rejected.get("slow_attack_still_rising", 0) >= 1


def test_slow_attack_from_silence_is_not_an_onset_but_a_fast_one_is():
    sr = 48000
    t = np.arange(int(3 * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * 330 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
    for attack_s, expect in ((0.4, 0), (0.15, 0), (0.002, 1)):
        env = np.clip((t - 1.0) / attack_s, 0, 1)
        r = detect_events(tone * env, sr)
        assert len(r.events) == expect, (attack_s, [e.to_dict() for e in r.events])
        if expect:
            assert abs(r.events[0].time_s - 1.0) <= 0.003


# ----------------------------------------------------------------------------- ground-truth accuracy

@pytest.mark.parametrize("sr", [48000, 44100])
@pytest.mark.parametrize("name", ["piano", "percussion", "sparse", "loudness_variation", "percussion_in_noise"])
def test_ground_truth_fixtures(name, sr):
    f, r = _run(name, sr)
    m = match_events(_times(r), f.truth_s, TOL)
    assert m["f1"] >= 0.95, m
    assert m["precision"] >= 0.97, m
    assert m["abs_err_p95_ms"] <= 5.0 and m["abs_err_max_ms"] <= 10.0, m


@pytest.mark.parametrize("sr", [48000, 44100])
def test_dense_orchestration_measured_limit(sr):
    """Dense orchestration (~10 overlapping notes/s at -14..0 dB over a pad): measured recall 0.60-0.67, precision
    0.98-1.00. Quiet notes under louder ringing ones are missed; what IS reported is precise. Floors here are the
    measured values minus a small margin (regression guard, not a quality claim)."""
    f, r = _run("dense_orchestration", sr)
    m = match_events(_times(r), f.truth_s, TOL)
    assert m["precision"] >= 0.95, m
    assert m["recall"] >= 0.55, m
    assert m["abs_err_p95_ms"] <= 6.0, m


@pytest.mark.parametrize("sr", [48000, 24000])
@pytest.mark.parametrize("on_s", [0.7311, 1.5, 2.25003])
def test_time_is_sample_accurate_and_us_consistent(sr, on_s):
    """A decaying burst at an exact sample over a sustained, beating bed: |error| <= 3 ms; time_us == sample/sr."""
    t = np.arange(int(3.2 * sr)) / sr
    rng = np.random.default_rng(3)
    y = 0.15 * np.sin(2 * np.pi * 110 * t) + 0.08 * np.sin(2 * np.pi * 221 * t) + 0.01 * rng.standard_normal(len(t))
    i = int(round(on_s * sr))
    n = int(0.3 * sr)
    tt = np.arange(n) / sr
    y[i:i + n] += 0.6 * np.sin(2 * np.pi * 900 * tt) * np.exp(-tt * 12)
    r = detect_events(y, sr)
    assert len(r.events) == 1
    e = r.events[0]
    assert abs(e.sample - i) <= 0.003 * sr
    assert e.time_us == int(round(e.sample / sr * 1e6))
    assert 0.0 <= e.confidence <= 1.0 and e.strength_db >= 6.0 and e.bands


def test_level_step_is_an_energy_step():
    sr = 48000
    t = np.arange(int(4 * sr)) / sr
    y = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)) * np.where(t < 2.0, 0.1, 1.0)
    r = detect_events(y, sr)
    assert len(r.events) == 1
    assert r.events[0].acoustic_kind == "energy_step" and abs(r.events[0].time_s - 2.0) <= 0.005


def test_minimum_separation():
    sr = 48000
    y = np.zeros(int(2 * sr))

    def burst(at, f0):
        n = int(0.2 * sr)
        tt = np.arange(n) / sr
        i = int(at * sr)
        y[i:i + n] += 0.5 * np.sin(2 * np.pi * f0 * tt) * np.exp(-tt * 30)
    burst(0.5, 700); burst(0.53, 1300)                 # 30 ms apart -> one event
    burst(1.2, 700); burst(1.28, 1300)                 # 80 ms apart -> two events
    ts = _times(detect_events(y, sr))
    assert sum(0.45 < x < 0.6 for x in ts) == 1
    assert sum(1.15 < x < 1.35 for x in ts) == 2


def test_file_start_cut_into_sustained_audio_is_not_an_onset():
    """An excerpt that begins mid-note starts at full level at sample 0: that is a cut, not an attack."""
    sr = 48000
    t = np.arange(int(3 * sr)) / sr
    y = 0.3 * np.sin(2 * np.pi * 196 * t + 0.4) + 0.1 * np.sin(2 * np.pi * 392 * t + 1.0)
    assert detect_events(y, sr).events == []


def test_stereo_layouts_and_determinism():
    f = FX.piano(48000)
    mono = detect_events(f.y, f.sr).to_dict()
    st = np.stack([f.y, f.y])
    assert detect_events(st, f.sr).to_dict() == mono               # (ch, n)
    assert detect_events(st.T, f.sr).to_dict() == mono             # (n, ch)
    assert detect_events(f.y, f.sr).to_dict() == mono              # bit-stable


# ----------------------------------------------------------------------------- beats / downbeats

def test_beats_and_downbeats_on_percussion():
    f, r = _run("percussion", 48000)
    assert abs(r.bpm - 120.0) <= 2.4 and r.beat_confidence >= 0.5
    assert r.downbeats_estimated is True
    bar = 2.0
    ph = np.mod(r.downbeats_s - 0.5 + 0.25, bar) - 0.25            # accented kick on beat 1 at 0.5 + n * 2 s
    assert np.mean(np.abs(ph) <= 0.05) >= 0.8
    labelled = [e for e in r.events if e.kind in ("beat", "downbeat")]
    assert labelled and all(e.acoustic_kind in ("transient", "percussive", "energy_step") for e in labelled)
    for e in labelled:                                              # a beat label is only ever put on a real event
        assert np.min(np.abs(np.asarray(f.truth_s) - e.time_s)) <= 0.02


def test_beats_are_not_events_on_sustained_music():
    _, r = _run("sustained_strings", 48000)
    assert r.events == [] and len(r.beats_s) == 0


# ----------------------------------------------------------------------------- nearest_event

def _ev(t, c=0.9, kind="transient"):
    s = int(round(t * 48000))
    return MusicalEvent(s, int(round(s / 48000 * 1e6)), 12.0, c, kind, kind, ("mid",), 5.0)


def test_nearest_event_semantics():
    evs = [_ev(1.0), _ev(1.09, 0.3), _ev(2.0, 0.8, "downbeat")]
    assert nearest_event(evs, 1.05, 100) is evs[0]                 # 0.3-confidence one is skipped
    assert nearest_event(evs, 1.05, 100, min_confidence=0.2) is evs[1]
    assert nearest_event(evs, 1.5, 100) is None                    # nothing in window -> None, never 1.4 / 1.6
    assert nearest_event(evs, 1.92, 80).time_s == 2.0              # exactly on the window edge counts
    assert nearest_event(evs, 1.9199, 80) is None
    assert nearest_event(evs, 2.0, 50, kinds=("downbeat",)) is evs[2]
    assert nearest_event(evs, 1.0, 50, kinds=("downbeat",)) is None
    assert nearest_event([], 1.0, 1000) is None


def test_nearest_event_on_sustained_music_is_always_none():
    _, r = _run("sustained_strings", 48000)
    for t in np.linspace(0.5, 9.5, 40):
        assert nearest_event(r, float(t), 200.0, min_confidence=0.0) is None


# ----------------------------------------------------------------------------- REAL-AI-OUTPUT (unannotated)

@pytest.fixture(scope="module")
def real():
    if not REAL.exists():
        pytest.fail(f"REAL-AI-OUTPUT fixture missing: {REAL}")
    y, sr = sf.read(str(REAL), dtype="float64", always_2d=True)
    return y.mean(axis=1), sr, detect_events(y, sr)


def test_real_take_no_window_edges_and_low_occupancy(real):
    """B020 regression on REAL AI audio (no annotation, no accuracy claim): random targets in sustained material get
    None, never a clamped time; whatever is returned is an actual detected event inside the window."""
    mono, sr, r = real
    rng = np.random.default_rng(20)
    targets = rng.uniform(0.3, 6.7, 200)
    found = 0
    for t in targets:
        e = nearest_event(r, float(t), 120.0)
        if e is None:
            continue
        found += 1
        assert e in r.events and abs(e.time_s - t) <= 0.120 + 1e-9
    assert found / len(targets) <= 0.25                        # legacy B020 detector: 97-100 %


def test_real_take_agrees_with_the_one_clear_legacy_transient(real):
    """The 13 dB transient that the legacy split-window detector puts at 5.0526 s is found within 10 ms; the 3.2-4.8 s
    pad region (no transient by either detector) yields nothing. Agreement only - not ground truth."""
    _, _, r = real
    ts = np.asarray(_times(r))
    assert np.min(np.abs(ts - 5.0526)) <= 0.010
    assert not np.any((ts > 3.2) & (ts < 4.8))
