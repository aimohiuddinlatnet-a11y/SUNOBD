"""WP-18 bar / phrase splice editing (app/video_score/arrange/edit.py). CPU only.

Two kinds of audio are used:
- FIXTURE: synthetic click / pad / chord loops generated below with a KNOWN grid (120 bpm, 48 kHz, beat = 24000
  samples, first downbeat at sample 24000). They prove positions, lengths, mapping and that each continuity check
  fires on the defect it is meant to catch. They say nothing about real music.
- REAL-AI-OUTPUT: the 7 s ACE-Step excerpt in qa/fixtures/vid/real_take_excerpt and (read only, skipped when absent)
  real takes under qa/evidence/5090/audio. Only MEASURED properties are asserted (typed refusals, grid confidence
  reported, exact lengths, determinism, seam metrics vs the stated thresholds). No musical-quality claim.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.video_score.arrange import edit as E
from app.video_score.sync.events import detect_events

SR = 48000
BEAT = 24000                     # 120 bpm
BAR = 4 * BEAT
LEAD = 24000                     # first downbeat (FIXTURE truth)
MS = SR // 1000
CHORDS = {"C": (261.5, 329.5, 392.0), "Am": (220.0, 261.5, 329.5), "F": (174.5, 220.0, 261.5),
          "G": (196.0, 247.0, 293.5)}  # multiples of 0.5 Hz -> every 2 s bar holds an integer number of cycles
PROG = ("C", "Am", "F", "G")

ROOT = Path(__file__).resolve().parents[4]
EXCERPT = ROOT / "qa/fixtures/vid/real_take_excerpt/REAL-AI-OUTPUT_acestep-v15-turbo_cue001_10.0-17.0s.wav"
EXCERPT_PROV = ROOT / "qa/fixtures/vid/real_take_excerpt/provenance.json"
REAL_AUDIO = ROOT / "qa/evidence/5090/audio"


# --------------------------------------------------------------------------------------------- FIXTURE generators
def _burst(f, amp, dur_ms=30, tau_ms=5):
    n = int(dur_ms * SR / 1000)
    t = np.arange(n) / SR
    taper = np.ones(n)
    k = n // 4
    taper[-k:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k))      # no truncation step at the burst end
    return amp * np.sin(2 * np.pi * f * t) * np.exp(-t / (tau_ms / 1000)) * taper


def _clicks(y, start, beat, n_beats):
    for b in range(n_beats):
        p = start + b * beat
        c = _burst(1500, 0.5) if b % 4 == 0 else _burst(1000, 0.3)
        if b % 4 == 0:
            k = _burst(80, 0.4, dur_ms=80, tau_ms=25)
            c = np.pad(c, (0, len(k) - len(c))) + k
        e = min(len(y), p + len(c))
        y[p:e] += c[:e - p]


def fixture_loop(n_bars=16, clicks=True, pad=True, transpose_from=None, semis=6, tail_s=1.0):
    """FIXTURE: 4/4 click track (accented downbeat + kick) over a C-Am-F-G pad, one chord per bar (10 ms chord
    crossfades at the downbeats). transpose_from=k: bars >= k transposed by `semis` (harmony-break fixture)."""
    n = LEAD + n_bars * BAR + int(tail_s * SR)
    y = np.zeros(n)
    t = np.arange(n) / SR
    if pad:
        r = int(0.01 * SR)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
        for b in range(-1, n_bars + 1):
            k = 2.0 ** (semis / 12) if (transpose_from is not None and b >= transpose_from) else 1.0
            a0, a1 = LEAD + b * BAR, LEAD + (b + 1) * BAR
            env = np.zeros(n)
            env[max(a0 - r // 2, 0):min(a1 + r // 2, n)] = 1.0
            if a0 - r // 2 >= 0:
                env[a0 - r // 2:a0 - r // 2 + r] = ramp
            if a1 - r // 2 + r <= n:
                env[a1 - r // 2:a1 - r // 2 + r] = ramp[::-1]
            sig = np.zeros(n)
            for f in CHORDS[PROG[b % 4]]:
                for h, g in ((1, 1.0), (2, 0.35), (3, 0.15)):
                    sig += g * np.sin(2 * np.pi * f * k * h * t)
            y += 0.05 * env * sig
    if clicks:
        _clicks(y, LEAD, BEAT, n_bars * 4 + 2)
    return np.stack([y, 0.9 * y]).astype(np.float32)


def fixture_tempo_change():
    """FIXTURE: 8 bars at 120 bpm, then 8 bars at 126 bpm (+5 %) over a held C chord."""
    a = fixture_loop(n_bars=8, tail_s=0.5)[:, :LEAD + 8 * BAR]
    beat2 = int(round(60 / 126 * SR))
    n2 = 32 * beat2 + SR
    y2 = np.zeros(n2)
    _clicks(y2, 0, beat2, 33)
    t = np.arange(n2) / SR
    for f in CHORDS["C"]:
        y2 += 0.05 * np.sin(2 * np.pi * f * t)
    return np.concatenate([a, np.stack([y2, 0.9 * y2]).astype(np.float32)], axis=1)


def fixture_antiphase():
    """FIXTURE: click track + 30 Hz sine whose polarity is inverted in bar 4 only. Removing bar 4 joins the tails of
    bars 3 and 4: correlation -1 across the fade (a 16.7 ms half period is outside the +/-5 ms phase search)."""
    y = fixture_loop(pad=False).astype(np.float64)
    t = np.arange(y.shape[1]) / SR
    s = 0.15 * np.sin(2 * np.pi * 30.0 * t)
    sign = np.ones_like(t)
    a0, r = LEAD + 4 * BAR, int(0.01 * SR)
    sign[a0:a0 + BAR] = -1
    sign[a0 - r // 2:a0 + r // 2] = np.linspace(1, -1, r)
    sign[a0 + BAR - r // 2:a0 + BAR + r // 2] = np.linspace(-1, 1, r)
    return (y + np.stack([s * sign, 0.9 * s * sign])).astype(np.float32)


@pytest.fixture(scope="module")
def clickpad():
    x = fixture_loop()
    return x, E.measure_grid(x, SR)


@pytest.fixture(scope="module")
def clicks_only():
    x = fixture_loop(pad=False)
    return x, E.measure_grid(x, SR)


def _unity_exact(res: E.EditResult, x: np.ndarray):
    """Every 'unity' entry of the map is a bit-exact copy of the source."""
    y = res.audio
    for a, b, d, kind in res.mapping.entries:
        if kind == "unity":
            assert np.array_equal(y[:, d:d + (b - a)], x[:, a:b]), (a, b, d)


def _click_times(y):
    ea = detect_events(y, SR, track_beats=False)
    return np.asarray([e.sample for e in ea.events if e.confidence >= 0.5], dtype=np.int64)


def _events_preserved(res: E.EditResult, x: np.ndarray, tol: int = MS):
    """Measured events of the output == measured events of the source mapped through the edit (each within 1 ms):
    the seam neither creates an event (click) nor loses one outside the removed material."""
    src = _click_times(x)
    exp = []
    for v in sorted(v for t in src for v in res.mapping.map_sample(int(t), include_fades=True)):
        if not exp or v - exp[-1] > tol:                      # an event inside the fade maps from both sides
            exp.append(v)
    got = _click_times(res.audio)
    exp = [v for v in exp if 50 * MS <= v <= res.audio.shape[1] - 50 * MS]
    got = [v for v in got if 50 * MS <= v <= res.audio.shape[1] - 50 * MS]
    assert len(got) == len(exp), (len(got), len(exp))
    d = np.abs(np.asarray(got) - np.asarray(exp))
    assert np.all(d <= tol), d.max()


# --------------------------------------------------------------------------------------------- FIXTURE: grid
def test_fixture_grid_measured_with_known_truth(clickpad):
    x, g = clickpad
    assert g.editable and g.source == "measured"
    assert g.confidence >= E.GRID_MIN_CONFIDENCE
    assert abs(g.bpm - 120.0) / 120.0 < 0.01
    assert "downbeats_estimated" in g.flags and "meter_assumed_4_4" in g.flags
    truth = LEAD + np.arange(len(g.downbeat_samples)) * BAR
    err_ms = (g.downbeat_samples - truth) / MS
    assert np.all(np.abs(err_ms) <= 5.0), err_ms           # correct 4/4 phase, a few ms detector bias
    assert g.n_bars >= 15


# --------------------------------------------------------------------------------------------- FIXTURE: edits
@pytest.mark.parametrize("which", ["clicks_only", "clickpad"])
def test_fixture_remove_full_cycle_is_sample_exact(which, request):
    x, g = request.getfixturevalue(which)
    res = E.remove_bars(x, SR, g, 4, 4)                     # one whole C-Am-F-G cycle: identical material
    assert res.ok, res.log.get("failed_checks")
    sm = res.log["seams"][0]
    assert sm["phase_lag_samples"] == 0
    assert res.audio.shape[1] == x.shape[1] - (int(g.downbeat_samples[8]) - int(g.downbeat_samples[4]))
    _unity_exact(res, x)
    # every true click after the seam moved by exactly 4 bars; before it unchanged
    for k in range(4 * 4 + 1, 60):
        t = LEAD + k * BEAT
        if t >= g.downbeat_samples[8]:
            assert res.mapping.map_sample(t) == [t - 4 * BAR]
    for k in range(0, 15):
        t = LEAD + k * BEAT
        assert res.mapping.map_sample(t) == [t]
    # the material is periodic over 4 bars, so a seam-free edit must reproduce the unedited take sample for sample
    # (up to the file tail): proves no seam artefact at all, not just "under a threshold"
    m = res.audio.shape[1] - 2 * SR
    assert float(np.max(np.abs(res.audio[:, :m] - x[:, :m]))) < 1e-6
    _events_preserved(res, x)
    if which == "clickpad":
        assert sm["fade_law"] == "amplitude_complementary" and sm["fade_corr"] >= 0.99
        assert abs(sm["metrics"]["fade_level_db"]) < 0.01


def test_fixture_remove_one_bar_keeps_grid(clickpad):
    x, g = clickpad
    res = E.remove_bars(x, SR, g, 4, 1)
    assert res.ok, res.failed_checks
    sm = res.log["seams"][0]
    lag = sm["phase_lag_samples"]
    assert abs(lag) <= 5 * MS
    e, s = int(g.downbeat_samples[4]), int(g.downbeat_samples[5]) + lag
    assert sm["dst_sample"] == e and sm["src_in_sample"] == s
    assert res.audio.shape[1] == x.shape[1] - (s - e)
    assert all(v in ("pass", "not_measured") for v in sm["checks"].values())
    assert sm["checks"]["seam_click"] == "pass" and sm["checks"]["grid_ioi_change"] == "pass"
    assert sm["metrics"]["seam_step_ratio"] <= E.THRESHOLDS["seam_step_ratio_max"]
    assert sm["metrics"]["tempo_drift"] <= 0.005
    _unity_exact(res, x)
    _events_preserved(res, x)       # output events == source events mapped through the edit, each within 1 ms
    # mapped grid on the output has the seam as a downbeat
    assert e in set(res.grid.downbeat_samples.tolist())
    assert res.grid.source == "mapped"


@pytest.mark.parametrize("source,n", [("repeat_previous_phrase", 2), ("loop_bar", 2)])
def test_fixture_insert_bars(clickpad, source, n):
    x, g = clickpad
    res = E.insert_bars(x, SR, g, 6, n, source=source)
    assert res.ok, res.failed_checks
    D = g.downbeat_samples
    lags = [sm["phase_lag_samples"] for sm in res.log["seams"]]
    assert len(res.log["seams"]) == (1 if source == "repeat_previous_phrase" else n)
    inserted = sum(sg["src_end"] - sg["src_start"] for sg in res.log["segments"][1:-1])
    assert res.audio.shape[1] == x.shape[1] + inserted
    if source == "repeat_previous_phrase":                   # bars 4-5 again, incoming start moved by the lag
        assert inserted == int(D[6]) - int(D[4]) - lags[0]
    else:                                                    # bar 5 n more times
        assert inserted == n * (int(D[6]) - int(D[5])) - sum(lags)
    assert abs(inserted - n * BAR) <= n * (5 * MS + 5 * MS)
    _unity_exact(res, x)
    # a click inside the repeated material now sounds twice (or n+1 times for a loop)
    src_click = LEAD + 5 * BAR + 2 * BEAT                    # beat 3 of bar 5, inside both sources
    copies = res.mapping.map_sample(src_click)
    assert len(copies) == (2 if source == "repeat_previous_phrase" else n + 1)
    _events_preserved(res, x)


def test_fixture_hard_splice_click_is_rejected(clickpad):
    x, g = clickpad
    res = E.remove_bars(x, SR, g, 4, 1, fade_ms=0.0)          # hard cut through the pad
    assert not res.ok and res.audio is None
    assert res.reason == E.CONTINUITY_REJECTED and "seam_click" in res.failed_checks
    assert res.log["seams"][0]["metrics"]["seam_step_ratio"] > E.THRESHOLDS["seam_step_ratio_max"]
    assert res.log["status"] == "rejected" and res.log["candidate_sha256"]


def test_fixture_harmony_break_is_rejected():
    xb = fixture_loop(transpose_from=8)                        # C major progression, then F# major from bar 8
    gb = E.measure_grid(xb, SR)
    assert gb.editable
    res = E.remove_bars(xb, SR, gb, 4, 6)                    # joins C-major context to F#-major context
    assert not res.ok and res.reason == E.CONTINUITY_REJECTED
    assert "chroma_break" in res.failed_checks
    m = res.log["seams"][0]["metrics"]
    assert m["chroma_similarity"] < 0.4 and m["natural"]["chroma_similarity"] > 0.7
    # control: the same edit on the untransposed loop is accepted
    x = fixture_loop()
    ok = E.remove_bars(x, SR, E.measure_grid(x, SR), 4, 6)
    assert ok.ok, ok.failed_checks


def test_fixture_tempo_drift_is_rejected():
    xt = fixture_tempo_change()
    gt = E.measure_grid(xt, SR)
    assert gt.editable
    res = E.remove_bars(xt, SR, gt, 5, 5)                    # 120 bpm bar 4 joined to 126 bpm material
    assert not res.ok and "tempo_drift" in res.failed_checks
    assert 0.03 <= res.log["seams"][0]["metrics"]["tempo_drift"] <= 0.07     # true change 5 %


def test_fixture_fade_law_and_cancellation():
    xa = fixture_antiphase()
    ga = E.measure_grid(xa, SR)
    res = E.remove_bars(xa, SR, ga, 4, 1)
    sm = res.log["seams"][0]
    assert sm["fade_corr"] < -0.9 and sm["fade_law"] == "equal_power"
    assert not res.ok and "fade_level" in res.failed_checks and sm["metrics"]["fade_level_db"] < -3.0


def test_fixture_extend_and_shorten_phrase(clickpad):
    x, g = clickpad
    ext = E.extend_phrase(x, SR, g, 4, 4, 6)
    assert ext.ok and ext.log["chosen"] in {c["candidate"] for c in ext.log["candidates"]}
    assert len(ext.log["candidates"]) == 3
    grow = ext.audio.shape[1] - x.shape[1]
    assert abs(grow - 2 * BAR) <= 2 * 5 * MS + 2 * 5 * MS     # 2 bars (measured bar lengths) - phase lags
    sh = E.shorten_phrase(x, SR, g, 4, 4, 3)
    assert sh.ok
    assert abs((x.shape[1] - sh.audio.shape[1]) - BAR) <= 10 * MS
    chosen = sh.log["chosen"]
    assert chosen.startswith("remove_from_bar_")
    fb = int(chosen.rsplit("_", 1)[1])
    assert 5 <= fb <= 6                                       # keeps the phrase's first and final bar
    noop = E.extend_phrase(x, SR, g, 4, 4, 4)
    assert noop.ok and np.array_equal(noop.audio, x)


def test_fixture_align_downbeat_trim_pad_and_exact_length(clickpad):
    x, g = clickpad
    d2 = int(g.downbeat_samples[2])
    tr = E.align_downbeat(x, SR, g, 2, 30000, out_len=20 * SR)
    assert tr.ok and tr.audio.shape[1] == 20 * SR
    assert tr.mapping.map_sample(d2) == [30000]
    assert np.array_equal(tr.audio[:, 30000:30100], x[:, d2:d2 + 100])
    assert tr.log["start"]["policy"] == "trim_start_fade_in"
    assert tr.log["length"]["policy"] == "trim_fade_out"
    assert abs(tr.log["first_sample_abs"]) < 1e-3
    pd = E.align_downbeat(x, SR, g, 0, int(g.downbeat_samples[0]) + 1000, out_len=x.shape[1] + 5000)
    assert pd.ok and pd.audio.shape[1] == x.shape[1] + 5000
    assert np.all(pd.audio[:, :1000] == 0.0)
    assert pd.log["start"] == {"policy": "pad_start_silence", "samples": 1000}
    assert pd.log["length"]["policy"] == "pad_silence"
    bad = E.align_downbeat(x, SR, g, 2, 10)
    assert not bad.ok and bad.reason == E.TARGET_UNREACHABLE and bad.audio is None


@pytest.mark.parametrize("n_out", [LEAD + 10 * BAR, LEAD + 20 * BAR])
def test_fixture_out_len_exact(clickpad, n_out):
    x, g = clickpad
    res = E.remove_bars(x, SR, g, 4, 1, out_len=n_out)
    assert res.ok and res.audio.shape[1] == n_out
    pol = res.log["length"]["policy"]
    assert pol == ("trim_fade_out" if n_out < res.log["length"]["n_edit"] else "pad_silence")
    late = LEAD + 15 * BAR
    if n_out < res.log["length"]["n_edit"]:
        assert res.mapping.map_sample(late) == []            # cut by the trim: reported as removed, never clamped


def test_fixture_determinism(clickpad):
    x, _ = clickpad
    g1, g2 = E.measure_grid(x, SR), E.measure_grid(x, SR)
    assert np.array_equal(g1.beat_samples, g2.beat_samples) and g1.to_dict() == g2.to_dict()
    r1 = E.insert_bars(x, SR, g1, 6, 2, source="loop_bar")
    r2 = E.insert_bars(x, SR, g2, 6, 2, source="loop_bar")
    assert r1.log["out_sha256"] == r2.log["out_sha256"]
    assert json.dumps(r1.to_dict(), sort_keys=True, default=str) == json.dumps(r2.to_dict(), sort_keys=True,
                                                                               default=str)


def test_fixture_refusals_are_typed(clickpad):
    x, g = clickpad
    pad = fixture_loop(clicks=False)                          # sustained chords only: no beat evidence
    gp = E.measure_grid(pad, SR)
    assert gp.refusal == E.GRID_CONFIDENCE_TOO_LOW and gp.confidence < E.GRID_MIN_CONFIDENCE
    r = E.remove_bars(pad, SR, gp, 2, 1)
    assert not r.ok and r.reason == E.GRID_CONFIDENCE_TOO_LOW and r.audio is None
    gs = E.measure_grid(np.zeros((2, 10 * SR), dtype=np.float32), SR)
    assert gs.refusal == E.SILENT_TAKE
    assert E.remove_bars(x, SR, g, g.n_bars, 1).reason == E.BAR_OUT_OF_RANGE
    assert E.insert_bars(x, SR, g, 1, 2).reason == E.BAR_OUT_OF_RANGE
    assert E.insert_bars(x, SR, g, 3, 1, source="nope").reason == E.INVALID_ARGUMENT
    assert E.remove_bars(x, SR, g, 4, 1, fade_ms=200).reason == E.INVALID_ARGUMENT
    assert E.measure_grid(x, SR, expected_bpm=60).refusal == E.TEMPO_AMBIGUOUS
    assert E.measure_grid(x, SR, expected_bpm=120).refusal is None
    assert E.measure_grid(x, SR, expected_beats_per_bar=3).refusal == E.METER_UNSUPPORTED
    dg = E.declared_grid(x, SR, 120.0, int(g.downbeat_samples[0]))
    assert E.remove_bars(x, SR, dg, 4, 1).reason == E.DECLARED_GRID_NOT_ALLOWED
    for res in (r,):
        assert res.reason in E.REASONS and res.log["status"] == "refused"


def test_fixture_chained_edit_maps_hits(clickpad):
    x, g = clickpad
    r1 = E.remove_bars(x, SR, g, 4, 1)
    assert r1.ok
    hit = LEAD + 9 * BAR                                      # a hit planned on the source timeline
    t1 = r1.mapping.map_sample(hit)
    assert len(t1) == 1
    r2 = E.align_downbeat(r1.audio, SR, r1.grid, 3, int(r1.grid.downbeat_samples[3]) + 480)
    assert r2.ok
    both = r1.mapping.compose(r2.mapping)
    assert both.map_sample(hit) == [t1[0] + 480]
    assert r1.mapping.map_sample(LEAD + 4 * BAR + BAR // 2) == []      # inside the removed bar


# --------------------------------------------------------------------------------------------- REAL-AI-OUTPUT
def _load(p):
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return y.T.copy(), sr


@pytest.fixture(scope="module")
def excerpt():
    if not EXCERPT.exists():
        pytest.skip("REAL-AI-OUTPUT excerpt not present")
    x, sr = _load(EXCERPT)
    prov = json.loads(EXCERPT_PROV.read_text(encoding="utf-8"))
    ea = detect_events(x, sr)
    return x, sr, prov, ea


def test_real_excerpt_measured_grid_is_refused(excerpt):
    x, sr, prov, ea = excerpt
    g = E.measure_grid(x, sr, analysis=ea, expected_bpm=prov["bpm_requested"])
    # measured: 3 events, no beat track (detector needs >= 4 events) -> typed refusal, confidence reported
    assert g.refusal == E.GRID_NOT_FOUND and not g.editable
    assert g.confidence == 0.0 and g.to_dict()["confidence"] == 0.0
    for res in (E.remove_bars(x, sr, g, 0, 1), E.insert_bars(x, sr, g, 1, 1, source="loop_bar"),
                E.extend_phrase(x, sr, g, 0, 1, 2), E.align_downbeat(x, sr, g, 0, 1000)):
        assert not res.ok and res.audio is None and res.reason in E.REASONS


def test_real_excerpt_declared_grid_edits(excerpt):
    """Declared grid = the generation request (96 bpm, provenance.json) anchored on the most confident measured
    event. Its measured support is reported. Every attempted edit is either accepted with all measured seam metrics
    inside the thresholds or rejected with typed failing checks; lengths are exact and runs are deterministic."""
    x, sr, prov, ea = excerpt
    anchor = max(ea.events, key=lambda e: e.confidence)
    assert anchor.confidence >= 0.9
    dg = E.declared_grid(x, sr, float(prov["bpm_requested"]), anchor.sample, analysis=ea)
    assert dg.source == "declared" and "declared_not_measured" in dg.flags
    assert 0.0 < dg.detail["beat_support"] < E.GRID_MIN_CONFIDENCE    # weak support, reported not hidden
    ops = {
        "remove_bar0": lambda **k: E.remove_bars(x, sr, dg, 0, 1, allow_declared=True, **k),
        "repeat_bar1": lambda **k: E.insert_bars(x, sr, dg, 2, 1, allow_declared=True, **k),
        "loop_bar0": lambda **k: E.insert_bars(x, sr, dg, 1, 1, source="loop_bar", allow_declared=True, **k),
    }
    accepted = 0
    for name, op in ops.items():
        r1, r2 = op(), op()
        assert r1.log.get("candidate_sha256") == r2.log.get("candidate_sha256"), name
        assert r1.ok == r2.ok and r1.failed_checks == r2.failed_checks
        sm = r1.log["seams"][0]
        L = r1.log["length"]
        assert L["n_edit"] == sum(sg["src_end"] - sg["src_start"] for sg in r1.log["segments"])
        assert L["n_out"] == L["n_edit"]                          # no out_len requested
        for chk, verdict in sm["checks"].items():
            assert verdict in ("pass", "fail", "not_measured")
        if r1.ok:
            accepted += 1
            assert all(v != "fail" for v in sm["checks"].values())
            assert sm["metrics"]["seam_step_ratio"] <= E.THRESHOLDS["seam_step_ratio_max"]
            assert abs(sm["metrics"]["fade_level_db"]) <= E.THRESHOLDS["fade_level_abs_db_max"]
            assert r1.audio.shape[1] == L["n_out"] and float(np.max(np.abs(r1.audio))) <= 1.0
            ex = op(out_len=x.shape[1])                       # exact requested length
            assert ex.ok and ex.audio.shape[1] == x.shape[1]
            _unity_exact(r1, x)
        else:
            assert r1.reason == E.CONTINUITY_REJECTED and r1.audio is None and r1.failed_checks
            assert set(r1.failed_checks) == {k for k, v in sm["checks"].items() if v == "fail"}
    assert accepted >= 1


def _find_key(d, key):
    """First value of `key` anywhere in a nested run.json (the request sits under 'args')."""
    if isinstance(d, dict):
        if key in d and d[key] not in ("", None):
            return d[key]
        for v in d.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _real(name):
    hits = sorted(glob.glob(str(REAL_AUDIO / name / "*.wav")))
    if not hits:
        pytest.skip(f"real take {name} not present")
    return _load(hits[0])


def test_real_cue_takes_low_grid_confidence_refused():
    """All VID cue takes (sparse cinematic ACE-Step output) measured: typed refusal, never an edit."""
    from app.video_score import scoring_config as sc
    all_paths = sorted(glob.glob(str(REAL_AUDIO / "vid*" / "*.wav")))
    if not all_paths:
        pytest.skip("real VID cue takes not present")

    def task(p):           # repaint takes are derived from pulse takes (arranger runs): a different population
        rj = Path(p).parent / "run.json"
        try:
            return json.loads(rj.read_text(encoding="utf-8"))["args"].get("task")
        except (OSError, ValueError, KeyError):
            return None
    all_paths = [p for p in all_paths if task(p) != "repaint"]
    def pulse(p):          # WP-19 grid-first takes (caption starts with the G1 pulse caption) are a different population
        rj = Path(p).parent / "run.json"
        try:
            return json.loads(rj.read_text(encoding="utf-8"))["args"]["caption"].startswith(sc.PULSE_CAPTION)
        except (OSError, ValueError, KeyError):
            return False
    paths = [p for p in all_paths if not pulse(p)]
    pulse_paths = [p for p in all_paths if pulse(p)]
    refusals = {}
    for p in paths:
        x, sr = _load(p)
        g = E.measure_grid(x, sr)
        if g.editable:
            continue
        refusals[os.path.basename(os.path.dirname(p))] = (g.refusal, round(g.confidence, 3))
        r = E.remove_bars(x, sr, g, 0, 1)
        assert not r.ok and r.audio is None and r.reason in E.REASONS
    # measured 2026-12-17: 13 / 13 sparse (re-measured after repaint takes were excluded: 11 / 11 text2music+cover) (non-pulse) VID cue takes refused (beat confidence 0.00-0.49)
    assert len(refusals) == len(paths), refusals
    assert all(v[0] in (E.GRID_CONFIDENCE_TOO_LOW, E.GRID_NOT_FOUND, E.GRID_TOO_SHORT) for v in refusals.values())
    # WP-24: the live arranger runs added pulse-caption takes (grid-first generation, WP-18 recommendation): measured
    # 7 / 8 editable on 2026-12-17. Asserted loosely (majority) - a measured property, not a guarantee.
    if pulse_paths:
        ed = sum(1 for p in pulse_paths if E.measure_grid(*_load(p)).editable)
        assert ed * 2 >= len(pulse_paths), (ed, len(pulse_paths))


def test_real_song_measured_grid_edit():
    x, sr = _real("g1_bpm120")
    g = E.measure_grid(x, sr, expected_bpm=120)
    assert g.editable and g.confidence >= E.GRID_MIN_CONFIDENCE
    mid = g.n_bars // 2
    r = E.remove_bars(x, sr, g, mid, 1)
    r2 = E.remove_bars(x, sr, g, mid, 1)
    assert r.log["candidate_sha256"] == r2.log["candidate_sha256"]
    sm = r.log["seams"][0]
    if r.ok:
        assert all(v != "fail" for v in sm["checks"].values())
        assert r.audio.shape[1] == x.shape[1] - (sm["src_in_sample"] - sm["src_out_sample"])
        _unity_exact(r, x)
    else:
        assert r.reason == E.CONTINUITY_REJECTED and r.failed_checks
    # tempo-octave ambiguity is refused, not silently re-grouped (g1_bpm80 measures ~161 bpm). WP-25B folds a 2x grid
    # only when the beat parity is decided (sign test p < 0.05); here it is not (measured p = 0.24): still refused
    x80, sr80 = _real("g1_bpm80")
    g80 = E.measure_grid(x80, sr80, expected_bpm=80)
    assert g80.refusal == E.TEMPO_AMBIGUOUS and g80.detail["octave_fold"]["refusal"] == "parity_undecidable"


def test_real_requested_meter_not_4_4_refused():
    """g2_ts3_s11 was generated with timesignature '3' (run.json). Without the requested meter the 4/4 downbeat
    estimate makes it 'editable' (measured conf 0.68) - with it, the edit is refused, not cut in 4-beat units."""
    x, sr = _real("g2_ts3_s11")
    run = json.loads((REAL_AUDIO / "g2_ts3_s11" / "run.json").read_text(encoding="utf-8"))
    bpb = int(_find_key(run, "timesignature"))
    g = E.measure_grid(x, sr, expected_beats_per_bar=bpb)
    assert bpb == 3 and g.refusal == E.METER_UNSUPPORTED
    r = E.remove_bars(x, sr, g, 1, 1)
    assert not r.ok and r.reason == E.METER_UNSUPPORTED and r.audio is None
