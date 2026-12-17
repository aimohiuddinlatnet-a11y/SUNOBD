"""WP-12 sync truthfulness (B017 measured error, B018 coverage) on REAL AI output + pure-DSP error tests.

REAL-AI-OUTPUT NOTICE: `qa/fixtures/vid/real_take_excerpt` is a bit-exact 7 s excerpt of a real ACE-Step
(acestep-v15-turbo) take from the first real run (provenance.json, README.md). It is used only to prove the sync
REPORT tells the truth on real music: no synthetic substitution for the real-take analysis. The pure-DSP tests use
synthetic beds with a known onset sample and are labelled as such. Nothing here is evidence of music quality and no
VID row is marked PASS by these tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.video_score.models import HitPoint
from app.video_score.sync.crossfade import crossfade_at
from app.video_score.sync.metrics import (MEASURE_SEARCH_MS, R_NO_ANCHOR, R_OUT_OF_TOL, measure_onset)
from app.video_score.sync.onsets import analyze_music, detect_transients, refine_onset
from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan
from app.video_score.sync.warp import ChainCandidate, WarpPair, build_warp, choose_chain

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid" / "real_take_excerpt"
WAV = FIX / "REAL-AI-OUTPUT_acestep-v15-turbo_cue001_10.0-17.0s.wav"
TRANSIENTS = (0.0449, 2.5389, 5.0526)          # excerpt-relative, see README (>= 4 dB / 20 ms split window)


@pytest.fixture(scope="module")
def real():
    if not WAV.exists():
        pytest.fail(f"REAL-AI-OUTPUT fixture missing: {WAV} (see qa/fixtures/vid/real_take_excerpt/README.md)")
    y, sr = sf.read(str(WAV), dtype="float64", always_2d=True)
    return y, sr


def hp(i, t, kind="cut", w=0.8, snap="beat", tol=80):
    return HitPoint(id=i, cue_id="c", target_us=int(round(t * 1e6)), kind=kind, weight=w, snap=snap, tolerance_ms=tol)


def render(y, sr, hits, out_sr=48000, mode="scene_sync", strength=0.5, dur=6.5, kind="final"):
    return render_plan([MusicSegment(y, sr, 98.0)], hits, [], dur,
                       RenderSettings(sample_rate=out_sr, channels=2, mode=mode, sync_strength=strength,
                                      render_kind=kind))


def rms_step_ms(mono, sr, target_s, search_ms=50.0):
    """INDEPENDENT of backend code: position of the largest 10 ms-RMS dB step (1 ms hop) near the target."""
    w = sr // 100
    c = np.concatenate([[0.0], np.cumsum(mono ** 2)])
    i = np.arange(int((target_s - search_ms / 1000) * sr), int((target_s + search_ms / 1000) * sr), sr // 1000)
    pre = 10 * np.log10((c[i] - c[i - w]) / w + 1e-12)
    post = 10 * np.log10((c[i + w] - c[i]) / w + 1e-12)
    return float(i[int(np.argmax(post - pre))] / sr * 1000.0)


# ----------------------------------------------------------------------------- fixture provenance

def test_real_fixture_provenance_and_label():
    prov = json.loads((FIX / "provenance.json").read_text("utf-8"))
    assert prov["label"] == "REAL-AI-OUTPUT" and prov["ai_output"] is True and prov["fixture"] is False
    assert prov["ace_model"] == "acestep-v15-turbo" and prov["processing"].startswith("none")
    assert hashlib.sha256(WAV.read_bytes()).hexdigest() == prov["sha256"]
    assert WAV.stat().st_size <= 3 * 1024 * 1024
    assert "REAL-AI-OUTPUT" in (FIX / "README.md").read_text("utf-8")


# ----------------------------------------------------------------------------- pure DSP: the error computation

def _bed(sr, dur=4.0, seed=3):
    """FIXTURE (synthetic): sustained 110 Hz + 220 Hz tone and low noise - no onset anywhere."""
    t = np.arange(int(dur * sr)) / sr
    rng = np.random.default_rng(seed)
    return 0.15 * np.sin(2 * np.pi * 110 * t) + 0.08 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t))


def _with_onset(sr, at_s):
    """FIXTURE: bed + a decaying 900 Hz burst starting exactly at sample round(at_s * sr)."""
    y = _bed(sr)
    i = int(round(at_s * sr))
    n = int(0.3 * sr)
    tt = np.arange(n) / sr
    y[i:i + n] += 0.6 * np.sin(2 * np.pi * 900 * tt) * np.exp(-tt * 12)
    return y


@pytest.mark.parametrize("sr", [24000, 48000])
@pytest.mark.parametrize("off_ms", [-180.0, -37.0, 0.0, 12.5, 95.0, 180.0])
def test_measured_error_is_signed_exact_and_unclamped(sr, off_ms):
    on = 2.0
    y = _with_onset(sr, on)
    target = on - off_ms / 1000.0                     # error = onset - target = +off_ms
    act, rise = measure_onset(y, sr, target, tolerance_ms=80)
    assert act is not None and rise >= 4.0
    assert abs((act - target * 1000.0) - off_ms) <= 1.0          # within 1 ms of the true signed error
    # |off| = 180 ms lies outside the OLD +/-100 ms window: the true value is reported, not a cap at -/+100
    if abs(off_ms) > 100:
        assert abs(act - target * 1000.0) > 150


@pytest.mark.parametrize("sr", [24000, 48000])
def test_no_onset_gives_none_never_the_window_edge(sr):
    y = _bed(sr)
    for t in (0.8, 1.5, 2.2, 3.1):
        act, _ = measure_onset(y, sr, t, tolerance_ms=80)
        assert act is None                                         # nothing measurable -> None, not t - 100 ms
    # the LEGACY measure on the same sustained bed returns (about) the window start: the B017 '-100 ms' signature
    pinned = [abs(refine_onset(y, sr, t, 100.0) - (t - 0.1)) < 0.003 for t in (0.8, 1.5, 2.2, 3.1)]
    assert sum(pinned) >= 2


# ----------------------------------------------------------------------------- REAL take: what was wrong (B017)

def test_real_take_legacy_measure_is_pinned_new_measure_is_not(real):
    y, sr = real
    mono = y.mean(axis=1)
    tr, db = detect_transients(mono, sr)
    strong = tr[db >= 6.0]
    assert np.allclose(strong, TRANSIENTS, atol=0.002)           # one clear transient per bar in this excerpt
    assert len(tr) - len(strong) <= 1                            # + one marginal 4.05 dB event at 6.1755 s
    ts = np.linspace(0.4, 6.6, 63)
    legacy_pinned = 0
    for t in ts:
        legacy_pinned += abs(refine_onset(mono, sr, float(t), 100.0) - (t - 0.1)) < 0.002
        act, _ = measure_onset(mono, sr, float(t), tolerance_ms=80)
        if act is None:
            continue
        err = act - t * 1000.0
        assert abs(err) < MEASURE_SEARCH_MS - 0.5                # never the window edge
        assert np.min(np.abs(tr * 1000.0 - act)) <= 2.0          # only ever reports a real transient of the take
    assert legacy_pinned / len(ts) >= 0.4                        # legacy: 'error' = exactly -100 ms most of the time


# ----------------------------------------------------------------------------- REAL take through the render

@pytest.mark.parametrize("out_sr", [48000, 24000])
def test_real_take_render_report_is_measured_truth(real, out_sr):
    y, sr = real
    hits = [hp("near", TRANSIENTS[1] + 0.100),                   # real transient 100 ms early -> warp moves it
            hp("pad", 3.9),                                      # sustained pad, nearest transient 1.15 s away
            hp("tight", TRANSIENTS[2] + 0.030, w=0.7, tol=0)]   # tolerance 0: verification must decide
    r = render(y, sr, hits, out_sr=out_sr, kind="final" if out_sr == 48000 else "preview")
    rep = r.report
    assert rep.sample_rate == out_sr and rep.render == ("final" if out_sr == 48000 else "preview")
    by = {h.hit_id: h for h in rep.hits}
    mono = np.asarray(r.audio).mean(axis=1)

    near = by["near"]
    assert near.status == "HONOURED" and near.reason_code == ""
    assert abs(near.error_ms) <= 1.0                             # measured on THIS buffer
    assert abs(near.planned_error_ms - (-100.0)) <= 2.0          # the warp had to absorb -100 ms
    # recomputing on the returned buffer gives the reported number (the report describes this exact buffer)
    act, _ = measure_onset(mono, out_sr, near.target_ms / 1000.0, 80)
    assert abs(act - near.actual_ms) < 1e-6
    # independent cross-check (numpy only): the 10 ms-RMS energy step sits at the target too
    assert abs(rms_step_ms(mono, out_sr, near.target_ms / 1000.0) - near.target_ms) <= 10.0

    pad = by["pad"]
    assert pad.status == "NO_ANCHOR" and pad.reason_code == R_NO_ANCHOR and "nearest" in pad.detail
    assert pad.error_ms is None or abs(pad.error_ms) < MEASURE_SEARCH_MS - 0.5

    tight = by["tight"]                                          # anchored; HONOURED only if |err| <= 0 ms
    assert tight.status in ("HONOURED", R_OUT_OF_TOL)
    if tight.status == R_OUT_OF_TOL:
        assert tight.reason_code == R_OUT_OF_TOL and abs(tight.error_ms) > 0
    for h in rep.hits:                                           # invariant: HONOURED <=> measured within tolerance
        if h.status == "HONOURED":
            assert h.error_ms is not None and abs(h.error_ms) <= h.tolerance_ms
        else:
            assert h.reason_code
    d = rep.to_dict()
    assert d["measurement"]["clamped"] is False and d["hits_honoured"] == sum(h.status == "HONOURED" for h in rep.hits)
    assert d["anchored_error"]["n"] + d["anchored_error"]["unmeasured"] == d["hits_anchored"]
    row = next(x for x in d["hits"] if x["hit_id"] == "near")
    assert row["target_us"] == int(round(near.target_ms * 1000)) and row["achieved_us"] is not None
    assert next(x for x in d["hits"] if x["hit_id"] == "pad")["achieved_us"] is None
    json.loads(rep.to_json())


def test_real_take_true_error_beyond_old_cap_is_reported(real):
    y, sr = real
    t = TRANSIENTS[2] - 0.180                                    # 180 ms before a real transient, out of the window
    r = render(y, sr, [hp("late", t)], mode="precision", strength=0.0)
    h = r.report.hits[0]
    assert h.status == "NO_ANCHOR" and h.status != "HONOURED"
    assert h.error_ms is not None and abs(h.error_ms - 180.0) <= 2.0   # true error, not clamped to 100


def test_real_take_report_sample_rates_agree(real):
    y, sr = real
    hits = [hp("near", TRANSIENTS[1] + 0.060)]
    a = render(y, sr, hits, out_sr=48000).report.hits[0]
    b = render(y, sr, hits, out_sr=24000, kind="preview").report.hits[0]
    assert a.status == b.status == "HONOURED"
    assert abs(a.error_ms) <= 1.0 and abs(b.error_ms) <= 1.0


# ----------------------------------------------------------------------------- cue placement (B018 contributor)

def test_cue_start_join_places_next_take_at_cue_start_and_keeps_its_first_hit(real):
    y, sr = real
    a, b = y[: int(4.0 * sr)].T, y.T          # b = a cue take from its own start: first transient at 0.0449 s
    out, meta = crossfade_at(a, b, 3.0, sr, int(0.25 * sr))
    st = int(3.0 * sr)
    assert out.shape[1] == st + b.shape[1] and meta["join_s"] == 3.0
    r = int(0.005 * sr)
    tail = out[:, st + r:st + int(0.25 * sr)] - b[:, r:int(0.25 * sr)]
    assert np.abs(tail).max() <= np.abs(a[:, st + r:st + int(0.25 * sr)]).max() + 1e-12   # b at unity, a fading
    act, _ = measure_onset(out.mean(axis=0), sr, 3.0 + TRANSIENTS[0], 80)
    assert abs(act - (3.0 + TRANSIENTS[0]) * 1000) <= 1.0     # the incoming cue's first hit is at its cue time
    seg = [MusicSegment(a, sr, 98.0), MusicSegment(b, sr, 98.0, start_s=3.0)]
    rr = render_plan(seg, [hp("cue2", 3.0 + TRANSIENTS[0])], [], 6.0, RenderSettings(sample_rate=sr, mode="scene_sync"))
    h = rr.report.hits[0]
    assert h.status == "HONOURED" and abs(h.error_ms) <= 1.0
    short = render_plan([MusicSegment(a[:, : int(2.0 * sr)], sr), MusicSegment(b, sr, start_s=3.0)], [], [], 6.0,
                        RenderSettings(sample_rate=sr))
    assert any(w["code"] == "MUSIC_GAP" for w in short.report.warnings)   # a gap is reported, not hidden


# ----------------------------------------------------------------------------- chain choice (pure)

def test_chain_uses_next_best_anchor_groups_cluster_and_types_reasons():
    c = [ChainCandidate("A", 2.0, 0.6, ((2.08, "beat", 0.08), (1.97, "beat", 0.10))),
         ChainCandidate("B", 2.5, 0.6, ((2.47, "beat", 0.05),)),
         ChainCandidate("C", 2.55, 0.3, ((2.51, "onset", 0.08),)),
         ChainCandidate("D", 6.0, 0.2, ((4.0, "beat", 0.0),))]
    res = choose_chain(c, max_change=0.06, min_gap_s=0.25)      # Scene Sync limit (WP-15: was 0.12)
    # greedy-nearest would take A@2.08, after which B needs ratio 1.28: the optimum takes A@1.97 and keeps both
    assert res.chosen == {"A": (1.97, "beat"), "B": (2.47, "beat")}
    assert res.excluded["C"][0] == "MIN_GAP" and res.excluded["C"][3] == "B"
    code, why, ratio, _ = res.excluded["D"]
    assert code == "STRETCH_CAP" and ratio > 1.06 and "cap" in why
    w = build_warp([WarpPair(h, m, {"A": 2.0, "B": 2.5}[h]) for h, (m, _) in res.chosen.items()], 8.0)
    assert not w.unreachable and w.max_ratio_deviation <= 0.06 + 1e-9


def test_unanchorable_heavy_hit_does_not_block_reachable_lighter_neighbour(real):
    y, sr = real
    heavy = hp("heavy", TRANSIENTS[1] - 0.200, w=0.95)          # 200 ms before the transient: outside the window
    light = hp("light", TRANSIENTS[1] + 0.040, w=0.5)           # 240 ms after heavy, < 250 ms min gap
    r = render(y, sr, [heavy, light])
    by = {h.hit_id: h for h in r.report.hits}
    assert by["heavy"].status == "NO_ANCHOR"
    assert by["light"].status == "HONOURED" and abs(by["light"].error_ms) <= 1.0
