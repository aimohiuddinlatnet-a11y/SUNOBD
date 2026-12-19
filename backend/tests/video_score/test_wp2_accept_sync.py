"""WP2 acceptance (VID-046..058): sync engine measured against FIXTURE ground truth, INDEPENDENT of the code under test.

Music = the AAC click-track audio of the synthetic fixture videos in `qa/fixtures/vid` (decoded with FFmpeg), or small
synthetic beds built here (labelled SYNTHETIC). Ground truth = beat/cut times from the fixtures' *.truth.json. Error
measurement on the rendered buffer uses `_clicks()` below (envelope threshold + refractory) and NOT metrics.measure_onset.
None of this is AI music; nothing here says anything about musical quality; no listening was done.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.media import find_ffmpeg  # noqa: E402
from app.video_score.models import HitPoint  # noqa: E402
from app.video_score.sync.crossfade import beat_aligned_crossfade  # noqa: E402
from app.video_score.sync.onsets import analyze_music  # noqa: E402
from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan  # noqa: E402
from app.video_score.sync.warp import ChainCandidate, WarpPair, build_warp, choose_chain  # noqa: E402

FIX = Path(__file__).resolve().parents[4] / "qa" / "fixtures" / "vid"
SR = 48000


def truth(name):
    t = json.loads((FIX / f"{name}.truth.json").read_text("utf-8"))
    assert t["label"] == "FIXTURE" and t["real_footage"] is False
    return t


_cache: dict = {}


def fixture_audio(name):
    """Mono 48 kHz audio track of the fixture video (a click track at the truth file's bpm)."""
    if name not in _cache:
        out = FIX.parent.parent / "evidence" / "5090" / "audit" / "batchU_vid_wp2" / "cache" / f"{name}.wav"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([find_ffmpeg().ffmpeg, "-y", "-v", "error", "-i", str(FIX / f"{name}.mp4"), "-vn", "-ac",
                            "1", "-ar", str(SR), str(out)], check=True)
        y, sr = sf.read(str(out), dtype="float64")
        assert sr == SR
        _cache[name] = y
    return _cache[name]


def _clicks(y, sr, frac=0.25, refractory_s=0.12):
    """Independent click/transient finder: first sample whose 1 ms-smoothed |y| crosses `frac` of the buffer's 99.9th
    percentile envelope after a refractory gap. Returns onset times in seconds."""
    m = y if y.ndim == 1 else y.mean(axis=1) if y.shape[1] <= 2 else y.mean(axis=0)
    k = max(1, sr // 1000)
    env = np.convolve(np.abs(m), np.ones(k) / k, mode="same")
    thr = frac * np.percentile(env, 99.9)
    idx = np.nonzero((env[1:] > thr) & (env[:-1] <= thr))[0] + 1
    out, last = [], -1e9
    for i in idx:
        if i / sr - last >= refractory_s:
            out.append(i / sr)
            last = i / sr
    return np.asarray(out)


def err_ms(clicks, target_s):
    return float((clicks[np.argmin(np.abs(clicks - target_s))] - target_s) * 1000.0)


def hits_at(times, tol, kind="cut", w=0.8, snap="beat"):
    return [HitPoint(id=f"h{i}", cue_id="c", target_us=int(round(t * 1e6)), kind=kind, weight=w, snap=snap,
                     tolerance_ms=tol) for i, t in enumerate(times)]


def render(name, times, mode, strength=0.5, tol=None, **kw):
    t = truth(name)
    tol = tol if tol is not None else (40 if mode == "precision" else 80)
    return render_plan([MusicSegment(fixture_audio(name), SR, t["audio"]["bpm"])], hits_at(times, tol), [],
                       t["duration_s"], RenderSettings(sample_rate=SR, channels=1, mode=mode, sync_strength=strength,
                                                       **kw))


# 8 well-spaced hard cuts of the FIXTURE clip_060s (truth file), none inside its fast-cut bursts
CUTS8 = [6.72, 14.8, 18.44, 21.92, 29.4, 38.16, 50.04, 55.64]


def test_fixture_cut_times_are_in_the_truth_file():
    t = truth("clip_060s")
    assert all(any(abs(c - x) < 1e-9 for x in t["hard_cut_times_s"]) for c in CUTS8) and len(CUTS8) == 8


# ------------------------------------------------------------------------------------------------ VID-046
@pytest.mark.parametrize("name", ["clip_015s", "clip_030s", "clip_040s", "clip_060s", "clip_180s", "vfr_020s"])
def test_vid046_beats_within_20ms_of_truth_for_95_percent(name):
    t = truth(name)
    an = analyze_music(fixture_audio(name), SR, None)
    b = np.asarray(an.beats_s)
    truth_b = np.asarray(t["audio"]["beat_times_s"])
    # ground truth is the click TIME written into the video's audio; the AAC decode adds ~21 ms of codec priming that
    # is constant (measured on the first click, independent of the beat tracker) and is removed from the comparison.
    first = _clicks(fixture_audio(name), SR)[0]
    prime = first - truth_b[0]
    assert abs(prime) < 0.05
    errs = np.array([np.min(np.abs(b - (x + prime))) * 1000 for x in truth_b])
    assert float(np.mean(errs <= 20.0)) >= 0.95, (name, float(np.mean(errs <= 20.0)))


def test_vid046_synthetic_120bpm_click_track():
    """SYNTHETIC: 30 s, 120 BPM, one 3 ms click every 0.5 s starting at 0.25 s - truth is the construction."""
    n = 30 * SR
    y = np.zeros(n)
    truth_b = np.arange(0.25, 30.0, 0.5)
    tt = np.arange(int(0.03 * SR)) / SR
    for b in truth_b:
        i = int(round(b * SR))
        y[i:i + len(tt)] += 0.8 * np.sin(2 * np.pi * 1000 * tt) * np.exp(-tt * 120)
    an = analyze_music(y, SR, None)
    b = np.asarray(an.beats_s)
    errs = np.array([np.min(np.abs(b - x)) * 1000 for x in truth_b])
    assert float(np.mean(errs <= 20.0)) >= 0.95 and abs(an.beat_period_s - 0.5) < 0.005


# ------------------------------------------------------------------------------------------------ VID-047
@pytest.mark.parametrize("name", ["clip_015s", "clip_030s", "clip_040s", "mixed_cut_fade_030s"])
def test_vid047_hit_points_equal_truth_cuts(name):
    from fractions import Fraction
    from app.video_score import cuesheet as cs
    from app.video_score.models import ProjectSettings
    t = truth(name)
    fps = Fraction(t["fps"])
    scenes = [{"id": f"sc{s['index']}", "video_id": "v", "idx": s["index"],
               "start_us": int(Fraction(s["start_frame"]) / fps * 1_000_000),
               "end_us": int(Fraction(s["end_frame_exclusive"]) / fps * 1_000_000),
               "boundary_type": {"start": "start", "cut": "cut"}.get(s["entered_by"], "fade"), "boundary_conf": 0.9,
               "motion_mean": 0.3, "motion_peak": 0.5} for s in t["scenes"]]
    dur = int(round(t["duration_s"] * 1e6))
    sheet, _ = cs.draft_cuesheet("v", dur, "25/1", scenes, ProjectSettings(sync_strength=0.5), "scene_sync",
                                 curve=[0.4] * int(t["duration_s"] * 10))
    cut_hits = sorted(h.target_us for h in sheet.hit_points if h.kind == "cut")
    truth_us = sorted(int(round(f / 25.0 * 1e6)) for f in t["hard_cut_frames"])      # frame / fps, computed here
    assert cut_hits == truth_us                                          # count AND target_us equal ground truth
    assert all(0.0 <= h.weight <= 1.0 for h in sheet.hit_points)


# ------------------------------------------------------------------------------------------------ VID-048
def test_vid048_warp_map_strictly_increasing_and_ratio_within_budget_or_hit_dropped_and_reported():
    for mode in ("scene_sync", "precision"):
        t = truth("clip_060s")
        times = t["hard_cut_times_s"]                       # ALL 27 cuts, including the two fast-cut bursts
        res = render("clip_060s", times, mode, strength=1.0)
        lim = sc.policy_for(mode).stretch_limit
        assert res.report.policy["violations"] == 0
        assert res.report.policy["max_stretch_deviation"] <= lim + 1e-6
        ids = {h.hit_id for h in res.report.hits}
        assert ids == {f"h{i}" for i in range(len(times))}
        for h in res.report.hits:
            if h.status != "HONOURED":
                assert h.reason_code and h.detail                 # dropped -> typed reason, reported
            else:
                assert h.ratio is not None and abs(h.ratio - 1.0) <= lim + 1e-6
        dropped = [h for h in res.report.hits if h.status == "SYNC_UNREACHABLE"]
        assert {u["hit_id"] for u in res.report.unreachable} >= {h.hit_id for h in dropped}
    # the map itself: build it from independent (beat -> cut) pairs taken from the truth file
    an = analyze_music(fixture_audio("clip_060s"), SR, 128.0)
    beats = np.asarray(an.beats_s)
    pairs = []
    for i, c in enumerate(CUTS8):
        nb = float(beats[np.argmin(np.abs(beats - c))])
        pairs.append(WarpPair(f"h{i}", nb, c, 0.8))
    cands = [ChainCandidate(p.hit_id, p.video_s, p.weight, ((p.music_s, "beat", abs(p.music_s - p.video_s)),))
             for p in pairs]
    chain = choose_chain(cands, max_change=0.06, min_gap_s=0.25)
    wr = build_warp([WarpPair(h, a, next(p.video_s for p in pairs if p.hit_id == h), 0.8)
                     for h, (a, _k) in chain.chosen.items()], 60.0, mode="scene_sync", sr=SR)
    assert np.all(np.diff(wr.map.music_s) > 0) and np.all(np.diff(wr.map.video_s) > 0)
    assert np.all(np.abs(wr.map.ratios() - 1.0) <= 0.06 + 1e-9)


# ------------------------------------------------------------------------------------------------ VID-049 / 050
def _sync_stats(res, times):
    cl = _clicks(res.audio, SR)
    rep = {h.hit_id: h for h in res.report.hits}
    honoured = [i for i in range(len(times)) if rep[f"h{i}"].status == "HONOURED"]
    errs = [abs(err_ms(cl, times[i])) for i in honoured]
    return errs, honoured, rep


def test_vid049_scene_sync_median_30ms_p95_60ms_on_rendered_file_8_cuts():
    res = render("clip_060s", CUTS8, "scene_sync", strength=1.0)
    errs, honoured, rep = _sync_stats(res, CUTS8)
    assert len(honoured) >= 7, {k: (v.status, v.reason_code) for k, v in rep.items()}      # reached cuts
    for i in range(8):
        if i not in honoured:                                 # a cut that cannot be reached is LISTED, never hidden
            assert rep[f"h{i}"].status == "SYNC_UNREACHABLE" and rep[f"h{i}"].reason_code
    assert float(np.median(errs)) <= 30.0 and float(np.percentile(errs, 95)) <= 60.0
    # the same measurement must agree with the engine's own report (no self-flattering report)
    own = [abs(rep[f"h{i}"].error_ms) for i in honoured]
    assert abs(float(np.median(own)) - float(np.median(errs))) <= 5.0
    # default strength 0.5: whichever hits are not reached are LISTED with a typed reason, and the rest meet the bound
    res5 = render("clip_060s", CUTS8, "scene_sync", strength=0.5)
    errs5, hon5, rep5 = _sync_stats(res5, CUTS8)
    assert float(np.median(errs5)) <= 30.0 and float(np.percentile(errs5, 95)) <= 60.0
    assert all(rep5[f"h{i}"].reason_code for i in range(8) if i not in hon5)


def test_vid050_precision_p95_40ms_every_hit_within_one_frame_when_budget_allows():
    res = render("clip_060s", CUTS8, "precision", strength=1.0, tol=40)
    errs, honoured, rep = _sync_stats(res, CUTS8)
    assert len(honoured) >= 6
    assert float(np.percentile(errs, 95)) <= 40.0 and max(errs) <= 40.0           # one frame at 25 fps = 40 ms
    for i in range(8):
        if i not in honoured:                                  # unreachable hits are listed with a typed reason
            assert rep[f"h{i}"].reason_code in {"NO_ANCHOR", "STRETCH_CAP", "SLEW", "DISPLACED", "MIN_GAP",
                                                "SEGMENT_TOO_SHORT", "CHAIN_CONFLICT"}
    assert {u["hit_id"] for u in res.report.unreachable} == {h for h, v in rep.items() if v.status == "SYNC_UNREACHABLE"}


# ------------------------------------------------------------------------------------------------ VID-052
def test_vid052_hit_needing_30_percent_stretch_is_dropped_and_reported():
    """SYNTHETIC: transient bursts at 2.0 and 4.0 s (2.0 s apart); video wants them 2.6 s apart = +30 %."""
    y = np.zeros(8 * SR)
    tt = np.arange(int(0.05 * SR)) / SR
    for b in (2.0, 4.0, 6.0):
        i = int(round(b * SR))
        y[i:i + len(tt)] += 0.9 * np.sin(2 * np.pi * 800 * tt) * np.exp(-tt * 90)
    hits = [HitPoint(id="a", cue_id="c", target_us=2_000_000, kind="cut", weight=0.9, snap="onset", tolerance_ms=700),
            HitPoint(id="b", cue_id="c", target_us=4_600_000, kind="cut", weight=0.5, snap="onset", tolerance_ms=700)]
    res = render_plan([MusicSegment(y, SR, None)], hits, [], 8.0,
                      RenderSettings(sample_rate=SR, channels=1, mode="scene_sync", sync_strength=1.0))
    rows = {h.hit_id: h for h in res.report.hits}
    assert rows["a"].status == "HONOURED"
    assert rows["b"].status == "SYNC_UNREACHABLE" and rows["b"].reason_code in ("STRETCH_CAP", "DISPLACED", "SLEW")
    assert [u["hit_id"] for u in res.report.unreachable] == ["b"]
    assert res.report.unreachable[0]["required_ratio"] is not None and \
        abs(res.report.unreachable[0]["required_ratio"] - 1.3) < 0.02
    assert res.report.policy["max_stretch_deviation"] <= sc.policy_for("scene_sync").stretch_limit + 1e-6


def test_vid052_global_stretch_beyond_15_percent_flags_cue_for_regeneration(monkeypatch, tmp_path):
    """A take whose measured tempo is 20 % off the plan (beyond 15 %) is flagged MODEL_TEMPO_DRIFT and regenerated."""
    import tempfile
    from app import db
    from app.l23 import store as l23_store
    from app.video_score import generate as gen, planner as pl, revisions, rights, store, cuesheet as cs
    from app.video_score.arrange import arranger as ar
    from app.video_score.arrange.budget import Budget
    from app.video_score.models import Cue, CueSheet, ProjectSettings, VideoAsset
    tmp = Path(tempfile.mkdtemp(prefix="vstest_wp2s_"))
    monkeypatch.setattr(db, "DB_PATH", tmp / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", tmp)
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    try:
        aid = rights.record_attestation({"owns_or_licensed": True, "third_party_music_present": False,
                                         "allow_reference_audio": False})["id"]
        a = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path="x", sha256="ab" * 32, fps_num=25,
                       fps_den=1, duration_us=20_000_000, rights_attestation_id=aid, status="ready")
        store.insert_video_asset(a)
        rights.bind_attestation(aid, a.id)
        proj = revisions.create_project(a.id, "p", "scene_sync", ProjectSettings(tempo_bpm=100.0))
        sheet = CueSheet(video_id=a.id, duration_us=20_000_000, fps="25/1",
                         cues=[Cue(id="c1", idx=0, start_us=0, end_us=20_000_000, prompt="x", tempo_bpm=100.0,
                                   key="A minor")])
        cs.apply_cuesheet(proj["id"], proj["current_revision_id"], sheet)

        class Drifty(gen.StubAdapter):                  # FIXTURE: first call 20 % too fast, later calls on tempo
            n = 0

            def generate(self, req):
                Drifty.n += 1
                if Drifty.n == 1:
                    req = gen.AdapterRequest(**{**req.__dict__, "bpm": req.bpm * 1.2})
                return super().generate(req)

        ad = Drifty()
        gen.run_generation(proj["id"], adapter=ad, takes_dir=tmp / "takes")
        budget = Budget(max_calls=5, max_wall_s=600.0)
        out = ar._tempo_check(proj["id"], "c1", {"gen_bpm": 100.0}, "scene_sync", budget, ad, tmp / "takes", None,
                              "system", None, {}, "acestep-v15-turbo")
        assert out["status"] == "MODEL_TEMPO_DRIFT" and out["first"]["drift"] > 0.15
        assert out["regenerated"] is True and out["second"]["drift"] < 0.06 and out["kept"] == "second"
    finally:
        if db._db is not None:
            db._db.close()


# ------------------------------------------------------------------------------------------------ VID-053
def _tone_click_take(bpm, sr, dur, f0, clicks=True):
    """SYNTHETIC take: sustained tone + a click on every beat (beat times are the construction)."""
    t = np.arange(int(dur * sr)) / sr
    y = 0.2 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * f0 * 1.5 * t)
    p = 60.0 / bpm
    tt = np.arange(int(0.04 * sr)) / sr
    for b in (np.arange(0.1, dur, p) if clicks else []):
        i = int(round(b * sr))
        y[i:i + len(tt)] += 0.5 * np.sin(2 * np.pi * 1200 * tt) * np.exp(-tt * 100)
    return y


def test_vid053_crossfade_80_1500ms_on_beat_energy_within_1db_no_click():
    bpm, sr = 120.0, SR
    a = _tone_click_take(bpm, sr, 10.0, 220.0)
    b = _tone_click_take(bpm, sr, 10.0, 233.0)
    a_beats = np.arange(0.1, 10.0, 0.5)
    b_beats = np.arange(0.1, 10.0, 0.5)
    for beats in (0.25, 1.0, 2.0, 8.0):
        out, meta = beat_aligned_crossfade(a, b, a_beats, b_beats, sr, beats)
        out = out[0]
        assert 80.0 <= meta["fade_ms"] <= 1500.0
        # the join sits on a's beat grid and the fade is centred on that beat (independent: compare to the grid)
        mid = meta["join_s"] + meta["fade_ms"] / 2000.0                  # centre of the fade, from the fade window
        grid_off = min(abs(mid - x) for x in a_beats)                    # distance to a's beat grid (the truth)
        assert meta["centred"] and grid_off <= 0.001, (beats, grid_off)  # centred on a beat
        # energy: RMS of the fade window vs the same-phase windows before and after it
        f0, f1 = meta["join_s"], meta["join_s"] + meta["fade_ms"] / 1000.0
        w = lambda s0, s1: float(np.sqrt(np.mean(out[int(s0 * sr):int(s1 * sr)] ** 2)))   # noqa: E731
        # same-length windows at the SAME beat phase (a whole number of beats = 2.0 s away) before and after the fade
        ref = np.sqrt(0.5 * (w(f0 - 2.0, f1 - 2.0) ** 2 + w(f0 + 2.0, f1 + 2.0) ** 2))
        dev_db = 20 * np.log10(w(f0, f1) / ref)
        assert abs(dev_db) <= 1.0, (beats, dev_db)
        # no click: repeat the join on click-FREE versions of both takes (pure tones) and require the sample-to-sample
        # step in +/-2 ms around the fade start / end / centre to exceed the steady-state step elsewhere by < -60 dBFS
        ta = _tone_click_take(bpm, sr, 10.0, 220.0, clicks=False)
        tb = _tone_click_take(bpm, sr, 10.0, 233.0, clicks=False)
        o2, m2 = beat_aligned_crossfade(ta, tb, a_beats, b_beats, sr, beats)
        o2 = o2[0]
        d2 = np.abs(np.diff(o2))
        w2 = int(0.002 * sr)
        steady = float(np.max(np.concatenate([d2[: int((m2["join_s"] - 0.5) * sr)],
                                              d2[int((m2["join_s"] + m2["fade_ms"] / 1000 + 0.5) * sr):]])))
        for edge in (m2["join_s"], m2["beat_s"], m2["join_s"] + m2["fade_ms"] / 1000):
            c = int(edge * sr)
            assert float(d2[c - w2:c + w2].max()) <= steady + 10 ** (-60 / 20), (beats, edge)


# ------------------------------------------------------------------------------------------------ VID-054 / 055
def _pad_bed(dur, seed=1):
    """SYNTHETIC steady program: pad + click every 0.5 s; constant loudness so shaping is the only change."""
    t = np.arange(int(dur * SR)) / SR
    y = 0.18 * np.sin(2 * np.pi * 196 * t) + 0.12 * np.sin(2 * np.pi * 294 * t)
    tt = np.arange(int(0.04 * SR)) / SR
    for b in np.arange(0.25, dur, 0.5):
        i = int(round(b * SR))
        y[i:i + len(tt)] += 0.25 * np.sin(2 * np.pi * 900 * tt) * np.exp(-tt * 90)
    return y


def _rms_db(y, sr, win=1.0, hop=0.5):
    n = int(win * sr)
    return np.array([20 * np.log10(np.sqrt(np.mean(y[i:i + n] ** 2)) + 1e-12) for i in range(0, len(y) - n, int(hop * sr))])


def test_vid054_intensity_shaping_raises_correlation_and_gain_never_exceeds_4db():
    dur = 40.0
    curve = np.concatenate([np.linspace(0.1, 0.9, 200), np.linspace(0.9, 0.2, 100), np.linspace(0.2, 0.7, 100)])  # 10 Hz
    bed = _pad_bed(dur)
    res = render_plan([MusicSegment(bed, SR, 120.0)], [], [], dur,
                      RenderSettings(sample_rate=SR, channels=1, mode="emotional", intensity=list(curve),
                                     ending="hard_stop", end_marker_s=dur))
    plain = render_plan([MusicSegment(bed, SR, 120.0)], [], [], dur,
                        RenderSettings(sample_rate=SR, channels=1, mode="emotional", ending="hard_stop",
                                       end_marker_s=dur))
    n = min(len(res.audio), len(plain.audio))
    a_db, b_db = _rms_db(res.audio[:n], SR), _rms_db(plain.audio[:n], SR)
    tgt = np.interp(np.arange(len(a_db)) * 0.5 + 0.5, np.arange(len(curve)) / 10.0, curve)
    r_shaped = np.corrcoef(a_db, tgt)[0, 1]
    r_plain = np.corrcoef(b_db, tgt)[0, 1]
    assert r_shaped > r_plain + 0.2 and r_shaped > 0.8, (r_shaped, r_plain)
    assert float(np.max(np.abs(a_db - b_db))) <= 4.0 + 1e-6              # window RMS change never above 4 dB


def test_vid055_loudest_second_starts_within_250ms_of_the_climax_target():
    dur, climax = 30.0, 18.0
    curve = np.full(int(dur * 10), 0.5)                                      # target curve is flat except the ramp
    bed = _pad_bed(dur)
    res = render_plan([MusicSegment(bed, SR, 120.0)], [], [], dur,
                      RenderSettings(sample_rate=SR, channels=1, mode="emotional", intensity=list(curve),
                                     climax_s=climax, ending="hard_stop", end_marker_s=dur))
    y = res.audio
    n = SR
    hop = SR // 100
    e = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(0, len(y) - n, hop)])
    start = float(np.argmax(e) * hop / SR)
    assert abs(start - climax) <= 0.25, start                          # the loudest 1 s window STARTS at the climax


# ------------------------------------------------------------------------------------------------ VID-056
def test_vid056_rendered_bpm_differs_from_requested_by_the_reported_stretch_ratio():
    """SYNTHETIC 100 BPM click bed; two cuts ask for the music to run 4 % faster between them."""
    bpm = 100.0
    p = 60.0 / bpm
    y = np.zeros(40 * SR)
    tt = np.arange(int(0.04 * SR)) / SR
    for b in np.arange(0.3, 40.0, p):
        i = int(round(b * SR))
        y[i:i + len(tt)] += 0.8 * np.sin(2 * np.pi * 1000 * tt) * np.exp(-tt * 100)
    # beat k at 0.3 + k*p: pin beat 4 -> its own time, beat 12 -> 8 beats * p / 1.04 later (inside the snap window)
    t0 = 0.3 + 4 * p
    t1 = t0 + 8 * p / 1.04
    hits = hits_at([t0, t1], 40)
    res = render_plan([MusicSegment(y, SR, bpm)], hits, [], 40.0,
                      RenderSettings(sample_rate=SR, channels=1, mode="precision", sync_strength=1.0))
    assert [h.status for h in res.report.hits] == ["HONOURED", "HONOURED"]
    cl = _clicks(res.audio, SR)
    inside = cl[(cl > t0 + 0.1) & (cl < t1 - 0.1)]
    eff_bpm = 60.0 / float(np.median(np.diff(inside)))
    ratio = res.report.hits[1].ratio                       # local stretch ratio reported (video s per music s)
    assert ratio is not None and abs(ratio - 1.0) <= sc.policy_for("precision").stretch_limit + 1e-6
    assert abs(eff_bpm - bpm / ratio) <= 0.01 * bpm        # rendered tempo = requested / reported ratio
    assert abs(ratio - 1 / 1.04) <= 0.01


# ------------------------------------------------------------------------------------------------ VID-057
def test_vid057_two_renders_have_identical_sha256():
    t = truth("clip_060s")
    shas = []
    for _ in range(2):
        res = render("clip_060s", t["hard_cut_times_s"], "precision", strength=1.0)
        shas.append((hashlib.sha256(np.ascontiguousarray(res.audio).tobytes()).hexdigest(),
                     hashlib.sha256(res.report.to_json().encode()).hexdigest()))
    assert shas[0] == shas[1]


# ------------------------------------------------------------------------------------------------ VID-058
def test_vid058_sync_report_has_every_required_field():
    res = render("clip_060s", CUTS8, "scene_sync", strength=1.0, ending="hard_stop", end_marker_s=60.0)
    d = res.report.to_dict()
    for k in ("mean_abs_error_ms", "p95_abs_error_ms", "max_abs_error_ms", "duration_error_samples", "end_error_ms"):
        assert k in d, k
    assert d["duration_error_samples"] == 0 and isinstance(d["end_error_ms"], float)
    assert d["duration"]["target_samples"] == 60 * SR
    assert len(d["hits"]) == 8
    for h in d["hits"]:
        for k in ("target_us", "achieved_us", "error_ms", "anchor_kind", "ratio"):
            assert k in h, k
        if h["status"] == "HONOURED":
            assert h["achieved_us"] is not None and h["ratio"] is not None and h["anchor_kind"]
    errs = [abs(h["error_ms"]) for h in d["hits"] if h["status"] == "HONOURED"]
    assert abs(d["max_abs_error_ms"] - max(errs)) < 0.01 and abs(d["mean_abs_error_ms"] - np.mean(errs)) < 0.01
    assert abs(d["p95_abs_error_ms"] - np.percentile(errs, 95)) < 0.01
    json.loads(res.report.to_json())


def test_vid058_end_error_ms_is_small_on_sustained_program_for_each_ending_style():
    """SYNTHETIC sustained bed: the measured audible end (-50 dB re peak) lands within 25 ms (ring_out 100 ms) of the planned end."""
    dur = 20.0
    bed = _pad_bed(30.0)
    for style, kw in (("hard_stop", {"end_marker_s": 17.0}), ("ring_out", {"end_marker_s": 15.0, "ring_out_s": 1.5}),
                      ("fade", {"fade_s": 2.0})):
        res = render_plan([MusicSegment(bed, SR, 120.0)], [], [], dur,
                          RenderSettings(sample_rate=SR, channels=1, mode="emotional", ending=style, **kw))
        # the raised-cosine ring-out tail is below -50 dB for its last ~70 ms, so that style gets a looser bound
        assert abs(res.report.end_error_ms) <= (100.0 if style == "ring_out" else 25.0), (style, res.report.end_error_ms)
        assert res.report.duration_error_samples == 0
