"""D1 (long-cue part joins), D3 (stale GPU lock) and two small defects. Synthetic signals only: nothing here is AI
output and nothing counts as such."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from app.video_score import generate as gen, planner as pl, store  # noqa: E402
from app.video_score.analysis import audio_profile as A  # noqa: E402
from app.video_score.sync.joinlevel import match_join, rms_db  # noqa: E402
from tests.video_score.test_wp05_generate import CAPS, cur_sheet, env, make_project  # noqa: E402,F401
from tests.video_score.test_wp08_api import env as env_api  # noqa: E402,F401

SR = 16000
ROOT = Path(__file__).resolve().parents[4]


def tone(db, secs, sr=SR, f=220.0):
    amp = 10 ** (db / 20) * np.sqrt(2)          # sine RMS = amp / sqrt(2)
    t = np.arange(int(secs * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ D1a loudness
def test_match_join_gain_matches_step_and_is_bounded():
    a, b = tone(-30, 6), tone(-42, 6)                      # next part 12 dB quieter
    m = match_join(a[None], b[None], SR, a.size)
    assert m["applied"] and abs(m["step_db"] + 12) < 0.3 and abs(m["gain_db"] - 12) < 0.3 and abs(m["residual_db"]) < 0.3
    big = match_join(tone(-30, 6)[None], tone(-60, 6)[None], SR, 6 * SR)       # 30 dB: bounded, residual recorded
    assert big["gain_db"] == 15.0 and abs(big["residual_db"] + 15) < 0.3 and "bound" in big["reason"]
    loud = match_join(tone(-30, 6)[None], tone(-18, 6)[None], SR, 6 * SR)       # louder next part is attenuated
    assert loud["applied"] and loud["gain_db"] < -11


def test_match_join_does_not_boost_silence():
    m = match_join(tone(-30, 6)[None], np.zeros((1, 6 * SR), np.float32), SR, 6 * SR)
    assert not m["applied"] and m["gain_db"] == 0.0 and "silent" in m["reason"]


def _write_part(path, y):
    sf.write(str(path), np.stack([y, y], axis=1), SR, subtype="PCM_24")
    return path


def _join(tmp, parts, **kw):
    rep: list = []
    out = gen.join_parts(parts, tmp / "j.wav", 1.0, report=rep, **kw)
    y, _ = sf.read(str(out), dtype="float32")
    return y.mean(axis=1), rep


def test_join_parts_removes_level_step_and_records_it(tmp_path):
    p1 = _write_part(tmp_path / "p1.wav", tone(-24, 14))        # planned 10 s + 4 s pad
    p2 = _write_part(tmp_path / "p2.wav", tone(-36, 14))        # 12 dB step at the join
    y, rep = _join(tmp_path, [(p1, 10.0), (p2, 10.0)])
    before, after = rms_db(y[None], SR, 7 * SR, 9 * SR), rms_db(y[None], SR, 11 * SR, 13 * SR)
    assert abs(before - after) < 0.5 and len(rep) == 1 and rep[0]["applied"] and abs(rep[0]["gain_db"] + rep[0]["trend"]["max_gain_db"] - 12) < 0.3
    y0, rep0 = _join(tmp_path, [(p1, 10.0), (p2, 10.0)], match_levels=False)        # reversible: old behaviour
    assert rep0 == [] and abs(rms_db(y0[None], SR, 7 * SR, 9 * SR) - rms_db(y0[None], SR, 11 * SR, 13 * SR)) > 11


def test_join_parts_drops_continuation_lead(tmp_path):
    p1 = _write_part(tmp_path / "p1.wav", tone(-24, 14))
    marker = np.concatenate([tone(-24, 3, f=1000.0), tone(-24, 11, f=330.0)])       # 3 s lead re-renders the tail
    p2 = _write_part(tmp_path / "p2.wav", marker)
    y, _ = _join(tmp_path, [(p1, 10.0), (p2, 10.0, 3.0)])
    seg = y[11 * SR:12 * SR]
    spec = np.abs(np.fft.rfft(seg))
    assert abs(np.fft.rfftfreq(seg.size, 1 / SR)[int(spec.argmax())] - 330.0) < 5        # lead (1 kHz) is gone


# ------------------------------------------------------------------------------------------------ D1b beat snap
BAR = 2_000_000          # 120 bpm


def test_split_cue_unchanged_without_scenes():
    for L in (70, 100, 130, 200):
        assert pl.split_cue(0, int(L * 1e6), 120, 60.0) == pl.split_cue_ex(0, int(L * 1e6), 120, 60.0)[0]
    parts, info = pl.split_cue_ex(0, 100_000_000, 120, 60.0)
    assert info[0]["mode"] == "bar" and info[0]["join_us"] % BAR == 0 and info[0]["reason"] == ""


def test_scene_boundary_snaps_to_bar_within_tolerance_else_kept_with_reason():
    near = 49_300_000                                  # 0.7 s before bar 25 (50 s), within one beat (0.5 s)? no: 0.7 s
    parts, info = pl.split_cue_ex(0, 100_000_000, 120, 60.0, scene_cuts_us=[49_800_000])
    assert info[0]["mode"] == "bar" and parts[0][1] == 50_000_000 and info[0]["snapped_from_us"] == 49_800_000
    parts, info = pl.split_cue_ex(0, 100_000_000, 120, 60.0, scene_cuts_us=[near])
    assert info[0]["mode"] == "beat" and parts[0][1] % 500_000 == 0                  # bar too far, a beat is close
    parts, info = pl.split_cue_ex(0, 100_000_000, 120, 60.0, scene_cuts_us=[49_250_000], snap_tol_s=0.2)
    assert info[0]["mode"] == "scene_boundary" and parts[0][1] == 49_250_000 and "scene boundary kept" in info[0]["reason"]


def test_low_beat_confidence_keeps_boundary_and_records_why():
    parts, info = pl.split_cue_ex(0, 100_000_000, 120, 60.0, beat_confidence=0.1, scene_cuts_us=[49_100_000])
    assert parts[0][1] == 49_100_000 and info[0]["mode"] == "scene_boundary" and "confidence" in info[0]["reason"]
    parts, info = pl.split_cue_ex(0, 100_000_000, None, 60.0)
    assert info[0]["mode"] == "equal" and "no bpm" in info[0]["reason"]


# ------------------------------------------------------------------------------------------------ D1c continuation
def _sheet(lengths):
    from tests.video_score.test_wp05_planner import ST, sheet_of
    return sheet_of(lengths), ST


def test_planner_continues_previous_part_when_repaint_verified_else_explicit_fallback():
    sh, st = _sheet([130])
    p = pl.plan_score(sh, st, "scene_sync", capabilities=CAPS)
    s = p.segments
    assert len(s) == 3 and s[0].task == "text2music"
    for i in (1, 2):
        assert s[i].task == "repaint" and s[i].continuity["strategy"] == "continue_tail"
        assert s[i].src["part_of"] == s[i - 1].segment_id and s[i].src["tail_s"] == s[i].continuity["lead_s"]
        assert s[i].requested_duration_s >= s[i].src["tail_s"] + (s[i].end_us - s[i].start_us) / 1e6
        assert s[i - 1].continuity["join_snap"]["join_us"] == s[i].start_us
    none = pl.plan_score(sh, st, "scene_sync", capabilities=pl.Capabilities())
    assert [x.task for x in none.segments] == ["text2music"] * 3
    assert none.segments[1].continuity["strategy"] == "text2music_crossfade" and "continuation unavailable" in none.segments[1].continuity["reason"]
    off = pl.plan_score(sh, st, "scene_sync", capabilities=CAPS, allow_continue=False)
    assert off.segments[1].task == "text2music" and "not enabled" in off.segments[1].continuity["reason"]
    reg = pl.plan_regeneration(sh, st, "scene_sync", "c1", capabilities=CAPS)
    assert {x.task for x in reg.segments} == {"text2music"}                      # explicit regeneration unchanged


def test_generation_uses_continuation_and_records_explicit_fallback(env):
    pid, _, _ = make_project((100,))
    ad = gen.StubAdapter(sr=SR)
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", capabilities=CAPS)
    assert rep["status"] == "done" and [c["task"] for c in ad.calls] == ["text2music", "repaint"]
    assert Path(ad.calls[1]["src_audio"]).name.endswith("contsrc.wav") and ad.calls[1]["chunk_mask_mode"] == "explicit"
    t = store.get_take(cur_sheet(pid).cues[0].take_id)
    assert t["params"]["part_continuity"][1]["strategy"] == "continue_tail" and t["params"]["part_continuity"][1]["fallback"] is None
    assert t["params"]["join_levels"] and t["params"]["join_snap"][0]["mode"] == "bar"
    pid2, _, _ = make_project((100,))
    ad2 = gen.StubAdapter(sr=SR, fail_tasks=("repaint",))
    rep2 = gen.run_generation(pid2, adapter=ad2, takes_dir=env / "takes2", capabilities=CAPS)
    assert rep2["status"] == "done" and [c["task"] for c in ad2.calls] == ["text2music", "repaint", "text2music"]
    t2 = store.get_take(cur_sheet(pid2).cues[0].take_id)
    fb = t2["params"]["part_continuity"][1]["fallback"]
    assert fb == {"from": "repaint", "to": "text2music", "reason": "UNSUPPORTED_TASK"}


def test_build_continuation_src_is_tail_plus_silence(tmp_path):
    prev = _write_part(tmp_path / "prev.wav", tone(-20, 20))
    d = gen.build_continuation_src(prev, tmp_path / "src.wav", 5.0, 16.0, 30.0)
    y, sr = sf.read(str(d))
    assert y.shape[0] == 30 * SR and abs(rms_db(y.T, SR, 0, 5 * SR) + 20) < 0.5 and not np.any(y[6 * SR:])


# ------------------------------------------------------------------------------------------------ D3 stale lock
def _wp3():
    spec = importlib.util.spec_from_file_location("wp3_common_t", ROOT / "qa" / "evidence" / "5090" / "vid" / "wp3" / "wp3_common.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _age(path, secs):
    t = time.time() - secs
    os.utime(path, (t, t))


def test_take_lock_clears_stale_lock_with_dead_owner(tmp_path):
    w = _wp3()
    lock = tmp_path / "gpu.lock"
    lock.write_text(f"{_dead_pid()} oldjob 2026-01-01T00:00:00")
    _age(lock, 120)
    w.take_lock("new", wait_s=1, path=lock)
    assert lock.read_text().split()[0] == str(os.getpid())          # now ours; the stale one was cleared


def test_take_lock_never_removes_live_or_young_locks(tmp_path):
    w = _wp3()
    lock = tmp_path / "gpu.lock"
    lock.write_text(f"{os.getpid()} live")
    _age(lock, 3 * 3600)                                            # very old but the owner is alive: kept
    st, why, info = w.lock_status(lock)
    assert st == "held" and info.get("suspicious_age") and w.clear_stale_lock(lock)[0] is False
    lock.write_text(f"{_dead_pid()} fresh")                         # dead owner but younger than 5 s: not judged
    assert w.lock_status(lock)[0] == "young" and w.clear_stale_lock(lock)[0] is False
    lock.write_text("garbage")                                      # unreadable pid: stale only after 60 s
    _age(lock, 20)
    assert w.lock_status(lock)[0] == "young"
    _age(lock, 90)
    assert w.lock_status(lock)[0] == "stale" and w.clear_stale_lock(lock)[0] is True and not lock.exists()


def test_take_lock_waits_on_live_lock_then_times_out(tmp_path, monkeypatch):
    w = _wp3()
    lock = tmp_path / "gpu.lock"
    lock.write_text(f"{os.getpid()} live")
    _age(lock, 60)
    monkeypatch.setattr(w.time, "sleep", lambda s: None)                                   # no real 20 s waits
    with pytest.raises(SystemExit):
        w.take_lock("x", wait_s=-1, path=lock)
    assert lock.exists() and lock.read_text().startswith(str(os.getpid()))


# ------------------------------------------------------------------------------------------------ small defects
def _click_track(bpm, f0, dur=10.0, sr=48000):
    t = np.arange(int(dur * sr)) / sr
    ph = np.mod(t, 60.0 / bpm)
    return (0.8 * (ph < 0.03) * np.sin(2 * np.pi * f0 * ph) * np.exp(-ph * 120)).astype(np.float32)


@pytest.mark.parametrize("bpm,f0", [(150, 500), (240, 500), (300, 1000), (240, 1000)])
def test_click_track_is_not_speech(tmp_path, bpm, f0):
    sf.write(str(tmp_path / "c.wav"), _click_track(bpm, f0), 48000)
    a = A.analyze_audio(tmp_path / "c.wav", roots=[tmp_path])
    assert a.dialogue_regions == [] and a.speech_ratio == 0.0


def test_uneven_syllable_bursts_still_count_as_speech(tmp_path):
    sr = 48000
    rng = np.random.default_rng(3)
    t = np.arange(int(8.0 * sr)) / sr
    x = np.zeros_like(t)
    pos = 0.3
    while pos < 7.4:                                   # voiced "syllables" of uneven length, pitch and level
        d = rng.uniform(0.10, 0.30)
        f = rng.uniform(110, 220)
        m = (t >= pos) & (t < pos + d)
        env = np.sin(np.pi * (t[m] - pos) / d) ** 2
        x[m] += rng.uniform(0.2, 0.6) * env * sum(np.sin(2 * np.pi * f * k * t[m]) / k for k in range(1, 8))
        pos += d + rng.uniform(0.03, 0.12)
    x = (0.5 * x / np.abs(x).max()).astype(np.float32)
    sf.write(str(tmp_path / "s.wav"), x, sr)
    a = A.analyze_audio(tmp_path / "s.wav", roots=[tmp_path])
    assert a.dialogue_regions and a.speech_ratio > 0.5


# ------------------------------------------------------------------------------------------------ ingest: empty upload
def test_empty_upload_is_415_with_clear_message_not_400(env_api):
    from tests.video_score.test_wp08_api import B, ATT, multipart, upload
    import json as _json
    c = env_api.client
    for kw in ({"data": b""}, {"data": b"", "fn": ""}, {"data": b"", "fn": "empty.mov"}):
        r = upload(c, **kw)
        assert r.status_code == 415, (kw, r.text)
        e = r.json()["error"]
        assert e["code"] == "UNSUPPORTED_MEDIA" and "empty" in e["message"] and e["hint"]
    body, ct = multipart([("attestation", _json.dumps(ATT).encode(), None)])        # no file part at all
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ct})
    assert r.status_code == 400 and "no file part" in r.json()["error"]["message"]


# ------------------------------------------------------------------------------------------------ render plan record
def test_render_plan_records_level_match_and_scene_boundary_reason():
    from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan
    sr = 24000
    t = np.arange(12 * sr) / sr
    a = (10 ** (-24 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 220 * t)).astype(np.float64)
    b = a * 10 ** (-12 / 20)
    segs = [MusicSegment(a, sr, None, "a"), MusicSegment(b, sr, None, "b", start_s=8.0, match_level=True)]
    res = render_plan(segs, [], [], 20.0, RenderSettings(sample_rate=sr, channels=1, mode="emotional", ending="fade"))
    codes = {w["code"]: w for w in res.report.warnings}
    jl = codes["JOIN_LEVEL_MATCH"]
    assert jl["applied"] and abs(jl["gain_db"] - 12) < 0.5 and abs(jl["residual_db"]) < 0.5
    assert codes["JOIN_AT_SCENE_BOUNDARY"]["reason"]
    plain = render_plan([MusicSegment(a, sr, None, "a"), MusicSegment(b, sr, None, "b", start_s=8.0)], [], [], 20.0,
                        RenderSettings(sample_rate=sr, channels=1, mode="emotional", ending="fade"))
    assert "JOIN_LEVEL_MATCH" not in {w["code"] for w in plain.report.warnings}          # opt-in: default unchanged


# ------------------------------------------------------------------------------------------------ D4 cumulative drift
def decaying(db0, db1, secs, f=220.0):
    """Tone whose level slides linearly (in dB) from db0 to db1: a continuation part that decays."""
    n = int(secs * SR)
    t = np.arange(n) / SR
    db = np.linspace(db0, db1, n)
    return (np.sqrt(2) * 10 ** (db / 20) * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _win(y, s0, s1):
    return rms_db(y[None], SR, int(s0 * SR), int(s1 * SR))


def test_d4_decaying_parts_do_not_accumulate_drift(tmp_path):
    # real run shape: every part starts near -15 dBFS and decays ~10-12 dB by its end; 4 parts, planned 20 s + pad
    parts = [(_write_part(tmp_path / f"p{i}.wav", decaying(-15, -26, 24)), 20.0) for i in range(4)]
    y, rep = _join(tmp_path, parts)
    y0, _ = _join(tmp_path, parts, trend_levels=False)
    lv = [_win(y, k, k + 1) for k in range(int(len(y) / SR) - 2)]
    lv0 = [_win(y0, k, k + 1) for k in range(int(len(y0) / SR) - 2)]
    assert max(abs(b - a) for a, b in zip(lv[:-1], lv[1:])) < 6.0
    assert max(lv) - min(lv) < 8.0                                      # bounded range, no cumulative decay
    assert min(lv0) < min(lv) - 6 or max(abs(b - a) for a, b in zip(lv0[:-1], lv0[1:])) > 3   # old path was worse
    for r in rep:                                                        # last window of each part stays near the first part
        assert abs(r["residual_db"]) < 3.0 and r["trend"]["applied"]


def test_d4_trend_gain_never_boosts_silence_and_is_bounded():
    from app.video_score.sync.joinlevel import level_trend_gain, reference_level_db
    x = np.concatenate([tone(-15, 6), np.zeros(6 * SR, np.float32)])[None]
    g, info = level_trend_gain(x, SR, -15.0)
    assert np.all(g[9 * SR:] <= 1.0001) and info["max_gain_db"] <= 14.0
    assert np.isfinite(reference_level_db(x, SR)) and reference_level_db(np.zeros((1, 6 * SR)), SR) == float("-inf")
    g2, info2 = level_trend_gain(decaying(-15, -60, 30)[None], SR, -15.0)
    assert info2["max_gain_db"] <= 14.0 and info2["applied"]


def test_d4_continuation_src_tail_is_normalised_to_reference(tmp_path):
    prev = _write_part(tmp_path / "prev.wav", tone(-30, 20))
    d = gen.build_continuation_src(prev, tmp_path / "s.wav", 5.0, 16.0, 30.0, ref_db=-18.0)
    y, _ = sf.read(str(d), dtype="float32")
    assert abs(rms_db(y.mean(axis=1)[None], SR, 0, 5 * SR) + 18) < 0.5 and np.abs(y[6 * SR:]).max() == 0
