"""Remix / stems / remaster / loop tools (REM-007/012/016, STEM-001/006, STU-029/030): measurements on synthesized
audio (a mixture of tones and noise bursts) and the routes with the rights gate. CPU only, no model. These prove the
arithmetic and wiring; the real-app runs on real takes live in qa/evidence/5090/audit/batchU_remix."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, features, remaster, remix_metrics as rm, stems  # noqa: E402
from app.api.routes_remix import router as remix_router  # noqa: E402
from app.api.routes_stems import router as stems_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store  # noqa: E402

SR = 44100


def music(seconds=8.0, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    y = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 330 * t) + 0.02 * rng.standard_normal(len(t))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 2 * t)
    return np.vstack([y * env, y * env * 0.9]).astype(np.float32)


# ------------------------------------------------------------------ pure metrics
def test_splice_outside_is_bit_identical_and_inside_changes():
    src, out = music(6, 1), music(6, 2)
    sp = rm.splice_repaint(src, out, SR, 2.0, 4.0, fade_ms=30)
    m = rm.outside_difference(src, sp, SR, 2.0, 4.0)
    assert m["outside_bit_identical"] and m["outside_max_abs"] == 0.0
    assert m["inside_diff_db"] > -30  # the interval really changed
    # the engine take alone is NOT identical outside (what the splice repairs)
    assert not rm.outside_difference(src, out, SR, 2.0, 4.0)["outside_bit_identical"]


def test_splice_bytes_wav_and_lossy_refusal(tmp_path):
    src, out = music(5, 1), music(5, 2)
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), src.T, SR, subtype="PCM_16")
    sf.write(str(tmp_path / "o.wav"), out.T, SR, subtype="PCM_16")
    data, rep = rm.splice_repaint_bytes(ref, (tmp_path / "o.wav").read_bytes(), "wav", 1.0, 3.0)
    assert rep["applied"] and rep["outside_bit_identical"]
    same, rep2 = rm.splice_repaint_bytes(ref, b"x", "mp3", 1.0, 3.0)
    assert same == b"x" and not rep2["applied"]


def test_null_test_and_remainder_with_lag():
    mix = music(5, 3)
    voc = mix * 0.5
    rest = mix - voc
    nt = rm.null_test(mix, [voc, rest], SR)
    assert nt["residual_db"] < -90
    # a stem that is late by 25 ms is detected and compensated
    lag = int(0.025 * SR)
    late = np.pad(voc, ((0, 0), (lag, 0)))[:, : voc.shape[1]]
    rem, qc = rm.remainder(mix, late, SR)
    assert abs(qc["lag_ms"] - 25.0) < 1.0 and qc["check_sum_db"] < -90


def test_seam_metric_flags_a_hard_join():
    a, b = music(4, 1), music(4, 2) * 1.5
    smooth = music(8, 1)
    hard = np.concatenate([a, b], axis=1)
    h = rm.seam_metric(hard, SR, 4.0)
    s = rm.seam_metric(smooth, SR, 4.0)
    assert h["available"] and s["available"]
    assert h["click_ratio"] > s["click_ratio"]


def test_loop_wrap_error_drops():
    y = music(3, 5)
    y = y[:, 1000: 1000 + int(2.37 * SR)]  # an arbitrary cut: the wrap is a step
    loop, rep = rm.make_seamless_loop(y, SR, 40)
    assert rep["after_wrap_db"] < rep["before_wrap_db"]
    assert rm.loop_wrap_ratio(loop) <= 1.0


def test_remaster_presets_are_measurable_and_labelled_dsp():
    y = music(10, 4) * 0.2  # quiet source
    res = {}
    for p in ("subtle", "normal", "high"):
        out, rep = remaster.remaster(y, SR, p)
        res[p] = rep
        assert rep["kind"] == "dsp" and rep["generative"] is False
        assert abs(rep["after"]["lufs"] - remaster.PRESETS[p]["target_lufs"]) < 1.0
        assert rep["after"]["peak_dbfs"] <= -0.9
        assert abs(rep["ab_level_match_error_lu"]) <= 0.5
    assert res["high"]["after"]["lufs"] > res["normal"]["after"]["lufs"] > res["subtle"]["after"]["lufs"]
    with pytest.raises(ValueError):
        remaster.remaster(y, SR, "extreme")


# ------------------------------------------------------------------ stems config
def test_uv_env_follows_demucs_venv(monkeypatch):
    monkeypatch.setattr(stems, "DEMUCS_VENV", "")
    assert stems.uv_env() == {}
    monkeypatch.setattr(stems, "DEMUCS_VENV", ".venv-new")
    e = stems.uv_env()
    assert e["UV_PROJECT_ENVIRONMENT"].endswith(".venv-new") and e["UV_NO_SYNC"] == "1"


def test_has_demucs_honours_override(monkeypatch, tmp_path):
    monkeypatch.setattr(features, "DEMUCS_DIR", tmp_path)
    monkeypatch.setattr(features, "DEMUCS_VENV", "")
    assert not features.has_demucs()
    (tmp_path / ".venv-new").mkdir()
    monkeypatch.setattr(features, "DEMUCS_VENV", ".venv-new")
    assert features.has_demucs()


def test_quality_routing_refuses_missing_weights(monkeypatch):
    monkeypatch.setattr(features, "demucs_weights_installed", lambda m: m == "htdemucs_ft")
    assert stems.model_for("advanced") == "htdemucs_ft"
    with pytest.raises(stems.StemError, match="htdemucs_6s"):
        stems.model_for("sixstem")
    with pytest.raises(stems.StemError):
        stems.model_for("twelve")
    assert stems.model_for("quick")  # never gated: the saved Settings choice, as before


# ------------------------------------------------------------------ routes
@pytest.fixture()
def env(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23remix_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    app = FastAPI()
    for r in (tracks_router, stems_router, remix_router):
        app.include_router(r)
    register_l23(app)
    yield app, d
    if db._db is not None:
        db._db.close()


def put(d, name, y, model="ace_step", params=None):
    p = d / f"{name}.wav"
    sf.write(str(p), y.T, SR, subtype="PCM_16")
    return db.insert_track(model=model, title=name, lyrics="", seed=None, duration_ms=y.shape[1] / SR * 1000, wall_ms=None,
                           params=params or {}, audio_path=p, abc_path=None)


def test_remaster_and_loop_routes_create_tracks_with_provenance(env):
    app, d = env
    c = TestClient(app, client=("127.0.0.1", 50123))
    tid = put(d, "song", music(8, 7) * 0.3)
    r = c.post("/api/remix/remaster", json={"track_id": tid, "preset": "normal"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["report"]["kind"] == "dsp" and abs(j["report"]["ab_level_match_error_lu"]) <= 0.5
    row = db.get_track(j["id"])
    assert json.loads(row["params_json"])["l23_remaster"]["generative"] is False
    ab = c.get(j["ab_original_url"])
    assert ab.status_code == 200 and ab.headers["content-type"] == "audio/wav"
    assert c.post("/api/remix/remaster", json={"track_id": tid, "preset": "x"}).status_code == 400
    lp = c.post("/api/remix/loop", json={"track_id": tid, "start_s": 1.0, "end_s": 4.0, "crossfade_ms": 40})
    assert lp.status_code == 200, lp.text
    assert lp.json()["report"]["after_wrap_db"] < lp.json()["report"]["before_wrap_db"]
    assert lp.json()["report"]["tiled_seam"]["available"] is True and lp.json()["report"]["tiled_seam"]["click_ratio"] <= 1.0


def test_remix_routes_blocked_for_unattested_upload(env):
    app, d = env
    c = TestClient(app, client=("127.0.0.1", 50123))
    tid = put(d, "up", music(4, 1), model="upload")
    r = c.post("/api/remix/remaster", json={"track_id": tid, "preset": "subtle"})
    assert r.status_code in (403, 409) and "RIGHTS" in r.text.upper()


def test_stem_download_has_tags_name_and_rate(env):
    app, d = env
    c = TestClient(app, client=("127.0.0.1", 50123))
    tid = put(d, "My Song", music(3, 1))
    sp = d / "vocals.wav"
    sf.write(str(sp), music(3, 2).T, SR, subtype="PCM_16")
    ip = d / "instrumental.wav"
    sf.write(str(ip), music(3, 3).T, SR, subtype="PCM_16")
    db.update_track_stems(tid, {"vocals": str(sp), "instrumental": str(ip)})
    r = c.get(f"/api/tracks/{tid}/stems/instrumental?download=true")
    assert r.status_code == 200, r.text
    assert "My_Song_instrumental_44k1.wav" in r.headers["content-disposition"]
    assert r.headers["x-sample-rate"] == "44100"
    out = tmp = d / "dl.wav"
    out.write_bytes(r.content)
    with sf.SoundFile(str(out)) as f:
        assert f.samplerate == 44100 and "instrumental" in (f.title or "") and "44100" in (f.comment or "")
    assert c.get(f"/api/tracks/{tid}/stems/nonsense").status_code == 404


def test_remainder_route_sums_back_to_mix(env):
    app, d = env
    c = TestClient(app, client=("127.0.0.1", 50123))
    mix = music(4, 9)
    tid = put(d, "mix", mix)
    drums = d / "drums.wav"
    sf.write(str(drums), (mix * 0.4).T, SR, subtype="PCM_24")
    db.update_track_stems(tid, {"drums": str(drums)})
    r = c.post(f"/api/tracks/{tid}/stems/remainder?target=drums")
    assert r.status_code == 200, r.text
    assert r.json()["qc"]["check_sum_db"] < -60
    assert c.post(f"/api/tracks/{tid}/stems/remainder?target=guitar").status_code == 409
    rr = c.get(r.json()["url"])
    assert rr.status_code == 200


# ------------------------------------------------------------------ STEM-008 local transcriber
def _synth(notes, dur, sr=22050):
    y = np.zeros(int(dur * sr) + sr)
    for on, off, p, v in notes:
        f = 440 * 2 ** ((p - 69) / 12)
        n = int((off - on) * sr)
        t = np.arange(n) / sr
        env = np.exp(-t * 2.5) * np.minimum(1, t * 200)
        s = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in ((1, 1), (2, .5), (3, .3), (4, .15))) * env * v / 127
        i = int(on * sr)
        y[i:i + n] += s[:len(y) - i]
    return (y / np.abs(y).max() * 0.7).astype(np.float32)


def test_local_transcriber_f1_and_midi_roundtrip():
    from app import midi_local, music_tools

    rng = np.random.default_rng(1)
    ref, t = [], 0.0
    for _ in range(24):
        p = int(rng.choice([48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67]))
        d = float(rng.choice([.3, .4, .5]))
        ref.append((t, t + d, p, 100))
        t += d + 0.05
    est = midi_local.transcribe(_synth(ref, ref[-1][1] + 0.5), 22050)
    f = midi_local.note_f1(est, ref)
    assert f["f1"] >= 0.85  # a single clean line with known notes (synthetic ground truth, NOT real music)
    data = midi_local.write_midi(est, 120)
    s = music_tools.midi_summary(data)  # the repo's MIDI parser
    assert s["notes"] == len(est) and s["format"] == 0 and abs(s["tempo_bpm"] - 120) < 0.01
    # an independent minimal reader (this test's own): header, one track, balanced note on / off
    import struct
    assert data[:4] == b"MThd" and struct.unpack(">IHHH", data[4:14]) == (6, 0, 1, 480) and data[14:18] == b"MTrk"
    assert struct.unpack(">I", data[18:22])[0] == len(data) - 22 and data.endswith(b"\xff\x2f\x00")
    assert data.count(b"\x90") >= len(est) and midi_local.QUALITY_NOTE.startswith("Quick local")


def test_local_midi_route_labels_quality(env):
    app, d = env
    from app.api.routes_midi import router as midi_router
    app.include_router(midi_router)
    c = TestClient(app, client=("127.0.0.1", 50123))
    sr = 22050
    y = _synth([(0.0, 0.6, 57, 100), (0.7, 1.3, 60, 100), (1.4, 2.0, 64, 100)], 2.2, sr)
    p = d / "m.wav"
    sf.write(str(p), y, sr, subtype="PCM_16")
    tid = db.insert_track(model="ace_step", title="m", lyrics="", seed=None, duration_ms=2200, wall_ms=None, params={}, audio_path=p, abc_path=None)
    r = c.post(f"/api/tracks/{tid}/midi/full/local")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["local"]["engine"] == "local_dsp" and "rough" in j["local"]["quality_note"]
    assert "full" in j["urls"] and c.get(j["urls"]["full"]).headers["content-type"].startswith("audio/midi")
    st = c.get(f"/api/tracks/{tid}/midi/status").json()
    assert st["local"]["full"]["engine"] == "local_dsp"
    assert c.post(f"/api/tracks/{tid}/midi/drums/local").status_code in (404, 409)


def test_splice_extension_keeps_engine_tail():
    src, out = music(4, 1), music(6, 2)  # continue: the engine take is longer than the source
    sp = rm.splice_repaint(src, out, SR, 4.0, 6.0)
    assert sp.shape[1] == out.shape[1]
    assert np.array_equal(sp[:, : src.shape[1]], src)               # the original, untouched
    assert np.array_equal(sp[:, src.shape[1]:], out[:, src.shape[1]:])  # the extension is the engine's, no fade to silence


def test_continuation_gets_a_smooth_join_and_keeps_the_original_before_it(tmp_path):
    src = np.concatenate([music(4, 1), np.zeros((2, 2 * SR), np.float32)], axis=1)  # 4 s of music + 2 s silence (the editor's padded context)
    out = -music(6, 2)  # polarity-flipped so a hard join is a real step
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), src.T, SR, subtype="PCM_16")
    sf.write(str(tmp_path / "o.wav"), out.T, SR, subtype="PCM_16")
    data, rep = rm.splice_repaint_bytes(ref, (tmp_path / "o.wav").read_bytes(), "wav", 4.0, 6.0)
    assert rep["applied"] and rep["continuation"] and abs(rep["original_exact_until_s"] - 3.85) < 1e-6
    assert rep["outside_bit_identical"]  # everything before the 150 ms pre-fade is the original, sample for sample
    y, _ = rm.load_audio(data)
    hard = rm.splice_repaint(src, out, SR, 4.0, 6.0)
    assert rm.seam_metric(y, SR, 4.0)["click_ratio"] < rm.seam_metric(hard, SR, 4.0)["click_ratio"]
