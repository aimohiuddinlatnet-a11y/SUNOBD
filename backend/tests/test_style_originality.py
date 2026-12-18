"""REF-011 originality review + REF-006 tags + REF-008/009 end-to-end rules. CPU only, synthetic audio with known relations."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.l23 import store, trust  # noqa: E402
from app.style import analysis, similarity  # noqa: E402
from app.style.router import router  # noqa: E402
from tests.test_style_profiles import A_MIN, C_MAJ, D_MAJ, SR, song  # noqa: E402


def melody(seed: int, seconds: float = 20.0, sr=SR) -> np.ndarray:
    """A random pentatonic melody with a random rhythm (so different seeds are different compositions)."""
    rng = np.random.default_rng(seed)
    scale = np.array([0, 2, 4, 7, 9])
    y = np.zeros(int(seconds * sr), dtype=np.float64)
    t, pos = None, 0.0
    while pos < seconds - 0.5:
        d = float(rng.choice([0.25, 0.5, 0.5, 1.0]))
        n = float(scale[rng.integers(0, 5)] + 12 * rng.integers(-1, 2))
        k = int(d * sr)
        tt = np.arange(k) / sr
        f = 261.6256 * 2 ** (n / 12)
        tone = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * 2 * f * tt)) * np.exp(-tt * 4)
        i = int(pos * sr)
        y[i:i + k] += tone[: len(y) - i]
        pos += d
    return (y / np.max(np.abs(y))).astype(np.float32)


@pytest.fixture()
def env(monkeypatch):
    tmp = Path(tempfile.mkdtemp(prefix="origt_"))
    monkeypatch.setattr(db, "DB_PATH", tmp / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", tmp)
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    app = FastAPI()
    app.include_router(router)
    from app.l23.errors import L23Error
    from fastapi.responses import JSONResponse

    @app.exception_handler(L23Error)
    async def _h(request, exc):  # same mapping as app.main: rights refusals are HTTP 403
        return JSONResponse(status_code=403, content={"error": {"code": exc.code.value, "message": exc.message}})
    c = TestClient(app, headers={"X-L23-UI-Session": trust.session_secret()})

    def add(y, name, model="ace_step") -> int:
        p = tmp / f"{name}.wav"
        sf.write(str(p), y, SR)
        return db.insert_track(model=model, title=name, lyrics="", seed=1, duration_ms=len(y) / SR * 1000, wall_ms=1.0,
                               params={}, audio_path=p, abc_path=None)
    yield c, add
    if db._db is not None:
        db._db.close()


def test_near_copy_flagged_unrelated_not(env):
    c, add = env
    a = melody(1)
    ids = {"orig": add(a, "orig"), "copy": add(0.6 * a + 0.01 * np.random.default_rng(0).standard_normal(a.size).astype(np.float32), "copy"),
           "other": add(melody(2), "other"), "crop": add(a[int(4 * SR):int(16 * SR)], "crop")}
    r = c.post("/api/style/originality/check", json={"track_id": ids["copy"], "against_track_ids": [ids["orig"]]}).json()["review"]
    assert r["flagged"] and r["top_score"] >= 0.85
    r2 = c.post("/api/style/originality/check", json={"track_id": ids["other"], "against_track_ids": [ids["orig"]]}).json()["review"]
    assert not r2["flagged"] and r2["top_score"] < 0.5, r2
    r3 = c.post("/api/style/originality/check", json={"track_id": ids["crop"], "against_track_ids": [ids["orig"]]}).json()["review"]
    assert r3["flagged"] and abs(r3["results"][0]["offset_sec"] - 4.0) < 0.5   # a cut-out section is found at its offset


def test_transposed_copy_flagged_with_semitones(env):
    import librosa
    c, add = env
    a = melody(3)
    up = librosa.effects.pitch_shift(a, sr=SR, n_steps=3)
    ia, ib = add(a, "a"), add(up, "up3")
    r = c.post("/api/style/originality/check", json={"track_id": ia, "against_track_ids": [ib]}).json()["review"]
    assert r["flagged"] and r["results"][0]["transpose_semitones"] == 3


def test_library_scan_ranks_and_decision_persists(env):
    c, add = env
    a = melody(4)
    cand = add(a * 0.8, "cand")
    add(melody(5), "x1"); add(melody(6), "x2"); same = add(a, "src")
    rv = c.post("/api/style/originality/check", json={"track_id": cand, "library": True}).json()["review"]
    assert rv["results"][0]["track_id"] == same and rv["flagged"] and rv["decision"] == "pending"
    assert all(not x["flagged"] for x in rv["results"][1:])
    d = c.post(f"/api/style/originality/reviews/{rv['id']}/decision", json={"decision": "regenerate", "note": "too close"}).json()["review"]
    assert d["decision"] == "regenerate" and d["decided_at"]
    again = c.get(f"/api/style/originality/reviews/{rv['id']}").json()["review"]       # survives a re-read from disk
    assert again["decision"] == "regenerate" and again["decision_note"] == "too close"
    assert c.get("/api/style/originality/reviews", params={"track_id": cand}).json()["items"][0]["id"] == rv["id"]
    assert c.post(f"/api/style/originality/reviews/{rv['id']}/decision", json={"decision": "maybe"}).status_code == 400


def test_threshold_configurable(env):
    c, add = env
    a, b = melody(7), melody(8)
    ia, ib = add(a, "a"), add(b, "b")
    base = c.post("/api/style/originality/check", json={"track_id": ia, "against_track_ids": [ib]}).json()["review"]
    low = max(0.05, round(base["top_score"] - 0.05, 3))
    assert c.put("/api/style/originality/config", json={"threshold": low}).json()["threshold"] == low
    assert c.post("/api/style/originality/check", json={"track_id": ia, "against_track_ids": [ib]}).json()["review"]["flagged"]
    assert c.put("/api/style/originality/config", json={"threshold": 2}).status_code == 400


def test_unattested_upload_refused_as_reference(env):
    c, add = env
    cand = add(melody(9), "gen")
    up = add(melody(9), "uploaded", model="upload")
    r = c.post("/api/style/originality/check", json={"track_id": cand, "against_track_ids": [up]})
    assert r.status_code == 403
    # library scan skips it rather than reading it
    lib = c.post("/api/style/originality/check", json={"track_id": cand, "library": True})
    assert lib.status_code == 400  # nothing else readable


def test_tags_and_track_analysis_endpoint(env):
    c, add = env
    tid = add(song(120, C_MAJ), "song")
    j = c.get(f"/api/style/tracks/{tid}/analysis").json()
    assert abs(j["analysis"]["tempo"]["bpm"] - 120) <= 2.5 and j["analysis"]["key"]["tonic"] == "C"
    assert 0 < j["analysis"]["tempo"]["confidence"] <= 1 and 0 < j["analysis"]["key"]["confidence"] <= 1
    assert "drums / percussion (steady pulse)" in j["tags"]["instruments"] and j["tags"]["estimated"] is True
    assert "bright / open" in j["tags"]["mood"]
    minor = c.get(f"/api/style/tracks/{add(song(90, A_MIN), 'minor')}/analysis").json()
    assert "dark / introspective" in minor["tags"]["mood"]
    assert c.get("/api/style/tracks/9999/analysis").status_code == 404


def test_blend_weights_3_1_1_frozen_and_old_job_unchanged(env):
    c, _ = env
    ids = [c.post("/api/style/profiles/from-traits", json={"name": n, "traits": {"bpm": b, "descriptors": [n + " groove"]}}).json()["profile"]["id"]
           for n, b in (("a", 100), ("b", 104), ("c", 98))]
    r = c.post("/api/style/conditioning", json={"profiles": [{"id": ids[0], "weight": 3}, {"id": ids[1], "weight": 1}, {"id": ids[2], "weight": 1}]}).json()["conditioning"]
    assert [round(f["weight"], 3) for f in r["frozen_profiles"]] == [0.6, 0.2, 0.2] and r["frozen_profiles"][0]["revision"] == 1
    c.patch(f"/api/style/profiles/{ids[0]}", json={"traits": {"bpm": 150, "descriptors": ["changed"]}})
    assert r["frozen_profiles"][0]["revision"] == 1                      # the recorded job object is a value, not a live link
    r2 = c.post("/api/style/conditioning", json={"profiles": [{"id": ids[0], "weight": 1}]}).json()["conditioning"]
    assert r2["frozen_profiles"][0]["revision"] == 2


def test_artist_descriptor_requires_approval_and_never_clones(env):
    c, _ = env
    d = c.post("/api/style/artist-descriptor", json={"text": "a song in the style of Billie Eilish, clone her voice"}).json()
    assert d["input_has_named_artist"] and d["voice_clone_request"] and d["identity_clone"] is False and d["approved"] is False
    assert "billie" not in d["cleaned_text"].lower()
    assert c.post("/api/style/artist-descriptor/approve", json={"name": "x", "traits": d["proposals"][0]["traits"]}).status_code == 403
    ok = c.post("/api/style/artist-descriptor/approve", json={"name": "dark pop", "traits": d["proposals"][0]["traits"], "approved": True})
    assert ok.status_code == 201 and ok.json()["profile"]["voice_identity"] in (None, False) and "billie" not in str(ok.json()).lower()


def test_playlist_three_tracks_to_blend(env):
    c, add = env
    ids = [add(song(b, ch), n) for b, ch, n in ((120, C_MAJ, "t1"), (90, A_MIN, "t2"), (100, D_MAJ, "t3"))]
    pids = [c.post("/api/style/profiles/from-track", json={"track_id": t, "name": f"trk{i}"}).json()["profile"] for i, t in enumerate(ids)]
    assert [p["kind"] for p in pids] == ["track"] * 3 and all(p["contains_audio"] is False and not p["reference_audio_allowed"] for p in pids)
    cond = c.post("/api/style/conditioning", json={"profiles": [{"id": p["id"], "weight": 1} for p in pids]}).json()["conditioning"]
    assert len(cond["frozen_profiles"]) == 3 and cond["caption"]
    up = add(song(100, C_MAJ), "u", model="upload")
    assert c.post("/api/style/profiles/from-track", json={"track_id": up, "name": "u"}).status_code == 403


def test_gate_probe(env):
    c, add = env
    g, up = add(melody(1), "g"), add(melody(1), "u", model="upload")
    ok = c.get(f"/api/style/tracks/{g}/gate")
    assert ok.status_code == 200 and ok.json()["basis"] == "own_generated"
    assert c.get(f"/api/style/tracks/{up}/gate").status_code == 403


def test_m4a_upload_records_duration(tmp_path):
    """REF-001: an M4A is decoded by ffmpeg and its duration recorded (needs an ffmpeg with an AAC encoder)."""
    import shutil
    import subprocess
    from app import audiocheck
    from app.api.routes_yue2_upload import get_ffmpeg_bin
    ff = get_ffmpeg_bin() or shutil.which("ffmpeg")
    if not ff:
        pytest.skip("no ffmpeg")
    wav = tmp_path / "a.wav"
    sf.write(str(wav), melody(1, 4.0), SR)
    m4a = tmp_path / "a.m4a"
    r = subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", str(m4a)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("ffmpeg has no AAC encoder")
    facts = audiocheck.validate_file(m4a, "m4a")
    assert abs(facts["duration_s"] - 4.0) < 0.2 and len(facts["sha256"]) == 64
