"""REM-015 mashup: DSP correctness on real synthesized audio fixtures (tones/clicks, no model) and the rights gate
(missing / attested / revoked / expired / two voices) enforced on both inputs. No engine, no GPU."""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, mashup  # noqa: E402
from app.api.routes_mashup import router as mashup_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, rights, source_rights, store, trust  # noqa: E402

UI = {trust.UI_SESSION_HEADER: trust.session_secret()}
SR = 22050


def pulse_track(bpm: float, freq: float, seconds: float = 12.0, sr: int = SR) -> np.ndarray:
    """A pulse train at `bpm`: each beat a decaying tone burst on `freq` (+ fifth). Deterministic."""
    n = int(seconds * sr)
    y = np.zeros(n, dtype=np.float32)
    beat = int(60.0 / bpm * sr)
    t = np.arange(int(0.25 * sr)) / sr
    burst = (np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 1.5 * t)) * np.exp(-t * 14)
    burst[:40] *= np.linspace(0, 1, 40)
    for s in range(0, n - len(burst), beat):
        y[s: s + len(burst)] += burst.astype(np.float32) * 0.6
    return y


def put_track(d: Path, name: str, y: np.ndarray, model="ace_step", params=None, sr=SR) -> int:
    p = d / f"{name}.wav"
    sf.write(str(p), y, sr, subtype="PCM_16")
    return db.insert_track(model=model, title=name, lyrics="", seed=None, duration_ms=len(y) / sr * 1000, wall_ms=None,
                           params=params or {}, audio_path=p, abc_path=None)


@pytest.fixture()
def env(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23mash_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    app = FastAPI()
    app.include_router(tracks_router)
    app.include_router(mashup_router)
    register_l23(app)
    yield app, d
    if db._db is not None:
        db._db.close()


def local(app):
    return TestClient(app, client=("127.0.0.1", 50123))


def body(a, b, **kw):
    return {"a": {"track_id": a}, "b": {"track_id": b}, **kw}


def actions():
    return [e["action"] for e in store.list_audit(500)["items"]]


# ------------------------------------------------------------------------------------------ pure helpers
def test_tempo_rate_octave_folds_and_key_shift_relative():
    assert mashup.tempo_rate(120, 100) == pytest.approx(1.2)
    assert mashup.tempo_rate(120, 240) == pytest.approx(1.0)       # double-time estimate folds, not a 0.5x stretch
    assert mashup.tempo_rate(120, 60) == pytest.approx(1.0)
    assert mashup.tempo_rate(None, 100) is None
    assert mashup.key_shift_semitones("C major", "D major") == -2
    assert mashup.key_shift_semitones("C major", "A minor") == 0   # relative minor already matches
    assert mashup.key_shift_semitones("A minor", "C major") == 0
    assert mashup.key_shift_semitones("C major", "F# major") in (6, -6)
    assert mashup.key_shift_semitones("C major", None) is None


# ------------------------------------------------------------------------------------------ DSP on fixtures
def test_measured_pitch_and_tempo_shift_with_forced_analysis(env):
    _, d = env
    sr = 44100
    t = np.arange(6 * sr) / sr
    pa, pb = d / "a.wav", d / "b.wav"
    sf.write(str(pa), (0.4 * np.sin(2 * np.pi * 1000 * t)).astype("float32"), sr)
    sf.write(str(pb), (0.4 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr)
    fake = {"a": {"tempo_bpm": 120.0, "key": "C major"}, "b": {"tempo_bpm": 100.0, "key": "B minor"}}
    calls = iter([fake["a"], fake["b"]])
    out, plan = mashup.make_mashup(pa, pb, mode="layer", analyse=lambda y: next(calls))
    assert plan["tempo_rate_applied"] == pytest.approx(1.2)
    shift = plan["key_shift_applied"]
    assert shift == mashup.key_shift_semitones("C major", "B minor")
    assert out.shape[1] / 44100 == pytest.approx(6.0, abs=0.05)               # layer length = longest (A: 6 s; B 6/1.2 = 5 s)
    spec = np.abs(np.fft.rfft(out[0] * np.hanning(out.shape[1])))
    freqs = np.fft.rfftfreq(out.shape[1], 1 / 44100)
    lo = spec[(freqs > 300) & (freqs < 700)]
    peak = freqs[(freqs > 300) & (freqs < 700)][int(np.argmax(lo))]
    assert peak == pytest.approx(440 * 2 ** (shift / 12), rel=0.01)
    assert plan["peak_dbfs"] <= -0.99


def test_layer_matches_tempo_and_has_no_clipping(env):
    app, d = env
    a = put_track(d, "a120", pulse_track(120, 220))
    b = put_track(d, "b100", pulse_track(100, 247))
    r = local(app).post("/api/mashup", json=body(a, b, mode="layer"))
    assert r.status_code == 200, r.text
    prov = r.json()["provenance"]
    plan = prov["plan"]
    assert plan["a"]["tempo_bpm"] and plan["b"]["tempo_bpm"]
    row = db.get_track(r.json()["id"])
    assert row["model"] == "editor"
    y, sr = sf.read(row["audio_path"])
    assert sr == 44100 and y.ndim == 2 and y.shape[1] == 2
    assert np.max(np.abs(y)) <= 0.9 + 1e-3                 # <= -1 dBFS ceiling, no clipping
    assert abs(plan["duration_s"] - len(y) / sr) < 0.01
    # the follower B was stretched towards A's estimated tempo (rate recorded) and its duration changed accordingly
    if plan["tempo_rate_applied"]:
        assert plan["b"]["seconds"] / plan["tempo_rate_applied"] <= plan["duration_s"] + 0.05
    assert prov["ai_generated"] is False
    assert [s["rights_basis"] for s in prov["sources"]] == ["own_generated", "own_generated"]
    assert "mashup.created" in actions()


def test_crossfade_length_and_equal_power(env):
    app, d = env
    a = put_track(d, "a", pulse_track(110, 220, 8))
    b = put_track(d, "b", pulse_track(110, 220, 8))
    r = local(app).post("/api/mashup", json=body(a, b, mode="crossfade", crossfade_s=2.0, match_tempo=False, match_key=False))
    assert r.status_code == 200, r.text
    plan = r.json()["provenance"]["plan"]
    assert plan["duration_s"] == pytest.approx(8 + 8 - 2.0, abs=0.05)
    assert plan["tempo_rate_applied"] is None and plan["key_shift_applied"] is None


def test_section_selection_and_validation(env):
    app, d = env
    a = put_track(d, "a", pulse_track(100, 220, 10))
    b = put_track(d, "b", pulse_track(100, 220, 10))
    cl = local(app)
    r = cl.post("/api/mashup", json={"a": {"track_id": a, "start_s": 2, "end_s": 6}, "b": {"track_id": b, "start_s": 1, "end_s": 4},
                                     "mode": "crossfade", "crossfade_s": 1, "match_tempo": False, "match_key": False})
    assert r.status_code == 200, r.text
    assert r.json()["provenance"]["plan"]["duration_s"] == pytest.approx(4 + 3 - 1, abs=0.05)
    assert cl.post("/api/mashup", json=body(a, b, mode="bogus")).status_code == 400
    assert cl.post("/api/mashup", json=body(a, a)).status_code == 400            # same source twice
    assert cl.post("/api/mashup", json=body(a, 9999)).status_code == 404
    assert cl.post("/api/mashup", json={"a": {"track_id": a, "stem": "vocals"}, "b": {"track_id": b}}).status_code == 404  # no stems


def test_stem_source_is_used(env):
    app, d = env
    stem = d / "vocals.wav"
    sf.write(str(stem), pulse_track(100, 330, 6), SR, subtype="PCM_16")
    a = put_track(d, "a", pulse_track(100, 220, 6))
    db.get_db().execute("UPDATE tracks SET stems_json=? WHERE id=?", (json.dumps({"vocals": str(stem)}), a))
    db.get_db().commit()
    b = put_track(d, "b", pulse_track(100, 220, 6))
    r = local(app).post("/api/mashup", json={"a": {"track_id": a, "stem": "vocals"}, "b": {"track_id": b}, "match_tempo": False,
                                             "match_key": False})
    assert r.status_code == 200, r.text
    assert r.json()["provenance"]["sources"][0]["stem"] == "vocals"


# ------------------------------------------------------------------------------------------ rights (negative)
def upload(app, d, name="up") -> int:
    return put_track(d, name, pulse_track(100, 220, 6), model="upload")


def test_unattested_upload_refused_on_either_side_and_nothing_written(env):
    app, d = env
    gen = put_track(d, "gen", pulse_track(100, 220, 6))
    up = upload(app, d)
    cl = local(app)
    before = len(db.list_tracks())
    for payload in (body(up, gen), body(gen, up)):
        r = cl.post("/api/mashup", json=payload)
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert len(db.list_tracks()) == before
    assert "mashup.blocked" in actions() and "mashup.created" not in actions()
    # a bare API client (no desktop session header) cannot attest its way past the gate
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "me", "attested": True}).status_code == 403
    assert cl.post("/api/mashup", json=body(up, gen)).status_code == 403
    # after a UI attestation the same request passes and is recorded as attested
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True},
                   headers=UI).status_code == 200
    r = cl.post("/api/mashup", json=body(up, gen, match_tempo=False, match_key=False))
    assert r.status_code == 200, r.text
    assert [s["rights_basis"] for s in r.json()["provenance"]["sources"]] == ["attested", "own_generated"]


def voice_track(d, name, *, revoke=False, expired=False):
    now = datetime.now(timezone.utc)
    c = store.create_consent("Fake Person", "self", ["*"], ["*"], True,
                             (now - timedelta(hours=1)).isoformat() if expired else None)
    store.review_consent(c["id"], "approve", "fake-reviewer", now=now - timedelta(days=2))
    p = store.create_voice_profile("fake voice", "fake-owner", c["id"], "v1")
    if revoke:
        rights.revoke(c["id"])
    return put_track(d, name, pulse_track(100, 220, 6), params={"l23_voice": {"voice_profile_id": p["id"], "project_id": None}}), p["id"], c["id"]


def test_revoked_and_expired_voice_consent_refused(env):
    app, d = env
    gen = put_track(d, "gen", pulse_track(100, 220, 6))
    cl = local(app)
    ok, _, _ = voice_track(d, "okv")
    assert cl.post("/api/mashup", json=body(ok, gen, match_tempo=False, match_key=False)).status_code == 200
    rev, _, _ = voice_track(d, "revv", revoke=True)
    r = cl.post("/api/mashup", json=body(gen, rev))
    assert r.status_code in (403, 409) and r.json()["error"]["code"] == "CONSENT_REVOKED"
    exp, _, _ = voice_track(d, "expv", expired=True)
    r = cl.post("/api/mashup", json=body(exp, gen))
    assert r.json()["error"]["code"] == "CONSENT_REVOKED" and r.status_code != 200
    # consent revoked AFTER a mashup was made: the derived track inherits the voice gate, so it is no longer exportable
    ok2, _, cid = voice_track(d, "okv2")
    m = cl.post("/api/mashup", json=body(ok2, gen, match_tempo=False, match_key=False)).json()["id"]
    assert cl.get(f"/api/tracks/{m}/download").status_code == 200
    rights.revoke(cid)
    assert cl.get(f"/api/tracks/{m}/download").status_code != 200


def test_two_different_voices_refused(env):
    app, d = env
    v1, _, _ = voice_track(d, "v1")
    v2, _, _ = voice_track(d, "v2")
    r = local(app).post("/api/mashup", json=body(v1, v2))
    assert r.status_code == 409 and r.json()["error"]["code"] == "POLICY_VIOLATION"
