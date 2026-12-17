"""Style profiles from synthetic audio with known tempo/key. CPU only; every number asserted is measured from signal."""
from __future__ import annotations

import io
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

from app import db  # noqa: E402
from app.l23 import store  # noqa: E402
from app.style import analysis, profiles  # noqa: E402
from app.style.router import router  # noqa: E402

SR = 22050
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hz(semi_from_c4: float) -> float:
    return 261.6256 * 2 ** (semi_from_c4 / 12)


def chord(semis: list[float], dur: float, sr=SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for s in semis:
        for h, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)):
            y += a * np.sin(2 * np.pi * hz(s) * h * t)
    env = np.minimum(1, t * 20) * np.minimum(1, (dur - t) * 20)
    return y * env / len(semis)


def kick(sr=SR) -> np.ndarray:
    t = np.arange(int(0.12 * sr)) / sr
    return np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 40)) * t) * np.exp(-t * 25)


def song(bpm: float, chords: list[list[float]], seconds: float = 24.0, beats_per_chord: int = 4, sr=SR) -> np.ndarray:
    """Kick on every beat, hat on off-beats, chord pad following `chords`."""
    n = int(seconds * sr)
    y = np.zeros(n)
    spb = 60.0 / bpm
    k = kick(sr)
    rng = np.random.default_rng(1)
    beat = 0
    while beat * spb < seconds:
        i = int(beat * spb * sr)
        seg = k[: n - i]
        y[i:i + len(seg)] += 1.5 * seg
        h = int((beat + 0.5) * spb * sr)
        if h < n - 400:
            y[h:h + 400] += 0.2 * rng.standard_normal(400) * np.exp(-np.arange(400) / 80)
        beat += 1
    pos, ci = 0.0, 0
    cd = beats_per_chord * spb
    while pos < seconds:
        d = min(cd, seconds - pos)
        c = chord(chords[ci % len(chords)], d, sr)
        i = int(pos * sr)
        y[i:i + len(c)] += 0.6 * c[: n - i]
        pos += cd
        ci += 1
    return y.astype(np.float32) / np.max(np.abs(y))


C_MAJ = [[0, 4, 7], [5, 9, 12], [7, 11, 14], [0, 4, 7]]            # C F G C
A_MIN = [[-3, 0, 4], [2, 5, 9], [4, 8, 11], [-3, 0, 4]]            # Am Dm E Am
D_MAJ = [[2, 6, 9], [7, 11, 14], [9, 13, 16], [2, 6, 9]]           # D G A D


def wav_bytes(y: np.ndarray, sr=SR) -> bytes:
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


@pytest.fixture()
def env(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="stylet_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app), Path(tmp)
    if db._db is not None:
        db._db.close()


ATT = {"rights_holder": "Test Owner", "basis": "own_recording", "confirmed": True}


def post_ref(c, y, name="ref", att=ATT, **extra):
    return c.post("/api/style/profiles/from-reference", files={"audio": ("ref.wav", wav_bytes(y), "audio/wav")},
                  data={"name": name, "attestation": json.dumps(att), **{k: str(v) for k, v in extra.items()}})


# ------------------------------------------------------------ analysis recovers known values
@pytest.mark.parametrize("bpm,chords,tonic,mode", [(120, C_MAJ, "C", "major"), (90, A_MIN, "A", "minor"), (100, D_MAJ, "D", "major")])
def test_analysis_recovers_tempo_and_key(bpm, chords, tonic, mode):
    a = analysis.analyze(song(bpm, chords), SR)
    assert abs(a["tempo"]["bpm"] - bpm) <= 2.5, a["tempo"]
    assert a["key"]["tonic"] == tonic and a["key"]["mode"] == mode, a["key"]
    assert 23 <= a["duration_sec"] <= 25


def test_analysis_descriptors_distinguish_dark_and_bright():
    sr = SR
    t = np.arange(24 * sr) / sr
    dark = (chord([-24, -17], 24) + 0.01 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    bright = song(120, C_MAJ)
    ad, ab = analysis.analyze(dark, sr), analysis.analyze(bright, sr)
    assert ad["spectral"]["centroid_hz"] < ab["spectral"]["centroid_hz"]
    assert ad["spectral"]["band_energy"]["low"] > ab["spectral"]["band_energy"]["low"]
    assert ab["rhythm"]["onsets_per_sec"] > ad["rhythm"]["onsets_per_sec"]  # kick+hat pulse vs a held pad


def test_structure_finds_section_change():
    a_part = song(120, C_MAJ, 30)
    b_part = (chord([-12, -5, 0, 4, 7, 11], 30) * 0.8).astype(np.float32)  # drumless pad breakdown
    y = np.concatenate([a_part, b_part, a_part]).astype(np.float32)
    s = analysis.analyze(y, SR)["structure"]
    assert s["sections"] >= 2
    assert any(abs(b - 30) < 4 for b in s["boundaries_sec"]) and any(abs(b - 60) < 4 for b in s["boundaries_sec"]), s


def test_rejects_silent_and_short():
    with pytest.raises(analysis.AnalysisError):
        analysis.analyze(np.zeros(SR * 10, dtype=np.float32), SR)
    with pytest.raises(analysis.AnalysisError):
        analysis.analyze(song(120, C_MAJ, 1.0), SR)


# ------------------------------------------------------------ REF-007 profile from a rights-attested reference
def test_profile_from_reference_keeps_only_abstract_traits(env):
    c, tmp = env
    y = song(120, C_MAJ)
    r = post_ref(c, y)
    assert r.status_code == 201, r.text
    p = r.json()["profile"]
    assert abs(p["traits"]["bpm"] - 120) <= 2.5 and p["traits"]["key"] == "C major"
    assert p["contains_audio"] is False and p["voice_identity"] is False and p["revision"] == 1
    assert p["audit_id"] is not None  # recorded in the L23 audit chain
    raw = (tmp / "style_profiles" / f"{p['id']}.json").read_bytes()
    assert len(raw) < 12000  # no sample or spectrogram payload
    def floats(o):
        if isinstance(o, list):
            return len(o) if all(isinstance(x, float) for x in o) and len(o) > 40 else sum(floats(x) for x in o)
        if isinstance(o, dict):
            return sum(floats(v) for v in o.values())
        return 0
    assert floats(json.loads(raw)) == 0
    assert not list((tmp).rglob("*.wav")) and not list((tmp / "style_profiles").glob("*.bin"))
    assert p["source_sha256"] == __import__("hashlib").sha256(wav_bytes(y)).hexdigest()


@pytest.mark.parametrize("att", [None, {}, {"rights_holder": "x", "basis": "own_recording", "confirmed": False},
                                 {"rights_holder": "", "basis": "own_recording", "confirmed": True},
                                 {"rights_holder": "x", "basis": "found_it_online", "confirmed": True},
                                 {"rights_holder": "x", "basis": "licensed", "confirmed": True}])
def test_reference_without_valid_attestation_is_refused(env, att):
    c, tmp = env
    r = c.post("/api/style/profiles/from-reference", files={"audio": ("r.wav", wav_bytes(song(120, C_MAJ)), "audio/wav")},
               data={"name": "n", "attestation": json.dumps(att)})
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert c.get("/api/style/profiles").json()["items"] == []


def test_malformed_audio_rejected_after_rights_ok(env):
    c, _ = env
    r = c.post("/api/style/profiles/from-reference", files={"audio": ("r.wav", b"not audio" * 100, "audio/wav")},
               data={"name": "n", "attestation": json.dumps(ATT)})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_AUDIO"


def test_list_get_revise_restore_delete(env):
    c, _ = env
    pid = post_ref(c, song(100, D_MAJ), name="mine").json()["profile"]["id"]
    assert [i["id"] for i in c.get("/api/style/profiles").json()["items"]] == [pid]
    r = c.patch(f"/api/style/profiles/{pid}", json={"traits": {"bpm": 90, "descriptors": ["warm pads"]}, "note": "slower"})
    p = r.json()["profile"]
    assert p["revision"] == 2 and p["traits"]["bpm"] == 90 and len(p["revisions"]) == 2
    r = c.patch(f"/api/style/profiles/{pid}", json={"restore_revision": 1})
    p = r.json()["profile"]
    assert p["revision"] == 3 and abs(p["traits"]["bpm"] - 100) <= 2.5
    assert c.delete(f"/api/style/profiles/{pid}").status_code == 200
    assert c.get(f"/api/style/profiles/{pid}").status_code == 404
    assert c.get("/api/style/profiles").json()["items"] == []
    assert c.get("/api/style/profiles/..%2Fetc").status_code in (400, 404)


def test_profile_recreated_from_broad_traits(env):
    c, _ = env
    src = post_ref(c, song(120, C_MAJ)).json()["profile"]
    t = {k: src["traits"][k] for k in ("bpm", "key", "descriptors", "density", "brightness")}
    p = c.post("/api/style/profiles/from-traits", json={"name": "recreated", "traits": t}).json()["profile"]
    assert p["kind"] == "traits" and p["traits"]["bpm"] == src["traits"]["bpm"] and p["traits"]["key"] == "C major"
    assert p["attestation"] is None and p["reference_audio_allowed"] is False
    assert c.post("/api/style/profiles/from-traits", json={"name": "bad", "traits": {"bpm": 999}}).status_code == 400


# ------------------------------------------------------------ prompt/conditioning
def test_conditioning_single_profile_and_reference_rules(env):
    c, _ = env
    y = song(120, C_MAJ)
    p = post_ref(c, y).json()["profile"]
    r = c.post("/api/style/conditioning", json={"profiles": [{"id": p["id"]}], "caption": "lofi night drive"}).json()["conditioning"]
    assert abs(r["bpm"] - 120) <= 2.5 and r["keyscale"] == "C Major" and r["caption"].startswith("lofi night drive")
    assert r["frozen_profiles"] == [{"profile_id": p["id"], "revision": 1, "weight": 1.0, "name": "ref"}]
    assert r["voice_profile_id"] is None and r["contains_audio"] is False
    assert r["reference_audio"]["allowed"] is True and r["reference_audio"]["source_sha256"] == p["source_sha256"]
    ok = c.post(f"/api/style/profiles/{p['id']}/verify-reference", files={"audio": ("r.wav", wav_bytes(y), "audio/wav")}).json()
    assert ok["matches"] is True
    other = c.post(f"/api/style/profiles/{p['id']}/verify-reference", files={"audio": ("r.wav", wav_bytes(song(90, A_MIN)), "audio/wav")}).json()
    assert other["matches"] is False
    t = c.post("/api/style/profiles/from-traits", json={"name": "t", "traits": {"bpm": 100}}).json()["profile"]
    r2 = c.post("/api/style/conditioning", json={"profiles": [{"id": t["id"]}]}).json()["conditioning"]
    assert r2["reference_audio"]["allowed"] is False and r2["reference_audio"]["source_sha256"] is None
    r3 = c.post("/api/style/conditioning", json={"profiles": [{"id": p["id"]}, {"id": t["id"]}]}).json()["conditioning"]
    assert r3["reference_audio"]["allowed"] is False  # a blend never forwards reference audio


def test_blend_weights_normalized_and_frozen(env):
    c, _ = env
    a = c.post("/api/style/profiles/from-traits", json={"name": "a", "traits": {"bpm": 100, "key": "C major", "descriptors": ["warm pads"]}}).json()["profile"]
    b = c.post("/api/style/profiles/from-traits", json={"name": "b", "traits": {"bpm": 120, "key": "A minor", "descriptors": ["punchy drums"]}}).json()["profile"]
    r = c.post("/api/style/conditioning", json={"profiles": [{"id": a["id"], "weight": 3}, {"id": b["id"], "weight": 1}]}).json()["conditioning"]
    assert [f["weight"] for f in r["frozen_profiles"]] == [0.75, 0.25]
    assert abs(r["bpm"] - 105.0) < 0.01 and r["keyscale"] == "C Major"
    assert r["caption"].index("warm pads") < r["caption"].index("punchy drums") and any("key" in w for w in r["warnings"])
    c.patch(f"/api/style/profiles/{a['id']}", json={"traits": {"bpm": 60}})
    assert r["frozen_profiles"][0]["revision"] == 1  # the job's snapshot does not move
    r2 = c.post("/api/style/conditioning", json={"profiles": [{"id": a["id"], "weight": 3}, {"id": b["id"], "weight": 1}]}).json()["conditioning"]
    assert r2["frozen_profiles"][0]["revision"] == 2 and r2["frozen_hash"] != r["frozen_hash"]
    for bad in ([], [{"id": a["id"], "weight": 0}], [{"id": a["id"], "weight": -1}]):
        assert c.post("/api/style/conditioning", json={"profiles": bad}).status_code == 400


# ------------------------------------------------------------ REF-008 named artist guard
def test_named_artist_rewritten_to_traits_needs_approval(env):
    c, _ = env
    r = c.post("/api/style/artist-descriptor", json={"text": "a track in the style of Daft Punk with a clone of their voice"}).json()
    assert r["input_has_named_artist"] and r["voice_clone_request"] and r["approved"] is False and r["identity_clone"] is False
    prop = r["proposals"][0]
    assert prop["name_removed"] == "daft punk" and "four-on-the-floor kick" in prop["traits"]["descriptors"]
    assert "daft punk" not in r["cleaned_text"].lower()
    denied = c.post("/api/style/artist-descriptor/approve", json={"name": "retro dance", "traits": prop["traits"], "approved": False})
    assert denied.status_code == 403
    ok = c.post("/api/style/artist-descriptor/approve", json={"name": "retro dance", "traits": prop["traits"], "approved": True})
    assert ok.status_code == 201 and ok.json()["profile"]["kind"] == "artist_descriptor"


def test_unknown_artist_name_is_stripped_everywhere(env):
    c, _ = env
    r = c.post("/api/style/artist-descriptor", json={"text": "sounds like Zed Quimby, dreamy"}).json()
    assert r["input_has_named_artist"] and "Quimby" not in r["cleaned_text"] and r["proposals"][0]["known"] is False
    t = c.post("/api/style/from-traits", json={})  # not a route
    assert t.status_code in (404, 405)
    p = c.post("/api/style/profiles/from-traits", json={"name": "Metallica", "traits": {"descriptors": ["thrash like Metallica", "fast"]}})
    assert p.status_code == 400  # a profile cannot be named after an artist
    p = c.post("/api/style/profiles/from-traits", json={"name": "heavy", "traits": {"descriptors": ["thrash like Metallica", "fast"]}}).json()["profile"]
    cond = c.post("/api/style/conditioning", json={"profiles": [{"id": p["id"]}], "caption": "in the style of Taylor Swift, bright"}).json()["conditioning"]
    assert "metallica" not in cond["caption"].lower() and "taylor" not in cond["caption"].lower() and "bright" in cond["caption"]


# ------------------------------------------------------------ REF-002 record upload API (UI is the recording agent's)
def test_recording_upload_api_and_profile_from_recording_with_trim(env):
    c, tmp = env
    y = np.concatenate([song(120, C_MAJ, 20), song(90, A_MIN, 20)])
    up = c.post("/api/style/recordings", files={"audio": ("take.wav", wav_bytes(y), "audio/wav")}, data={"source": "mic"})
    assert up.status_code == 201, up.text
    rec = up.json()["recording"]
    assert abs(rec["duration_sec"] - 40) < 0.1 and rec["source"] == "mic" and len(rec["sha256"]) == 64
    assert [i["id"] for i in c.get("/api/style/recordings").json()["items"]] == [rec["id"]]
    no_att = c.post("/api/style/profiles/from-recording", json={"recording_id": rec["id"], "name": "x", "attestation": {"confirmed": False}})
    assert no_att.status_code == 403
    p = c.post("/api/style/profiles/from-recording", json={"recording_id": rec["id"], "name": "second half", "attestation": ATT,
                                                         "start_sec": 20.5, "end_sec": 40}).json()["profile"]
    assert abs(p["traits"]["bpm"] - 90) <= 2.5 and p["traits"]["key"] == "A minor"
    assert c.delete(f"/api/style/recordings/{rec['id']}").status_code == 200
    assert c.get("/api/style/recordings").json()["items"] == []


def test_recording_upload_rejects_silent_short_and_garbage(env):
    c, _ = env
    for data in (wav_bytes(np.zeros(SR * 5, dtype=np.float32)), wav_bytes(song(120, C_MAJ, 1.0)), b"garbage" * 50):
        r = c.post("/api/style/recordings", files={"audio": ("t.wav", data, "audio/wav")}, data={"source": "mic"})
        assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_AUDIO"
    r = c.post("/api/style/recordings", files={"audio": ("t.wav", wav_bytes(song(120, C_MAJ, 5)), "audio/wav")}, data={"source": "shell"})
    assert r.status_code == 400
