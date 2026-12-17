"""Library search (tags, paging), tempo/key estimates and MIDI summaries (app/music_tools.py, routes_music_tools.py).

Runs under pytest with its own empty database and files folder (as test_library_trash_tags.py). The audio is
SYNTHETIC (clicks and sine chords): it checks the DSP estimate code, not any AI model. No GPU, no network.
"""
from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-music-tools-test-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
os.environ["ACE_STEP_OFFLOAD_DIT"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# numba caches compiled librosa kernels; a private cache keeps this run away from any other process's cache files.
os.environ.setdefault("NUMBA_CACHE_DIR", str(_TMP / "numba"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, music_tools  # noqa: E402
from app.api import routes_music_tools  # noqa: E402
from app.api.routes_music_tools import router as music_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.track_store import store_track  # noqa: E402

SR = 22050


@pytest.fixture()
def client(tmp_path, monkeypatch):
    if db._db is not None:
        db._db.close()
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(db, "FILES_DIR", tmp_path / "files")
    routes_music_tools._analysis_cache.clear()  # track ids restart in every test database
    app = FastAPI()
    app.include_router(tracks_router)
    app.include_router(music_router)
    with TestClient(app) as c:
        yield c
    if db._db is not None:
        db._db.close()


def wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y.astype("float32"), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_track(title="t", model="ace_step", lyrics="", audio=b"RIFF fake wav", tags=()) -> int:
    tid = store_track(model=model, title=title, lyrics=lyrics, seed=None, duration_ms=1000.0, wall_ms=None,
                      params={}, audio=audio, ext="wav", abc=None)["id"]
    if tags:
        db.set_track_tags(tid, list(tags))
    return tid


def click_track(bpm: float, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    y = np.zeros(n, dtype="float64")
    t = np.arange(int(0.06 * SR)) / SR
    click = np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 80)
    step = int(round(SR * 60.0 / bpm))
    for start in range(0, n - len(click), step):
        y[start:start + len(click)] += click
    return y * 0.8


def chord_progression(seconds_per_chord: float = 2.0) -> np.ndarray:
    chords = [(261.63, 329.63, 392.0), (349.23, 440.0, 523.25), (392.0, 493.88, 587.33), (261.63, 329.63, 392.0)]
    parts = []
    for freqs in chords:
        t = np.arange(int(seconds_per_chord * SR)) / SR
        env = np.minimum(1.0, t * 20) * np.minimum(1.0, (seconds_per_chord - t) * 20)
        parts.append(sum(np.sin(2 * np.pi * f * t) for f in freqs) * env / 3)
    return np.concatenate(parts) * 0.6


# ---------------------------------------------------------------- search (unit)

def test_search_terms_match_every_word_across_fields():
    rows = [
        {"id": 1, "title": "Night Jazz", "model": "ace_step", "lyrics": "", "tags": ["smoky", "bass"]},
        {"id": 2, "title": "Morning", "model": "yue2", "lyrics": "a jazz line", "tags": []},
        {"id": 3, "title": "Rock", "model": "ace_step", "lyrics": "", "tags": ["jazz"]},
    ]
    assert [r["id"] for r in music_tools.search_tracks(rows, "JAZZ")] == [1, 2, 3]
    assert [r["id"] for r in music_tools.search_tracks(rows, "jazz smoky")] == [1]
    assert [r["id"] for r in music_tools.search_tracks(rows, "  ")] == [1, 2, 3]
    assert music_tools.search_tracks(rows, "nothing-here") == []
    assert [r["id"] for r in music_tools.search_tracks(rows, "yue2 morning")] == [2]


def test_page_slices_and_reports_next_offset():
    assert music_tools.page(list(range(5)), 0, 2) == ([0, 1], 2)
    assert music_tools.page(list(range(5)), 4, 2) == ([4], None)
    assert music_tools.page(list(range(5)), 9, 2) == ([], None)


# ---------------------------------------------------------------- search (route)

def test_search_route_matches_tags_and_pages(client):
    a = make_track("Alpha", tags=["jazz"])
    b = make_track("Beta", lyrics="a jazz verse")
    c = make_track("Gamma")
    d = make_track("Delta", tags=["jazz", "slow"])
    r = client.get("/api/library/search", params={"q": "jazz", "limit": 2}).json()
    assert r["total"] == 3 and len(r["data"]) == 2 and r["next_offset"] == 2
    assert [t["id"] for t in r["data"]] == [d, b]  # newest first (ids descending)
    tail = client.get("/api/library/search", params={"q": "jazz", "limit": 2, "offset": 2}).json()
    assert [t["id"] for t in tail["data"]] == [a] and tail["next_offset"] is None
    everything = client.get("/api/library/search").json()
    assert everything["total"] == 4 and {t["id"] for t in everything["data"]} == {a, b, c, d}
    assert all("tags" in t and "audio_path" not in t for t in everything["data"]), "no file path in the answer"


def test_search_route_validates_paging_and_skips_trash(client):
    keep = make_track("keep", tags=["x"])
    gone = make_track("gone", tags=["x"])
    assert client.delete(f"/api/tracks/{gone}").status_code == 200
    r = client.get("/api/library/search", params={"q": "x"}).json()
    assert [t["id"] for t in r["data"]] == [keep]
    assert client.get("/api/library/search", params={"limit": 0}).status_code == 422
    assert client.get("/api/library/search", params={"limit": 201}).status_code == 422
    assert client.get("/api/library/search", params={"offset": -1}).status_code == 422


# ---------------------------------------------------------------- tempo and key

def test_tempo_and_key_of_synthetic_material(tmp_path):
    click = tmp_path / "clicks.wav"
    sf.write(str(click), click_track(120, 12), SR)
    t = music_tools.estimate_tempo_key(click)
    assert t["tempo_bpm"] is not None and abs(t["tempo_bpm"] - 120) <= 3, t
    chords = tmp_path / "chords.wav"
    sf.write(str(chords), chord_progression(), SR)
    k = music_tools.estimate_tempo_key(chords)
    assert k["key"] == "C major", k
    assert k["method"]["key"].startswith("Krumhansl") and "DSP estimate" in k["method"]["tempo"]


def test_undecodable_audio_is_a_typed_error(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF fake wav")
    with pytest.raises(music_tools.MusicToolError):
        music_tools.estimate_tempo_key(bad)


def test_analysis_route_caches_and_refuses_bad_audio(client):
    good = make_track("clicks", audio=wav_bytes(click_track(100, 10)))
    r1 = client.get(f"/api/library/tracks/{good}/analysis").json()
    assert r1["track_id"] == good and r1["cached"] is False and abs(r1["tempo_bpm"] - 100) <= 3, r1
    r2 = client.get(f"/api/library/tracks/{good}/analysis").json()
    assert r2["cached"] is True and r2["tempo_bpm"] == r1["tempo_bpm"]
    assert "audio_path" not in r1 and "path" not in str(r1).lower()
    bad = make_track("fake")  # its stored audio is not a real WAV
    assert client.get(f"/api/library/tracks/{bad}/analysis").status_code == 422
    assert client.get("/api/library/tracks/999999/analysis").status_code == 404


# ---------------------------------------------------------------- MIDI summary

def vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.insert(0, (n & 0x7F) | 0x80)
        n >>= 7
    return bytes(out)


def smf(tracks: list[bytes], division: int = 480, fmt: int = 1) -> bytes:
    head = b"MThd" + struct.pack(">I", 6) + struct.pack(">HHH", fmt, len(tracks), division)
    return head + b"".join(b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks)


def event(delta: int, payload: bytes) -> bytes:
    return vlq(delta) + payload


END = event(0, b"\xff\x2f\x00")


def test_midi_summary_counts_notes_tempo_and_duration():
    tempo_track = event(0, b"\xff\x51\x03" + (500000).to_bytes(3, "big")) + event(0, b"\xff\x58\x04\x03\x02\x18\x08") + END
    # running status: note-on C4 (60) and E4 (64), note-off via velocity 0, one note-on without a note-off
    notes = (event(0, b"\x90\x3c\x64") + event(480, b"\x40\x00") + event(0, b"\x44\x64") + event(480, b"\x44\x00")
             + event(0, b"\xf0\x02\x7f\xf7") + event(0, b"\x90\x48\x50") + event(960, b"\x80\x48\x00") + END)
    data = smf([tempo_track, notes], division=480)
    s = music_tools.midi_summary(data)
    assert s["format"] == 1 and s["track_chunks"] == 2 and s["ticks_per_quarter"] == 480
    assert s["notes"] == 3 and s["pitch_min"] == 60 and s["pitch_max"] == 72
    assert s["tempo_bpm"] == 120.0 and s["time_signature"] == "3/4" and s["channels"] == [1]
    # last event at tick 1920 + ... : 480+480+960 = 1920 ticks at 120 BPM (0.5 s per beat) = 2.0 s
    assert s["duration_s"] == pytest.approx(2.0, abs=1e-3)


def test_midi_summary_tempo_change_and_no_notes():
    t = (event(0, b"\xff\x51\x03" + (1000000).to_bytes(3, "big")) + event(480, b"\xff\x51\x03" + (500000).to_bytes(3, "big"))
         + END)
    s = music_tools.midi_summary(smf([t], division=480, fmt=0))
    assert s["notes"] == 0 and s["pitch_min"] is None and s["tempo_bpm"] == 60.0 and s["tempo_changes"] == 1
    assert s["duration_s"] == pytest.approx(1.0, abs=1e-3)  # 480 ticks at 1 s per beat, the later tempo starts there


@pytest.mark.parametrize("data", [b"", b"RIFF....", b"MThd" + b"\x00" * 10, smf([b"\x00\x90"])])
def test_midi_summary_rejects_bad_files(data):
    with pytest.raises(music_tools.MusicToolError):
        music_tools.midi_summary(data)


def test_midi_route_summarises_stored_file_without_path(client, tmp_path):
    tid = make_track("with midi")
    f = tmp_path / "mix.mid"
    f.write_bytes(smf([event(0, b"\xff\x51\x03" + (500000).to_bytes(3, "big")) + event(0, b"\x90\x3c\x40")
                       + event(480, b"\x80\x3c\x00") + END]))
    db.set_track_midi_entry(tid, "full", f)
    r = client.get(f"/api/library/tracks/{tid}/midi/full/summary").json()
    assert r["notes"] == 1 and r["source"] == "full" and r["tempo_bpm"] == 120.0
    assert str(tmp_path) not in str(r)
    assert client.get(f"/api/library/tracks/{tid}/midi/vocals/summary").status_code == 404
    assert client.get(f"/api/library/tracks/{tid}/midi/nope/summary").status_code == 404
    assert client.get("/api/library/tracks/999999/midi/mix/summary").status_code == 404
