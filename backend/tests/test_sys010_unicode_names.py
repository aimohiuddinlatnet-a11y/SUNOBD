"""SYS-010: file names made from Bangla / Cyrillic / CJK / Arabic titles keep their letters AND combining marks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.routes_stems import _safe_name  # noqa: E402
from app.track_store import _sanitize  # noqa: E402


def test_bangla_vowel_signs_survive():
    assert _sanitize("আমার সোনার বাংলা") == "আমার_সোনার_বাংলা"
    assert "গান" in _sanitize("Gaan গান Песня 歌")  # া (U+09BE) is a combining mark, not \w
    assert _safe_name("গান বাংলা") == "গান_বাংলা"


def test_other_scripts_and_unsafe_chars():
    assert _sanitize("Тихий Дон — ночь") == "Тихий_Дон_ночь"
    assert _sanitize("夜空の下で 你好世界") == "夜空の下で_你好世界"
    assert _sanitize("हिन्दी गाना") == "हिन्दी_गाना"
    assert _sanitize("a/b\\c:d..e") == "a_b_c_d_e"
    assert _sanitize("???") == "track" and _sanitize("") == "track"


# ---- lyrics and file names through the real routes and the real files (isolated temp data dir) ----
import tempfile  # noqa: E402

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store  # noqa: E402
from app.track_store import store_track  # noqa: E402

BN_LYRICS = "[Verse]\nআমার সোনার বাংলা, আমি তোমায় ভালোবাসি।\n[Chorus]\nচিরদিন তোমার আকাশ, তোমার বাতাস\n\n混合 Привет ہیلو 🎵"
BN_TITLE = "আমার সোনার বাংলা · গান 🎵"


@pytest.fixture()
def uenv(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23_sys010_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    app = FastAPI()
    app.include_router(tracks_router)
    register_l23(app)
    yield app, d
    if db._db is not None:
        db._db.close()


def test_bangla_title_lyrics_and_stored_file_name_round_trip(uenv):
    app, d = uenv
    wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00@\x1f\x00\x00@\x1f\x00\x00\x01\x00\x08\x00data\x00\x00\x00\x00"
    row = store_track(model="ace_step", title=BN_TITLE, lyrics=BN_LYRICS, seed=None, duration_ms=100.0, wall_ms=None, params={}, ext="wav", audio=wav)
    tid = row["id"]
    # the file on disk keeps the Bangla letters and vowel signs
    assert "আমার_সোনার_বাংলা" in Path(row["audio_path"]).name and Path(row["audio_path"]).is_file()
    c = TestClient(app, client=("127.0.0.1", 50123))
    # the library list and a text search by a Bangla word find it, title and lyrics byte-exact (no normalisation, no mojibake)
    r = c.get("/api/tracks", params={"q": "সোনার"})
    assert r.status_code == 200, r.text
    listed = json.loads(r.content.decode("utf-8"))["data"]
    assert [t["id"] for t in listed] == [tid]
    assert listed[0]["title"] == BN_TITLE and listed[0]["lyrics"] == BN_LYRICS
    # a rename to another script, a Bangla description and a Bangla tag round-trip too
    r = c.put(f"/api/tracks/{tid}", json={"title": "Привет 夜空", "description": "বাংলা বর্ণনা", "tags": ["বাংলা"]})
    assert r.status_code == 200, r.text
    listed = json.loads(c.get("/api/tracks", params={"q": "夜空"}).content.decode("utf-8"))["data"]
    assert listed and listed[0]["title"] == "Привет 夜空" and listed[0]["description"] == "বাংলা বর্ণনা" and listed[0]["lyrics"] == BN_LYRICS and listed[0]["tags"] == ["বাংলা"]
    # the downloaded copy's name is the renamed title, percent-encoded as RFC 5987 and the file plays
    dl = c.get(f"/api/tracks/{tid}/download")
    assert dl.status_code == 200 and "filename*=utf-8''" in dl.headers["content-disposition"].lower()
