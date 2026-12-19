"""WP8 / SYS-010 (Unicode half): the data dir, backup folder and archive temp live under Bengali + Cyrillic + CJK folder names;
backup create/verify/restore and a project archive export -> import round-trip keep Bangla titles and lyrics byte-exact."""
import json

import pytest

from app import archive, backup, db
from app.l23 import store
from app.track_store import store_track
from tests.test_library_ext import wav_bytes

BN = "আমার সোনার বাংলা"
LYR = "[Verse]\nআমি তোমায় ভালোবাসি — Привет 夜空 🎵"


@pytest.fixture()
def uni(tmp_path, monkeypatch):
    d = tmp_path / "ডেটা Данные 数据"
    (d / "bk ব্যাকআপ").mkdir(parents=True)
    if db._db is not None:
        db._db.close()
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(db, "DB_PATH", d / "লাইব্রেরি.db")
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(backup, "backup_dir", lambda: d / "bk ব্যাকআপ")
    yield d
    if db._db is not None:
        db._db.close()


def test_backup_and_project_archive_round_trip_in_unicode_folders(uni):
    row = store_track(model="ace_step", title=BN, lyrics=LYR, seed=1, duration_ms=1000.0, wall_ms=None, params={}, audio=wav_bytes(), ext="wav", abc=None)
    assert BN.split()[0] in row["audio_path"] and uni.name in row["audio_path"]
    b = backup.create_backup("manual")
    assert not backup.verify_backup(b["id"]).get("problems")
    rep = backup.restore(b["id"], dry_run=True)
    assert rep["audio_missing_at_backup"] == 0 and rep["audio_listed"] == 1
    pid = db.insert_project(name=BN, data={"bpm": 100, "lanes": [], "clips": [{"track_id": row["id"]}]})
    path = archive.build_project_archive(pid)
    assert path.is_file()
    n0 = len(db.list_projects())
    res = archive.import_archive(path, dry_run=False)
    assert json.dumps(res, ensure_ascii=False)  # serialisable without mojibake
    names = [r["name"] for r in db.list_projects()]
    assert len(names) == n0 + 1 and names.count(BN) + sum(BN in n for n in names) >= 2
    tracks = db.get_db().execute("select title, lyrics from tracks").fetchall()
    assert len(tracks) >= 1 and all(t["title"] == BN and t["lyrics"] == LYR for t in tracks)
