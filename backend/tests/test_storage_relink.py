"""Library relink after a storage migration (app/storage_relink.py, POST /api/settings/storage/relink)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import storage, storage_relink
from app.api import routes_storage


@pytest.fixture
def ctx(tmp_path):
    data = tmp_path / "root" / "data"
    data.mkdir(parents=True)
    (tmp_path / "install").mkdir()
    (tmp_path / "home").mkdir()
    return storage.Context(data_dir=data, settings_file=tmp_path / "cfg" / "storage.json", env={},
                           install_dirs=(tmp_path / "install",), home=tmp_path / "home")


def _make(ctx, tmp_path, n=3):
    """A WAL-mode library with n tracks (audio, cover, stems, midi) under data/files, a migrated copy at newfiles."""
    old = ctx.data_dir / "files"
    db_path = ctx.data_dir / "aicollector.db"
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    conn.execute("CREATE TABLE tracks (id INTEGER PRIMARY KEY, model TEXT, audio_path TEXT NOT NULL, abc_path TEXT,"
                 " cover_path TEXT, semantic_path TEXT, stems_json TEXT, midi_json TEXT)")
    for i in range(1, n + 1):
        a, c = old / "m" / f"{i}.wav", old / "covers" / f"{i}.png"
        s = old / "m" / "stems" / str(i) / "drums.wav"
        for f, body in ((a, b"A%d" % i * 400), (c, b"C%d" % i * 50), (s, b"S%d" % i * 90)):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
        conn.execute("INSERT INTO tracks (id, model, audio_path, cover_path, stems_json) VALUES (?,?,?,?,?)",
                     (i, "x", str(a), str(c), json.dumps({"drums": str(s)})))
    conn.commit()
    new = tmp_path / "newfiles"
    storage.apply_change({"generated_music": str(new)}, ctx)
    res = storage.migrate("generated_music", ctx)
    assert res["complete"]
    return conn, db_path, old, new.resolve()


def _row(conn, i):
    return dict(conn.execute("SELECT * FROM tracks WHERE id=?", (i,)).fetchone())


def test_dry_run_lists_rows_and_changes_nothing(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path)
    before = [_row(conn, i) for i in (1, 2, 3)]
    r = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=True)
    assert r["dry_run"] and r["paths_to_update"] == 9 and r["tracks"] == 3 and r["skipped_count"] == 0
    assert r["rows"][0]["new"].startswith(str(new))
    assert [_row(conn, i) for i in (1, 2, 3)] == before
    assert not (ctx.data_dir.parent / "backups").exists()  # dry run writes no backup


def test_relink_rewrites_backs_up_and_keeps_old_copy(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path)
    r = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=False)
    assert r["paths_updated"] == 9 and r["old_copy_retained"]
    for i in (1, 2, 3):
        row = _row(conn, i)
        assert Path(row["audio_path"]) == new / "m" / f"{i}.wav" and Path(row["cover_path"]).is_file()
        assert Path(json.loads(row["stems_json"])["drums"]).is_file()
        assert (old / "m" / f"{i}.wav").is_file()  # old copy never deleted
    bk = Path(r["backup"])
    assert bk.parent == (ctx.data_dir.parent / "backups") and bk.is_file()
    b = sqlite3.connect(bk)
    assert b.execute("SELECT audio_path FROM tracks WHERE id=1").fetchone()[0].startswith(str(old))  # backup = pre-relink
    b.close()
    events = [e["event"] for e in storage.read_audit(ctx)]
    assert "relink_start" in events and "relink_end" in events
    # idempotent: nothing left to rewrite
    again = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=False)
    assert again["paths_updated"] == 0


def test_sqlite_wal_uncheckpointed_writes_are_in_the_backup(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path, n=1)
    conn.execute("PRAGMA wal_autocheckpoint=0")
    a = old / "m" / "9.wav"
    a.write_bytes(b"Z" * 100)
    (new / "m").mkdir(parents=True, exist_ok=True)
    (new / "m" / "9.wav").write_bytes(b"Z" * 100)
    conn.execute("INSERT INTO tracks (id, model, audio_path) VALUES (9, 'x', ?)", (str(a),))
    conn.commit()
    assert (db.with_name(db.name + "-wal")).stat().st_size > 0
    r = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=False)
    b = sqlite3.connect(r["backup"])
    assert b.execute("SELECT count(*) FROM tracks").fetchone()[0] == 2
    b.close()
    assert Path(_row(conn, 9)["audio_path"]) == new / "m" / "9.wav"


def test_missing_destination_and_missing_source_are_skipped(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path)
    (new / "m" / "1.wav").unlink()            # copy lost
    (old / "covers" / "2.png").unlink()       # nothing to compare with
    r = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=False)
    reasons = {(s["track_id"], s["column"]): s["reason"] for s in r["skipped"]}
    assert reasons[(1, "audio_path")] == "destination_missing" and reasons[(2, "cover_path")] == "source_missing"
    assert _row(conn, 1)["audio_path"].startswith(str(old))
    assert _row(conn, 2)["cover_path"].startswith(str(old))
    assert Path(_row(conn, 3)["audio_path"]) == new / "m" / "3.wav"
    assert (old / "m" / "1.wav").is_file()


def test_hash_mismatch_is_never_relinked(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path)
    (new / "m" / "2.wav").write_bytes(b"corrupt")
    plan = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=True)
    assert any(s["reason"] == "hash_mismatch" and s["track_id"] == 2 for s in plan["skipped"])
    r = storage_relink.relink("generated_music", ctx, conn, live_db_path=db, dry_run=False)
    assert _row(conn, 2)["audio_path"].startswith(str(old))
    assert _row(conn, 1)["audio_path"].startswith(str(new))
    assert r["skipped_count"] == 1


def test_failure_mid_transaction_rolls_everything_back(ctx, tmp_path, monkeypatch):
    conn, db, old, new = _make(ctx, tmp_path)
    before = [_row(conn, i) for i in (1, 2, 3)]
    real = conn

    class Boom:
        """Delegates to the connection but fails the 2nd UPDATE."""
        def __init__(self):
            self.n = 0

        def __getattr__(self, name):
            return getattr(real, name)

        def execute(self, sql, *a):
            if sql.startswith("UPDATE"):
                self.n += 1
                if self.n == 2:
                    raise sqlite3.OperationalError("disk I/O error (simulated)")
            return real.execute(sql, *a)

    with pytest.raises(storage.StorageError) as e:
        storage_relink.relink("generated_music", ctx, Boom(), live_db_path=db, dry_run=False)
    assert e.value.code == "relink_failed"
    assert [_row(conn, i) for i in (1, 2, 3)] == before
    assert not conn.in_transaction
    assert storage.read_audit(ctx)[-1]["ok"] is False


def test_refusals(ctx, tmp_path):
    conn, db, old, new = _make(ctx, tmp_path)
    with pytest.raises(storage.StorageError) as e:
        storage_relink.relink("temp", ctx, conn, live_db_path=db)
    assert e.value.code == "unsupported_role"
    with pytest.raises(storage.StorageError) as e:
        storage_relink.relink("music_projects", ctx, conn, live_db_path=db)  # never migrated
    assert e.value.code == "no_verified_migration"
    with pytest.raises(storage.StorageError) as e:
        storage_relink.relink("generated_music", ctx, conn, live_db_path=tmp_path / "other.db")
    assert e.value.code == "db_not_active"
    storage.apply_change({"generated_music": str(tmp_path / "third")}, ctx)
    with pytest.raises(storage.StorageError) as e:
        storage_relink.relink("generated_music", ctx, conn, live_db_path=db)
    assert e.value.code == "location_changed"


def test_incomplete_migration_records_nothing(ctx, tmp_path):
    old = ctx.data_dir / "files"
    (old / "a").mkdir(parents=True)
    (old / "a" / "x.wav").write_bytes(b"1" * 100)
    new = tmp_path / "nf"
    storage.apply_change({"generated_music": str(new)}, ctx)
    (new / "a").mkdir(parents=True)
    (new / "a" / "x.wav").write_bytes(b"different")  # conflict -> incomplete
    assert not storage.migrate("generated_music", ctx)["complete"]
    assert "generated_music" not in storage.load_settings(ctx).get("migrated", {})


def test_api_dry_run_then_relink(ctx, tmp_path, monkeypatch):
    conn, db, old, new = _make(ctx, tmp_path)
    from app import db as appdb
    monkeypatch.setattr(storage, "default_context", lambda: ctx)
    monkeypatch.setattr(appdb, "DB_PATH", db)
    monkeypatch.setattr(appdb, "get_db", lambda: conn)
    app = FastAPI()
    app.include_router(routes_storage.router)
    c = TestClient(app)
    d = c.post("/api/settings/storage/relink", json={"role": "generated_music"}).json()
    assert d["dry_run"] is True and d["paths_to_update"] == 9
    assert _row(conn, 1)["audio_path"].startswith(str(old))
    r = c.post("/api/settings/storage/relink", json={"role": "generated_music", "dry_run": False}).json()
    assert r["paths_updated"] == 9
    bad = c.post("/api/settings/storage/relink", json={"role": "voice_profiles"})
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "unsupported_role"
