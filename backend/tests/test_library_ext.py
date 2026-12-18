"""LIB/DAW/SYS additions (U7): project revisions + autosave, folders, project validation, playlist order, album/project
archives (round trip + hostile archives), track revisions, lineage, backup/restore, diagnostics redaction, local
permissions + audit, preflight admission, disk-full / OOM messages. Real SQLite + real zip files; fake WAV bytes only for
the library plumbing (no AI audio is claimed anywhere here)."""
from __future__ import annotations

import errno
import io
import json
import os
import sqlite3
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-libext-test-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
os.environ["ACE_STEP_OFFLOAD_DIT"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import archive, backup, db, diagnostics, failures, lineage, local_perms, preflight  # noqa: E402
from app.api.routes_collections import router as collections_router  # noqa: E402
from app.api.routes_library_ext import router as ext_router  # noqa: E402
from app.api.routes_local_perms import router as perms_router  # noqa: E402
from app.api.routes_projects import router as projects_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store  # noqa: E402
from app.track_store import store_track  # noqa: E402

GIB = 1024 ** 3


def wav_bytes(n: int = 400, tag: int = 0) -> bytes:
    data = b"".join(struct.pack("<h", (i * 37 + tag) % 2000 - 1000) for i in range(n))
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
            + b"data" + struct.pack("<I", len(data)) + data)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    if db._db is not None:
        db._db.close()
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(db, "FILES_DIR", tmp_path / "files")
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "_ready_for", None)
    bk = tmp_path / "bk"
    bk.mkdir()
    monkeypatch.setattr(backup, "backup_dir", lambda: bk)
    monkeypatch.setattr(local_perms, "_sessions", {})
    monkeypatch.setattr(local_perms, "_fails", {})
    app = FastAPI()
    register_l23(app)
    for r in (tracks_router, collections_router, projects_router, perms_router, ext_router):
        app.include_router(r)
    with TestClient(app) as c:
        yield c
    if db._db is not None:
        db._db.close()


def mk(title="t", model="ace_step", params=None, tag=0, ext="wav") -> int:
    return store_track(model=model, title=title, lyrics="la la", seed=7, duration_ms=1000.0, wall_ms=None,
                       params=params or {}, audio=wav_bytes(tag=tag), ext=ext, abc=None)["id"]


def project_data(*ids, extra=None):
    return {"bpm": 120, "lanes": [{"id": "L1", "name": "Lane", "clips": [
        {"id": f"c{i}", "sourceUrl": f"/api/tracks/{i}/audio", "start": i * 2.0, "length": 2.0} for i in ids]}], **(extra or {})}


def restart():
    db._db.close()
    db._db = None


# ------------------------------------------------------------------ DAW-012 / STU-036 / LIB-003
def test_project_revisions_and_restore(client):
    pid = client.post("/api/projects", json={"name": "P", "data": {"bpm": 100, "lanes": []}}).json()["id"]
    client.put(f"/api/projects/{pid}", json={"data": {"bpm": 110, "lanes": []}})
    client.put(f"/api/projects/{pid}", json={"data": {"bpm": 120, "lanes": []}})
    client.put(f"/api/projects/{pid}", json={"data": {"bpm": 120, "lanes": []}})  # identical: no new revision
    revs = client.get(f"/api/projects/{pid}/revisions").json()["data"]
    assert [r["source"] for r in revs] == ["save", "save", "create"]
    first = revs[-1]
    assert client.get(f"/api/projects/{pid}/revisions/{first['id']}").json()["data"]["bpm"] == 100
    assert client.post(f"/api/projects/{pid}/revisions/{first['id']}/restore").status_code == 200
    restart()
    assert client.get(f"/api/projects/{pid}").json()["data"]["bpm"] == 100
    revs2 = client.get(f"/api/projects/{pid}/revisions").json()["data"]
    assert revs2[0]["source"] == "restore" and len(revs2) == 4  # the replaced state is still in the history
    assert client.post(f"/api/projects/{pid}/revisions/9999/restore").status_code == 404


def test_autosave_recovery(client):
    pid = client.post("/api/projects", json={"name": "P", "data": {"bpm": 100, "lanes": []}}).json()["id"]
    assert client.get(f"/api/projects/{pid}/autosave").json()["autosave"] is None
    assert client.post(f"/api/projects/{pid}/autosave", json={"data": {"bpm": 133, "lanes": []}}).json()["saved"] is True
    restart()  # the crash
    got = client.get(f"/api/projects/{pid}/autosave").json()["autosave"]
    assert got["data"]["bpm"] == 133
    assert client.get(f"/api/projects/{pid}").json()["data"]["bpm"] == 100  # the saved project is untouched
    for i in range(14):
        client.post(f"/api/projects/{pid}/autosave", json={"data": {"bpm": 200 + i, "lanes": []}})
    revs = client.get(f"/api/projects/{pid}/revisions").json()["data"]
    assert sum(1 for r in revs if r["source"] == "autosave") == db.AUTOSAVE_KEEP
    client.put(f"/api/projects/{pid}", json={"data": {"bpm": 213, "lanes": []}})  # a real save ends the offer
    assert client.get(f"/api/projects/{pid}/autosave").json()["autosave"] is None
    assert client.post(f"/api/projects/{pid}/autosave", json={"data": {"lanes": "bad"}}).status_code == 422


@pytest.mark.parametrize("body", [
    {"name": "", "data": {}}, {"name": "x" * 201, "data": {}}, {"name": "ok", "data": {"lanes": "no"}},
    {"name": "ok", "data": {"lanes": [3]}}, {"name": "ok", "data": {"lanes": [{"clips": {}}]}}, {"name": "ok", "data": {"bpm": 0}},
    {"name": "ok", "data": {"bpm": "fast"}}])
def test_invalid_project_rejected(client, body):
    assert client.post("/api/projects", json=body).status_code == 422
    assert client.get("/api/projects").json()["data"] == []


def test_invalid_update_rejected(client):
    pid = client.post("/api/projects", json={"name": "P", "data": {"lanes": []}}).json()["id"]
    assert client.put(f"/api/projects/{pid}", json={"data": {"lanes": "bad"}}).status_code == 422
    assert client.get(f"/api/projects/{pid}").json()["data"] == {"lanes": []}


def test_folders_crud_and_move(client):
    f = client.post("/api/folders", json={"name": "  Album  one "}).json()
    assert f["name"] == "Album one"
    assert client.post("/api/folders", json={"name": ""}).status_code == 422
    assert client.post("/api/folders", json={"name": "x", "parent_id": 999}).status_code == 404
    pid = client.post("/api/projects", json={"name": "P", "data": {}}).json()["id"]
    assert client.put(f"/api/projects/{pid}/folder", json={"folder_id": f["id"]}).status_code == 200
    assert client.get("/api/projects").json()["data"][0]["folder_id"] == f["id"]
    assert client.put(f"/api/projects/{pid}/folder", json={"folder_id": 999}).status_code == 404
    assert client.put(f"/api/folders/{f['id']}", json={"name": "Renamed"}).json()["name"] == "Renamed"
    assert client.delete(f"/api/folders/{f['id']}").status_code == 200
    assert client.get(f"/api/projects/{pid}").json()["folder_id"] is None  # project survives, back at top level
    assert client.delete("/api/folders/999").status_code == 404


# ------------------------------------------------------------------ LIB-002 / LIB-004 / LIB-005 / LIB-006
def test_playlist_order_persists(client):
    a, b, c = mk("a", tag=1), mk("b", tag=2), mk("c", tag=3)
    cid = client.post("/api/collections", json={"name": "Mix"}).json()["id"]
    for t in (a, b, c):
        client.put(f"/api/collections/{cid}/tracks/{t}")
    assert client.get("/api/collections").json()["data"][0]["track_ids"] == [a, b, c]
    assert client.put(f"/api/collections/{cid}/order", json={"track_ids": [c, a, b]}).json()["track_ids"] == [c, a, b]
    restart()
    assert client.get("/api/collections").json()["data"][0]["track_ids"] == [c, a, b]
    d = mk("d", tag=4)
    client.put(f"/api/collections/{cid}/tracks/{d}")
    assert client.get("/api/collections").json()["data"][0]["track_ids"] == [c, a, b, d]  # appended last
    assert client.put(f"/api/collections/{cid}/order", json={"track_ids": [a, b]}).status_code == 422
    assert client.put(f"/api/collections/{cid}/order", json={"track_ids": [a, a, b, c]}).status_code == 422
    assert client.put("/api/collections/99/order", json={"track_ids": []}).status_code == 404


def test_old_database_gets_positions(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.executescript("""
    CREATE TABLE tracks (id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, created_at TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
      lyrics TEXT NOT NULL DEFAULT '', seed INTEGER, duration_ms REAL, wall_ms REAL, params_json TEXT NOT NULL DEFAULT '{}',
      audio_path TEXT NOT NULL, abc_path TEXT);
    CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
      name TEXT NOT NULL DEFAULT 'x', data_json TEXT NOT NULL DEFAULT '{}');
    CREATE TABLE collections (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, name TEXT NOT NULL);
    CREATE TABLE collection_tracks (collection_id INTEGER NOT NULL, track_id INTEGER NOT NULL, added_at TEXT NOT NULL,
      PRIMARY KEY (collection_id, track_id));
    INSERT INTO tracks (model, created_at, audio_path) VALUES ('m','t','a'),('m','t','b');
    INSERT INTO collections (created_at, name) VALUES ('t','c');
    INSERT INTO collection_tracks VALUES (1,2,'2020-01-02'),(1,1,'2020-01-01');
    """)
    c.commit()
    c.close()
    if db._db is not None:
        db._db.close()
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(db, "DB_PATH", path)
    assert db.get_collection(1)["track_ids"] == [1, 2]  # the order the lists already had (added_at)
    db._db.close()
    db._db = None


def test_track_description_and_revisions(client):
    t = mk("Original")
    assert client.put(f"/api/tracks/{t}", json={"title": "Second", "description": "warm pad", "tags": ["a"]}).json()["description"] == "warm pad"
    client.put(f"/api/tracks/{t}", json={"title": "Third"})
    revs = client.get(f"/api/tracks/{t}/revisions").json()["data"]
    assert [r["title"] for r in revs] == ["Third", "Second", "Original"]
    assert revs[1]["description"] == "warm pad" and revs[1]["tags"] == ["a"] and revs[2]["description"] == ""
    restart()
    assert client.get("/api/tracks").json()["data"][0]["description"] == "warm pad"
    assert client.put(f"/api/tracks/{t}", json={"description": "x" * 5001}).status_code == 400
    assert client.get("/api/tracks/999/revisions").status_code == 404


def test_lineage_graph_matches_known_chain(client):
    root = mk("root")
    cont = mk("continue", params={"continues": root})
    cover = mk("cover", params={"cover_of": cont})
    remix = mk("remix", params={"ref_track_id": cont})
    other = mk("unrelated")
    g = client.get(f"/api/tracks/{cont}/lineage").json()
    ids = {n["id"]: n["role"] for n in g["nodes"]}
    assert ids == {root: "ancestor", cont: "self", cover: "descendant", remix: "descendant"} and other not in ids
    edges = {(e["from"], e["to"], e["relation"]) for e in g["edges"]}
    assert edges == {(root, cont, "continue"), (cont, cover, "cover"), (cont, remix, "remix")}
    assert len(client.get(f"/api/tracks/{root}/lineage").json()["edges"]) == 3
    assert client.get("/api/tracks/999/lineage").status_code == 404
    gone = mk("child", params={"cover_of": 424242})
    assert any(n.get("missing") for n in client.get(f"/api/tracks/{gone}/lineage").json()["nodes"])


def test_lineage_cycle_safe(client):
    a = mk("a")
    db.get_db().execute("UPDATE tracks SET params_json = ? WHERE id = ?", (json.dumps({"continues": a}), a))
    db.get_db().commit()
    assert lineage.lineage(a)["track_id"] == a


# ------------------------------------------------------------------ LIB-014 / LIB-004 archives
def test_project_archive_round_trip(client):
    a = mk("gen A", tag=1, params={"voice_profile_id": "SECRET-VOICE", "prompt": "x", "path": "C:\\Users\\bob\\song.wav"})
    b = mk("gen B", tag=2)
    client.put(f"/api/tracks/{a}", json={"description": "desc", "tags": ["x"]})
    data = project_data(a, b, extra={"name": "keep"})
    pid = client.post("/api/projects", json={"name": "Round", "data": data}).json()["id"]
    r = client.get(f"/api/projects/{pid}/export")
    assert r.status_code == 200
    blob = r.content
    zf = zipfile.ZipFile(io.BytesIO(blob))
    mtext = zf.read("manifest.json").decode()
    m = json.loads(mtext)
    assert m["format"] == "l23-archive" and m["version"] == 1 and m["includes_voice_data"] is False and m["signature"]
    assert "SECRET-VOICE" not in mtext and "bob" not in mtext
    assert not any(n.startswith("voice") for n in zf.namelist())
    client.delete(f"/api/projects/{pid}")  # wipe
    for t in (a, b):
        client.delete(f"/api/tracks/{t}?permanent=true")
    assert client.get("/api/tracks").json()["data"] == []
    rep = client.post("/api/library/import", files={"archive": ("p.zip", blob, "application/zip")}).json()
    assert rep["signature_valid"] is True and rep["project_id"] and len(rep["track_ids"]) == 2
    got = client.get(f"/api/projects/{rep['project_id']}").json()
    assert got["name"] == "Round"
    new_a, new_b = rep["track_ids"]
    expect = json.loads(json.dumps(data).replace(f"/api/tracks/{a}/", f"/api/tracks/{new_a}/").replace(f"/api/tracks/{b}/", f"/api/tracks/{new_b}/"))
    assert got["data"] == expect  # identical project, clip audio re-pointed at the restored tracks
    row = next(t for t in client.get("/api/tracks").json()["data"] if t["id"] == new_a)
    assert row["title"] == "gen A" and row["description"] == "desc" and row["tags"] == ["x"] and row["model"] == "ace_step"
    assert "voice_profile_id" not in row["params"]
    assert client.get(f"/api/tracks/{new_a}/audio").content == wav_bytes(tag=1)  # byte-identical audio


def test_foreign_archive_loses_trust(client):
    a = mk("gen A", tag=5)
    pid = client.post("/api/projects", json={"name": "P", "data": project_data(a)}).json()["id"]
    blob = client.get(f"/api/projects/{pid}/export").content
    src = zipfile.ZipFile(io.BytesIO(blob))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in src.namelist():
            d = src.read(n)
            if n == "manifest.json":
                m = json.loads(d)
                m["tracks"][0]["title"] = "tampered"  # an edit breaks the signature
                d = json.dumps(m).encode()
            z.writestr(n, d)
    rep = client.post("/api/library/import", files={"archive": ("p.zip", out.getvalue(), "application/zip")}).json()
    assert rep["signature_valid"] is False
    row = next(t for t in client.get("/api/tracks").json()["data"] if t["id"] == rep["track_ids"][0])
    assert row["model"] == "upload" and row["params"]["imported_claims"]["model"] == "ace_step"
    pid2 = client.post("/api/projects", json={"name": "Q", "data": project_data(rep["track_ids"][0])}).json()["id"]
    assert client.get(f"/api/projects/{pid2}/export").status_code == 403  # external, no attestation
    source_rights.attest_track(rep["track_ids"][0], "Test Holder")
    assert client.get(f"/api/projects/{pid2}/export").status_code == 200


def test_external_track_needs_valid_attestation_to_export(client):
    t = mk("up", model="upload")
    pid = client.post("/api/projects", json={"name": "P", "data": project_data(t)}).json()["id"]
    assert client.get(f"/api/projects/{pid}/export").status_code == 403
    source_rights.attest_track(t, "Test Holder")
    blob = client.get(f"/api/projects/{pid}/export").content
    m = json.loads(zipfile.ZipFile(io.BytesIO(blob)).read("manifest.json"))
    assert m["tracks"][0]["rights"]["origin"] == "external" and m["tracks"][0]["rights"]["state"] == "valid"
    client.delete(f"/api/tracks/{t}?permanent=true")
    rep = client.post("/api/library/import", files={"archive": ("p.zip", blob, "application/zip")}).json()
    assert rep["rights_restored"] is True
    assert source_rights.track_state(rep["track_ids"][0])["state"] == "valid"  # own signed attestation restored


def _zip(members: dict) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, d in members.items():
            z.writestr(n, d)
    return out.getvalue()


def _good_manifest(audio=b"", kind="project"):
    import hashlib
    return {"format": "l23-archive", "version": 1, "kind": kind, "includes_voice_data": False,
            "project": {"name": "P", "file": "project.json"},
            "tracks": [{"k": 1, "orig_id": 1, "title": "t", "model": "ace_step", "rights": {"origin": "own_generated"},
                        "audio": {"path": "audio/t1.wav", "ext": "wav"}}],
            "files": {"audio/t1.wav": {"sha256": hashlib.sha256(audio).hexdigest(), "size": len(audio)},
                      "project.json": {"sha256": hashlib.sha256(b"{}").hexdigest(), "size": 2}}}


def _post(client, blob, **kw):
    return client.post("/api/library/import", files={"archive": ("p.zip", blob, "application/zip")}, **kw)


@pytest.mark.parametrize("name", ["../evil.wav", "/abs/evil.wav", "C:/evil.wav", "audio\\..\\evil.wav", "a/../../b.wav", "x//y.wav"])
def test_zip_slip_refused(client, name):
    r = _post(client, _zip({"manifest.json": json.dumps(_good_manifest()), name: b"x"}))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "UNSAFE_NAME"
    assert client.get("/api/tracks").json()["data"] == []


def test_import_hostile_variants(client):
    audio = wav_bytes()
    good = _good_manifest(audio)
    ok = _post(client, _zip({"manifest.json": json.dumps(good), "audio/t1.wav": audio, "project.json": "{}"}))
    assert ok.status_code == 200 and ok.json()["signature_valid"] is False
    n_before = len(client.get("/api/tracks").json()["data"])
    code = lambda blob: _post(client, blob).json()["detail"]["code"]  # noqa: E731
    assert code(_zip({"manifest.json": json.dumps(good), "audio/t1.wav": audio + b"\0", "project.json": "{}"})) == "INTEGRITY"
    assert code(_zip({"manifest.json": json.dumps(good), "project.json": "{}"})) == "FILE_MISSING"
    bad = dict(good, includes_voice_data=True)
    assert code(_zip({"manifest.json": json.dumps(bad), "audio/t1.wav": audio, "project.json": "{}"})) == "VOICE_DATA"
    assert code(_zip({"manifest.json": json.dumps(good), "audio/t1.wav": audio, "project.json": "{}", "voice/profile.json": "{}"})) == "VOICE_DATA"
    assert code(_zip({"manifest.json": json.dumps(dict(good, version=99))})) == "UNSUPPORTED_VERSION"
    assert code(_zip({"manifest.json": json.dumps(dict(good, format="nope"))})) == "BAD_MANIFEST"
    assert code(b"not a zip") == "NOT_AN_ARCHIVE"
    assert code(_zip({"readme.txt": "x"})) == "NO_MANIFEST"
    exe = b"MZ\x90\x00" + b"\0" * 100  # an executable named .wav is not audio
    assert code(_zip({"manifest.json": json.dumps(_good_manifest(exe)), "audio/t1.wav": exe, "project.json": "{}"})) == "BAD_AUDIO"
    assert len(client.get("/api/tracks").json()["data"]) == n_before  # nothing partial was kept


def test_zip_bomb_refused(client, monkeypatch):
    monkeypatch.setattr(archive, "MAX_RATIO", 10)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(_good_manifest()))
        z.writestr("audio/t1.wav", b"\0" * (12 * 1024 * 1024))
    assert _post(client, out.getvalue()).json()["detail"]["code"] == "ZIP_BOMB"


def test_import_is_all_or_nothing(client, monkeypatch):
    a, b = mk("A", tag=1), mk("B", tag=2)
    pid = client.post("/api/projects", json={"name": "P", "data": project_data(a, b)}).json()["id"]
    blob = client.get(f"/api/projects/{pid}/export").content
    n_tracks, n_projects = len(client.get("/api/tracks").json()["data"]), len(client.get("/api/projects").json()["data"])
    calls = {"n": 0}
    real = archive.track_store.store_track

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("boom")
        return real(**kw)

    monkeypatch.setattr(archive.track_store, "store_track", flaky)
    with pytest.raises(OSError):
        _post(client, blob)
    assert len(client.get("/api/tracks").json()["data"]) == n_tracks and len(client.get("/api/projects").json()["data"]) == n_projects


def test_album_export_import_equal(client):
    ts = [mk(f"song {i}", tag=i) for i in range(1, 4)]
    cid = client.post("/api/collections", json={"name": "Album X"}).json()["id"]
    for t in ts:
        client.put(f"/api/collections/{cid}/tracks/{t}")
    client.put(f"/api/collections/{cid}/order", json={"track_ids": [ts[2], ts[0], ts[1]]})
    assert client.put(f"/api/collections/{cid}/meta", json={"kind": "album", "description": "d", "artwork_track_id": ts[0]}).json()["kind"] == "album"
    assert client.put(f"/api/collections/{cid}/meta", json={"artwork_track_id": 999}).status_code == 422
    blob = client.get(f"/api/collections/{cid}/export").content
    m = json.loads(zipfile.ZipFile(io.BytesIO(blob)).read("manifest.json"))
    assert m["kind"] == "album" and [t["title"] for t in m["tracks"]] == ["song 3", "song 1", "song 2"] and m["album"]["artwork_k"] == 2
    rep = _post(client, blob).json()
    col = next(c for c in client.get("/api/collections").json()["data"] if c["id"] == rep["collection_id"])
    titles = {t["id"]: t["title"] for t in client.get("/api/tracks").json()["data"]}
    assert [titles[i] for i in col["track_ids"]] == ["song 3", "song 1", "song 2"]
    assert col["name"] == "Album X" and col["kind"] == "album" and col["description"] == "d" and titles[col["artwork_track_id"]] == "song 1"


# ------------------------------------------------------------------ SYS-008 backup / restore
def test_backup_corrupt_restore_recovers(client):
    a = mk("keep me", tag=1)
    pid = client.post("/api/projects", json={"name": "Precious", "data": {"bpm": 90, "lanes": []}}).json()["id"]
    b = client.post("/api/backups", json={"label": "manual"}).json()
    assert b["counts"]["tracks"] == 1 and b["counts"]["projects"] == 1
    assert client.post(f"/api/backups/{b['id']}/verify").json()["ok"] is True
    client.delete(f"/api/tracks/{a}?permanent=true")  # lose data after the backup
    client.delete(f"/api/projects/{pid}")
    client.post("/api/projects", json={"name": "later", "data": {}})
    dry = client.post(f"/api/backups/{b['id']}/restore", json={"dry_run": True}).json()
    assert dry["dry_run"] is True and dry["backup_counts"]["tracks"] == 1 and dry["live_counts"]["tracks"] == 0
    assert client.get("/api/tracks").json()["data"] == []  # the dry run changed nothing
    res = client.post(f"/api/backups/{b['id']}/restore", json={"dry_run": False}).json()
    assert res["restored_counts"]["tracks"] == 1 and res["safety_backup"]
    assert [t["title"] for t in client.get("/api/tracks").json()["data"]] == ["keep me"]
    assert [p["name"] for p in client.get("/api/projects").json()["data"]] == ["Precious"]
    assert store.verify_audit_chain()["ok"] is True
    assert any(x["label"] == "pre-restore" for x in client.get("/api/backups").json()["data"])


def test_backup_tamper_detected_and_restore_refused(client):
    mk("x")
    b = client.post("/api/backups", json={}).json()
    p = backup.backup_dir() / b["id"]
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    p.write_bytes(bytes(raw))
    r = client.post(f"/api/backups/{b['id']}/restore", json={"dry_run": False})
    assert r.status_code == 409 and r.json()["detail"]["code"] in ("HASH_MISMATCH", "BAD_ZIP")
    assert len(client.get("/api/tracks").json()["data"]) == 1
    assert client.post("/api/backups/evil.zip/verify").status_code == 404


def test_backup_schedule_and_prune(client):
    assert backup.due() is False
    assert client.put("/api/backups/settings", json={"interval_hours": 1, "keep": 2}).json()["interval_hours"] == 1
    assert client.put("/api/backups/settings", json={"interval_hours": -1}).status_code == 422
    assert backup.due() is True
    assert backup.run_due() and backup.due() is False
    for _ in range(3):
        backup.create_backup("auto")
    backup.prune(2)
    assert sum(1 for b in backup.list_backups() if b["label"] == "auto") == 2


# ------------------------------------------------------------------ SYS-011 diagnostics
def test_diagnostics_redaction_and_content(client):
    mk("My Private Song", params={"prompt": "calm", "src": "C:\\Users\\bob\\Music\\secret.wav", "api_token": "abcdef123456"})
    db.set_setting("some_token", "tok-1234567890abcdef")
    db.set_setting("local_admin_pin", "salt:hash")
    d = client.get("/api/system/diagnostics").json()
    text = json.dumps(d)
    assert "bob" not in text and "My Private Song" not in text and "abcdef123456" not in text and "tok-1234567890abcdef" not in text
    assert "salt:hash" not in text
    tr = d["reproducibility"]["tracks"][0]
    assert tr["seed"] == 7 and tr["model"] == "ace_step" and tr["params"]["api_token"] == "<redacted>"
    assert d["manifest"]["audit_chain"]["ok"] is True and "system" in d["manifest"]
    names = zipfile.ZipFile(io.BytesIO(client.get("/api/system/diagnostics.zip").content)).namelist()
    assert {"manifest.json", "reproducibility.json", "jobs.json"} <= set(names)
    assert not any(n.endswith((".wav", ".mp3", ".flac")) for n in names)


def test_redact_unit():
    assert diagnostics.redact("open C:\\Users\\alice\\Music\\a.wav now") == "open <path>/a.wav now"
    assert diagnostics.redact("mail me@x.org") == "mail <email>"
    assert "abc12345678" not in diagnostics.redact("Authorization: Bearer abc12345678")
    assert diagnostics.redact("/home/bob/x/y.txt") == "<path>/y.txt"


# ------------------------------------------------------------------ LIB-015 permissions + audit
def test_open_mode_then_pin_denies_and_audits(client):
    t = mk("x")
    assert client.get("/api/local/permissions").json()["role"] == "open"
    assert client.post("/api/local/permissions/pin", json={"pin": "12"}).status_code == 422
    assert client.post("/api/local/permissions/pin", json={"pin": "1234"}).status_code == 200
    assert client.get("/api/local/permissions").json()["role"] == "standard"
    assert client.put(f"/api/tracks/{t}", json={"title": "ok"}).status_code == 200  # normal work stays allowed
    r = client.delete(f"/api/tracks/{t}?permanent=true")
    assert r.status_code == 403 and r.json()["detail"]["code"] == "ADMIN_REQUIRED"
    assert client.post("/api/tracks/trash/empty").status_code == 403
    assert client.post("/api/tracks/bulk", json={"ids": [t], "action": "purge"}).status_code == 403
    pid = client.post("/api/projects", json={"name": "P", "data": {}}).json()["id"]
    assert client.delete(f"/api/projects/{pid}").status_code == 403
    cid = client.post("/api/collections", json={"name": "C"}).json()["id"]
    assert client.delete(f"/api/collections/{cid}").status_code == 403
    assert client.post("/api/backups/x.zip/restore", json={"dry_run": False}).status_code == 403
    assert client.delete("/api/local/permissions/pin").status_code == 403
    assert client.post("/api/local/permissions/pin", json={"pin": "9999"}).status_code == 403  # no PIN swap without admin
    assert len(client.get("/api/tracks").json()["data"]) == 1  # nothing was deleted
    denied = client.get("/api/local/audit?denied_only=true").json()
    assert len(denied["items"]) >= 8 and denied["chain"]["ok"] is True
    assert {i["details"]["action"] for i in denied["items"]} >= {"library.purge", "library.project_delete", "library.collection_delete", "backup.restore"}
    assert client.post("/api/local/permissions/unlock", json={"pin": "0000"}).status_code == 403
    tok = client.post("/api/local/permissions/unlock", json={"pin": "1234"}).json()["token"]
    h = {local_perms.HEADER: tok}
    assert client.get("/api/local/permissions", headers=h).json()["role"] == "admin"
    assert client.delete(f"/api/tracks/{t}?permanent=true", headers=h).status_code == 200
    assert client.delete(f"/api/projects/{pid}", headers=h).status_code == 200
    client.post("/api/local/permissions/lock", headers=h)
    assert client.delete(f"/api/collections/{cid}", headers=h).status_code == 403  # locked again
    acts = [i["action"] for i in client.get("/api/local/audit?limit=500").json()["items"]]
    assert {"permission.unlock_failed", "permission.unlock", "permission.pin_set"} <= set(acts)


def test_pin_lockout(client):
    client.post("/api/local/permissions/pin", json={"pin": "1234"})
    for _ in range(local_perms.MAX_FAILS):
        assert client.post("/api/local/permissions/unlock", json={"pin": "bad"}).status_code == 403
    r = client.post("/api/local/permissions/unlock", json={"pin": "1234"})  # even the right PIN waits out the lockout
    assert r.status_code == 403 and "try again" in r.json()["detail"]["message"]


# ------------------------------------------------------------------ GPU-009 / SYS-006
def test_preflight_refuses_8gb_card_and_full_disk():
    rep = preflight.check("yue2", gpu_fn=lambda: {"name": "Sim 8GB", "total": 8 * GIB, "used": 1 * GIB},
                          ram_fn=lambda: {"total": 64 * GIB, "used": 8 * GIB}, disk_fn=lambda p: 500 * GIB, own_vram_fn=lambda: 0)
    assert not rep["ok"] and [p["kind"] for p in rep["problems"]] == ["vram"] and "free" in rep["problems"][0]["message"]
    rep = preflight.check("ace_step", gpu_fn=lambda: {"name": "5090", "total": 32 * GIB, "used": 2 * GIB},
                          ram_fn=lambda: {"total": 64 * GIB, "used": 8 * GIB}, disk_fn=lambda p: 100 * 1024 ** 2, own_vram_fn=lambda: 0)
    assert [p["kind"] for p in rep["problems"]] == ["disk"]
    rep = preflight.check("ace_step", gpu_fn=lambda: {"name": "5090", "total": 32 * GIB, "used": 2 * GIB},
                          ram_fn=lambda: {"total": 16 * GIB, "used": 15 * GIB}, disk_fn=lambda p: 100 * GIB)
    assert [p["kind"] for p in rep["problems"]] == ["ram"]
    ok = preflight.check("yue2", gpu_fn=lambda: {"name": "5090", "total": 32 * GIB, "used": 2 * GIB},
                         ram_fn=lambda: {"total": 64 * GIB, "used": 8 * GIB}, disk_fn=lambda p: 100 * GIB)
    assert ok["ok"] and ok["problems"] == []


def test_preflight_credits_own_engine_vram():
    base = dict(gpu_fn=lambda: {"name": "5090", "total": 32 * GIB, "used": 30 * GIB},
                ram_fn=lambda: {"total": 64 * GIB, "used": 8 * GIB}, disk_fn=lambda p: 100 * GIB)
    assert not preflight.check("yue2", own_vram_fn=lambda: 0, **base)["ok"]
    assert preflight.check("yue2", own_vram_fn=lambda: 28 * GIB, **base)["ok"]  # our engine's memory is freed on a switch


def test_preflight_env_off_and_override(monkeypatch):
    monkeypatch.setenv("REMIQORA_PREFLIGHT", "off")
    assert preflight.require("yue2")["skipped"] is True
    monkeypatch.setenv("REMIQORA_PREFLIGHT", "on")
    monkeypatch.setenv("REMIQORA_PREFLIGHT_YUE2_VRAM_GB", "99")
    assert preflight.needs("yue2")["vram_gb"] == 99.0
    with pytest.raises(preflight.ResourcesInsufficient):
        preflight.require("yue2", gpu_fn=lambda: {"name": "5090", "total": 32 * GIB, "used": 0}, ram_fn=lambda: None,
                          disk_fn=lambda p: None, own_vram_fn=lambda: 0)


def test_failures_classify():
    assert failures.classify(OSError(errno.ENOSPC, "No space left on device"))["code"] == "DISK_FULL"
    assert failures.classify(sqlite3.OperationalError("database or disk is full"))["code"] == "DISK_FULL"
    assert failures.classify(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))["code"] == "GPU_OOM"
    assert failures.classify(RuntimeError("torch.OutOfMemoryError: CUDA out of memory"))["code"] == "GPU_OOM"
    assert failures.classify(MemoryError())["code"] == "RAM_OOM"
    assert failures.classify(RuntimeError("model not found")) is None
    assert failures.humanize(RuntimeError("model not found")) == "model not found"
    assert "[GPU_OOM]" in failures.humanize(RuntimeError("CUDA error: out of memory"))


def test_disk_full_writer_leaves_no_partial_file_and_http_507(client, monkeypatch):
    import shutil
    from app import track_store

    class Full:  # a file object whose writes fail like a full disk
        def read(self, n=-1):
            raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError):
        track_store.store_track(model="ace_step", title="t", lyrics="", seed=None, duration_ms=None, wall_ms=None, params={},
                               audio=Full(), ext="wav")
    assert client.get("/api/tracks").json()["data"] == []
    assert [p for p in db.FILES_DIR.rglob("*") if p.is_file()] == []  # no half-written file kept
    app = FastAPI()
    failures.install(app)

    @app.get("/boom")
    def boom():
        raise OSError(errno.ENOSPC, "No space left on device")

    @app.get("/db")
    def dbfull():
        raise sqlite3.OperationalError("database or disk is full")

    with TestClient(app, raise_server_exceptions=False) as c:
        for path in ("/boom", "/db"):
            r = c.get(path)
            assert r.status_code == 507 and r.json()["code"] == "DISK_FULL" and "disk is full" in r.json()["error"].lower()


# ------------------------------------------------------------------ LIB-013 (editable timestamps; no aligner)
def test_lyric_timing_edit_export_import(client):
    t = store_track(model="ace_step", title="Song", lyrics="[Verse]\nline one\nline two\nline three\nline four", seed=1,
                    duration_ms=8000.0, wall_ms=None, params={}, audio=wav_bytes(), ext="wav")["id"]
    assert client.get(f"/api/tracks/{t}/lyrics-timing").json()["lines"] == []
    est = client.post(f"/api/tracks/{t}/lyrics-timing/estimate").json()
    assert est["source"] == "estimated_even" and [ln["t"] for ln in est["lines"]] == [0.0, 2.0, 4.0, 6.0]
    assert all(ln["confidence"] is None for ln in est["lines"])  # an estimate never claims alignment confidence
    edited = [{"t": 0.5, "text": "line one"}, {"t": 2.25, "text": "line two", "confidence": 0.9}]
    assert client.put(f"/api/tracks/{t}/lyrics-timing", json={"lines": edited}).json()["source"] == "manual"
    restart()
    got = client.get(f"/api/tracks/{t}/lyrics-timing").json()
    assert [ln["t"] for ln in got["lines"]] == [0.5, 2.25] and got["lines"][1]["confidence"] == 0.9
    lrc = client.get(f"/api/tracks/{t}/lyrics-timing.lrc").text
    assert "[00:00.50]line one" in lrc and "[00:02.25]line two" in lrc
    r = client.put(f"/api/tracks/{t}/lyrics-timing", json={"lrc": "[00:01.00]a\n[00:03.5]b\n[00:02.00]c"}).json()
    assert r["source"] == "imported" and [ln["text"] for ln in r["lines"]] == ["a", "c", "b"]
    for bad in ({"lines": [{"t": 3, "text": "a"}, {"t": 1, "text": "b"}]}, {"lines": [{"t": 99, "text": "a"}]}, {"lines": "x"},
                {"lines": [{"t": "1", "text": "a"}]}, {"lines": [{"t": 1, "text": "a", "confidence": 2}]}):
        assert client.put(f"/api/tracks/{t}/lyrics-timing", json=bad).status_code == 422
    assert client.get("/api/tracks/999/lyrics-timing").status_code == 404


# ------------------------------------------------------------------ LIB-007 audit chain (W3)
def test_expiry_and_revision_restore_are_audited(client):
    """The 30-day trash expiry and a project-revision restore are in the audit chain (they were not before W3)."""
    t = mk("old")
    assert client.delete(f"/api/tracks/{t}").status_code == 200
    db.get_db().execute("UPDATE tracks SET deleted_at = '2020-01-01T00:00:00Z' WHERE id = ?", (t,))
    db.get_db().commit()
    client.get("/api/tracks/trash")  # listing runs the housekeeping
    items = client.get("/api/local/audit?action_prefix=library.trash_expire").json()["items"]
    assert len(items) == 1 and items[0]["actor"] == "system" and items[0]["details"]["ids"] == [t]
    pid = client.post("/api/projects", json={"name": "P", "data": project_data()}).json()["id"]
    client.put(f"/api/projects/{pid}", json={"data": project_data(t)})
    revs = client.get(f"/api/projects/{pid}/revisions").json()["data"]
    assert client.post(f"/api/projects/{pid}/revisions/{revs[-1]['id']}/restore").status_code == 200
    got = client.get("/api/local/audit?action_prefix=library.project_revision_restore").json()
    assert len(got["items"]) == 1 and got["items"][0]["subject"] == f"project:{pid}" and got["chain"]["ok"] is True


def test_restore_keeps_collection_tag_and_project_references(client):
    a, b = mk("a", tag=1), mk("b", tag=2)
    cid = client.post("/api/collections", json={"name": "C"}).json()["id"]
    for t in (a, b):
        client.put(f"/api/collections/{cid}/tracks/{t}")
    pid = client.post("/api/projects", json={"name": "P", "data": project_data(a)}).json()["id"]
    client.put(f"/api/tracks/{a}", json={"tags": ["keep"], "favorite": True})
    assert client.post("/api/tracks/bulk", json={"ids": [a, b], "action": "trash"}, headers={"X-L23-Actor": "mcp"}).status_code == 200
    assert client.get(f"/api/tracks/{a}/usage").json()["projects"][0]["id"] == pid  # still referenced while trashed
    assert client.post("/api/tracks/bulk", json={"ids": [a, b], "action": "restore"}).status_code == 200
    col = next(c for c in client.get("/api/collections").json()["data"] if c["id"] == cid)
    assert col["track_ids"] == [a, b]
    row = next(t for t in client.get("/api/tracks").json()["data"] if t["id"] == a)
    assert row["favorite"] is True and "keep" in json.dumps(row["tags"])
    acts = {i["action"]: i for i in client.get("/api/local/audit?limit=50").json()["items"]}
    assert acts["library.bulk_trash"]["actor"] == "mcp" and acts["library.bulk_restore"]["actor"] == "ui"
    assert client.get("/api/local/audit?limit=1").json()["chain"]["ok"] is True
