"""Regression tests for the release-blocking rights/security audit defects:
D-C3 (consent self-approval), D-002/REF-010 + E-06 (source-rights gate), D-001/REF-001 (audio decode check),
D-C2 (destructive library actions audited). Fake/synthetic fixtures only (sine tones), no engine, no GPU.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, gen_queue  # noqa: E402
from app.api.routes_collections import router as collections_router  # noqa: E402
from app.api.routes_jobs import router as jobs_router  # noqa: E402
from app.api.routes_projects import router as projects_router  # noqa: E402
from app.api.routes_stems import router as stems_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store, trust  # noqa: E402

UI = {trust.UI_SESSION_HEADER: trust.session_secret()}
LOOP = {"Origin": "http://127.0.0.1:8000"}


def wav_bytes(seconds=1.0, sr=16000, fmt="WAV") -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr, format=fmt, subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def env(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23sec_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    app = FastAPI()
    for r in (jobs_router, tracks_router, stems_router, collections_router, projects_router):
        app.include_router(r)
    register_l23(app)
    yield app, d
    if db._db is not None:
        db._db.close()


def local(app):
    return TestClient(app, client=("127.0.0.1", 50123))


def actions():
    return [e["action"] for e in store.list_audit(500)["items"]]


def make_consent(cl):
    body = {"subject_name": "Fake", "kind": "self", "allowed_purposes": ["render"], "allowed_projects": ["*"]}
    return cl.post("/api/l23/consents", json=body).json()["consent"]["id"]


# ---------------------------------------------------------------------------------------------- D-C3
def test_static_trusted_ui_header_no_longer_approves(env):
    app, _ = env
    cl = local(app)
    cid = make_consent(cl)
    r = cl.post(f"/api/l23/consents/{cid}/review", json={"decision": "approve", "reviewer": "x"},
                headers={"X-L23-Trusted-UI": "1"})
    assert r.status_code == 403
    assert store.get_consent(cid)["status"] == "pending"
    r = cl.post(f"/api/l23/consents/{cid}/review", json={"decision": "approve", "reviewer": "x"},
                headers={trust.UI_SESSION_HEADER: "1"})
    assert r.status_code == 403


def test_ui_session_bootstrap_is_loopback_and_origin_restricted(env):
    app, _ = env
    cl = local(app)
    assert cl.post("/api/l23/ui-session").status_code == 403  # no Origin (curl / MCP style client)
    assert cl.post("/api/l23/ui-session", headers={"Origin": "https://evil.example"}).status_code == 403
    assert cl.post("/api/l23/ui-session", headers={"Origin": "null"}).status_code == 403
    remote = TestClient(app, client=("10.1.2.3", 5000))
    assert remote.post("/api/l23/ui-session", headers=LOOP).status_code == 403  # non-loopback peer
    r = cl.post("/api/l23/ui-session", headers=LOOP)
    assert r.status_code == 200 and r.json()["header"] == trust.UI_SESSION_HEADER
    secret = r.json()["secret"]
    cid = make_consent(cl)
    ok = cl.post(f"/api/l23/consents/{cid}/review", json={"decision": "approve", "reviewer": "ui-user"},
                 headers={trust.UI_SESSION_HEADER: secret})
    assert ok.status_code == 200 and ok.json()["consent"]["status"] == "approved"


def test_voice_decisions_need_session_secret(env):
    app, _ = env
    cl = local(app)
    for path in ("/api/l23/voice/profiles/p1/activate", "/api/l23/voice/challenges/c1/review"):
        body = {"reviewer": "x"} if path.endswith("activate") else {"decision": "approve", "reviewer": "x"}
        assert cl.post(path, json=body, headers={"X-L23-Trusted-UI": "1"}).status_code == 403
        assert cl.post(path, json=body).status_code == 403
        assert cl.post(path, json=body, headers=UI).status_code != 403  # passes the trust gate (404 unknown id)


# ---------------------------------------------------------------------------------------------- D-002
def spec(req, title="t"):
    return {"spec": json.dumps({"engine": "ace_step", "batch": [{"request": req, "takes": 1, "save": {"title": title}}]})}


def gen_track(d: Path, model="ace_step") -> int:
    p = d / f"gen_{model}.wav"
    p.write_bytes(wav_bytes())
    return db.insert_track(model=model, title="g", lyrics="", seed=None, duration_ms=1000, wall_ms=None, params={},
                           audio_path=p, abc_path=None)


def test_cover_job_without_rights_declaration_is_refused(env):
    app, _ = env
    cl = local(app)
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "task_type": "cover"}))
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    r = cl.post("/api/jobs", data=spec({"prompt": "x"}), files={"audio": ("ref.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert db.list_jobs_for_view("1970-01-01T00:00:00Z") == []
    assert "job.submit_blocked" in actions()


def test_attestation_needs_ui_session_and_is_recorded(env):
    app, _ = env
    cl = local(app)
    req = {"prompt": "x", "task_type": "repaint",
           "source_rights": {"basis": "attested", "attested": True, "holder": "Fake Holder"}}
    r = cl.post("/api/jobs", data=spec(req), files={"audio": ("ref.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 403  # MCP / bare API cannot attest
    r = cl.post("/api/jobs", data=spec(req), files={"audio": ("ref.wav", wav_bytes(), "audio/wav")}, headers=UI)
    assert r.status_code == 200
    jid = r.json()["jobs"][0]["id"]
    ev = [e for e in store.list_audit(100)["items"] if e["action"] == "source.rights_recorded"]
    assert len(ev) == 1 and ev[0]["details"]["basis"] == "attested" and ev[0]["details"]["job_id"] == jid
    assert len(ev[0]["details"]["sha256"]) == 64
    assert source_rights.job_recorded(jid)


def test_own_generated_exempt_but_recorded_and_upload_cannot_claim_it(env):
    app, d = env
    cl = local(app)
    gid = gen_track(d)
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "task_type": "cover",
                                        "source_rights": {"basis": "own_generated", "track_id": gid}}))
    assert r.status_code == 200
    ev = [e for e in store.list_audit(100)["items"] if e["action"] == "source.rights_recorded"]
    assert ev and ev[0]["details"]["basis"] == "own_generated" and ev[0]["details"]["track_id"] == gid
    up = cl.post("/api/tracks/upload", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}).json()["id"]
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "task_type": "cover",
                                        "source_rights": {"basis": "own_generated", "track_id": up}}))
    assert r.status_code == 403


def test_start_gate_blocks_job_without_record_and_strips_declaration(env):
    app, d = env
    cl = local(app)
    from app.l23 import wiring
    # a queued job inserted behind the API (no rights record) is blocked at start
    ids = db.insert_jobs("ace_step", "b1", [{"request": {"prompt": "x", "task_type": "cover"}, "save": {}, "takes": 1,
                                             "title": "t"}])
    with pytest.raises(gen_queue.JobError) as ei:
        wiring.start_gate(ids[0], {"prompt": "x", "task_type": "cover"})
    assert str(ei.value).startswith("RIGHTS_REQUIRED") and "job.start_blocked" in actions()
    gid = gen_track(d)
    decl = {"prompt": "x", "task_type": "cover", "source_rights": {"basis": "own_generated", "track_id": gid}}
    j = cl.post("/api/jobs", data=spec(decl)).json()["jobs"][0]["id"]
    assert wiring.start_gate(j, decl) == {"prompt": "x", "task_type": "cover"}  # never reaches the engine


# ---------------------------------------------------------------------------------------------- E-06
def test_stems_and_export_of_uploaded_track_need_attestation(env, monkeypatch):
    app, d = env
    # Never start a real Demucs run from a unit test: only the rights gate is under test here.
    from app import stems as _stems
    from app.api import routes_stems as _routes_stems
    started: list[int] = []

    async def _fake_start(track_id, force=False):
        started.append(track_id)
        return _stems.StemJob(status="done")

    monkeypatch.setattr(_routes_stems.stems, "start", _fake_start)
    monkeypatch.setattr(_routes_stems.features, "has_demucs", lambda: True)
    cl = local(app)
    up = cl.post("/api/tracks/upload", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}).json()["id"]
    assert cl.post(f"/api/tracks/{up}/stems").status_code == 403
    assert cl.get(f"/api/tracks/{up}/download").status_code == 403
    assert "source.blocked" in actions()
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "me", "attested": True}).status_code == 403
    r = cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True}, headers=UI)
    assert r.status_code == 200
    assert cl.get(f"/api/tracks/{up}/download").status_code == 200
    assert cl.post(f"/api/tracks/{up}/stems").status_code == 200  # past the rights gate; separation stubbed
    assert started == [up]
    gid = gen_track(d)
    assert cl.get(f"/api/tracks/{gid}/download").status_code == 200
    passed = [e for e in store.list_audit(500)["items"] if e["action"] == "source.gate_passed"]
    assert {e["details"]["basis"] for e in passed} == {"attested", "own_generated"}


# ---------------------------------------------------------------------------------------------- D-001
def test_upload_rejects_malformed_and_truncated_audio_and_stores_sha256(env):
    import hashlib
    app, d = env
    cl = local(app)
    good = wav_bytes(2.0)
    flac = wav_bytes(2.0, fmt="FLAC")
    for name, data in (("junk.wav", os.urandom(4096)), ("junk.mp3", os.urandom(4096)), ("empty.wav", b""),
                       ("trunc.wav", good[: len(good) // 2]), ("trunc.flac", flac[: len(flac) // 2])):
        r = cl.post("/api/tracks/upload", files={"audio": (name, data, "application/octet-stream")})
        assert r.status_code == 400, (name, r.status_code, r.text)
        assert "rejected" in r.json()["detail"]
    assert db.list_tracks(None) == []
    assert not list((d / "files" / "upload").glob("*.*"))  # nothing left on disk
    r = cl.post("/api/tracks/upload", files={"audio": ("ok.wav", good, "audio/wav")})
    assert r.status_code == 200
    p = r.json()["params"]
    assert p["sha256"] == hashlib.sha256(good).hexdigest() and p["sample_rate"] == 16000
    assert abs(r.json()["duration_ms"] - 2000) < 5


def test_job_reference_audio_is_decode_checked(env):
    app, _ = env
    cl = local(app)
    r = cl.post("/api/jobs", data=spec({"prompt": "x"}), files={"audio": ("ref.wav", os.urandom(2048), "audio/wav")},
                headers=UI)
    assert r.status_code == 400 and "reference audio rejected" in r.json()["detail"]


# ---------------------------------------------------------------------------------------------- D-C2
def test_destructive_library_actions_are_audited(env):
    app, d = env
    cl = local(app)
    a, b = gen_track(d), gen_track(d, "yue2")
    assert cl.delete(f"/api/tracks/{a}").status_code == 200
    assert cl.post("/api/tracks/bulk", json={"ids": [a], "action": "restore"}, headers={"X-L23-Actor": "mcp"}).status_code == 200
    assert cl.post("/api/tracks/bulk", json={"ids": [a, b], "action": "trash"}).status_code == 200
    assert cl.post("/api/tracks/trash/empty").status_code == 200
    cid = cl.post("/api/collections", json={"name": "c"}).json()["id"]
    assert cl.delete(f"/api/collections/{cid}").status_code == 200
    pid = cl.post("/api/projects", json={"name": "p", "data": {}}).json()["id"]
    assert cl.delete(f"/api/projects/{pid}").status_code == 200
    items = store.list_audit(500)["items"]
    acts = [e["action"] for e in items]
    for want in ("library.track_trash", "library.bulk_restore", "library.bulk_trash", "library.trash_empty",
                 "library.collection_delete", "library.project_delete"):
        assert want in acts, (want, acts)
    assert next(e for e in items if e["action"] == "library.bulk_restore")["actor"] == "mcp"
    assert next(e for e in items if e["action"] == "library.track_trash")["actor"] == "ui"
    assert store.verify_audit_chain()["ok"]
