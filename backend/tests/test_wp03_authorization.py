"""WP-03 independent negative tests: backend authorization enforcement for audio / voice / export routes.

Written from the requirement (docs/AUTHORIZATION_ENFORCEMENT.md), not from the implementation: for every kind of route
that takes audio or produces an export, a request with MISSING, EXPIRED, REVOKED or MISMATCHED rights is refused with
HTTP 403 and a stable code (RIGHTS_REQUIRED = missing / untrusted / mismatch / path-in-body, CONSENT_REVOKED = revoked
or expired), a POSITIVE CONTROL passes the gate, and the bypass attempts (forged Origin, replayed session, path in the
body, MCP actor with the secret, direct API call) fail. Synthetic sine fixtures only: no engine, no GPU, no AI claim.
"""
from __future__ import annotations

import io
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

from app import db, gen_queue, midi  # noqa: E402
from app.api import routes_proxy, routes_yue2_upload  # noqa: E402
from app.api.routes_engines import router as engines_router  # noqa: E402
from app.api.routes_jobs import router as jobs_router  # noqa: E402
from app.api.routes_lora_dataset import router as lora_router  # noqa: E402
from app.api.routes_midi import router as midi_router  # noqa: E402
from app.api.routes_stems import router as stems_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import proxy_gate, register_l23, source_rights, store, trust, voice, wiring  # noqa: E402
from app.l23.errors import L23Error  # noqa: E402

SECRET = "wp03-session-secret"
UI = {trust.UI_SESSION_HEADER: SECRET}
MCP = {"X-L23-Actor": "mcp"}
HOLDER = {"basis": "attested", "attested": True, "holder": "Fake Holder"}


def wav_bytes(seconds=1.0, sr=16000) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def decl(d: dict) -> dict:
    return {source_rights.DECL_HEADER: json.dumps(d)}


@pytest.fixture()
def env(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="wp03_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    trust.reset_for_tests(SECRET)
    proxy_gate.reset_for_tests()
    app = FastAPI()
    for r in (jobs_router, tracks_router, stems_router, midi_router, engines_router, lora_router,
              routes_yue2_upload.router, routes_proxy.router):
        app.include_router(r)
    register_l23(app)
    yield app, d
    trust.reset_for_tests(None)
    if db._db is not None:
        db._db.close()


def local(app):
    return TestClient(app, client=("127.0.0.1", 50123))


def gen_track(d: Path, model="ace_step") -> int:
    p = d / f"gen_{model}_{len(list(d.glob('gen_*')))}.wav"
    p.write_bytes(wav_bytes())
    return db.insert_track(model=model, title="g", lyrics="", seed=None, duration_ms=1000, wall_ms=None, params={},
                           audio_path=p, abc_path=None)


def upload_track(cl) -> int:
    return cl.post("/api/tracks/upload", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}).json()["id"]


def spec(req, engine="ace_step", save=None):
    return {"spec": json.dumps({"engine": engine, "batch": [{"request": req, "takes": 1,
                                                             "save": save or {"title": "t"}}]})}


def code(r):
    return r.json()["error"]["code"]


def audit_actions():
    return [e["action"] for e in store.list_audit(500)["items"]]


def later(monkeypatch, hours):
    monkeypatch.setattr(source_rights, "_now", lambda: datetime.now(timezone.utc) + timedelta(hours=hours))


def soon(hours=1):
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


# ================================================================ 1. job routes: ACE Music cover / retake / from a song
def test_ace_music_cover_of_uploaded_track_needs_rights_and_own_track_passes(env):
    app, d = env
    cl = local(app)
    up, gid = upload_track(cl), gen_track(d, "ace_music")
    r = cl.post("/api/jobs", data=spec({"caption": "x", "cover_of": up}, "ace_music"))
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"                      # missing
    assert cl.post("/api/jobs", data=spec({"caption": "x"}, "ace_music", {"cover_of": up})).status_code == 403  # in save too
    assert cl.post("/api/jobs", data=spec({"caption": "x", "cover_of": gid}, "ace_music")).status_code == 200  # positive control


def test_ace_music_retake_of_uploaded_track_is_refused(env):
    app, d = env
    cl = local(app)
    up = upload_track(cl)
    r = cl.post("/api/jobs", data=spec({"caption": "x", "retake": {"track_id": up, "seconds": 5}}, "ace_music"))
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    gid = gen_track(d, "ace_music")
    assert cl.post("/api/jobs", data=spec({"caption": "x", "retake": {"track_id": gid, "seconds": 5}},
                                          "ace_music")).status_code == 200


def test_cover_of_uploaded_track_passes_only_with_valid_attestation(env, monkeypatch):
    app, d = env
    cl = local(app)
    up = upload_track(cl)
    body = lambda: cl.post("/api/jobs", data=spec({"caption": "x", "cover_of": up}, "ace_music"))  # noqa: E731
    assert body().status_code == 403
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True,
                                                   "expires_at": soon(1)}, headers=UI).status_code == 200
    assert body().status_code == 200                                                  # valid attestation: positive control
    later(monkeypatch, 3)                                                             # expired
    r = body()
    assert r.status_code == 403 and code(r) == "CONSENT_REVOKED"


# ================================================================ 2. Stable Audio editor panels / reference audio
@pytest.mark.parametrize("engine,req", [("stable_audio", {"prompt": "x"}), ("ace_step", {"prompt": "x"}),
                                        ("yue2", {"prompt": "x"})])
def test_reference_audio_upload_without_declaration_is_refused(env, engine, req):
    app, _ = env
    cl = local(app)
    r = cl.post("/api/jobs", data=spec(req, engine), files={"audio": ("ref.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    assert db.list_jobs_for_view("1970-01-01T00:00:00Z") == []


@pytest.mark.parametrize("task", ["a2a", "inpaint"])
def test_stable_audio_editor_task_without_declaration_is_refused(env, task):
    app, _ = env
    r = local(app).post("/api/jobs", data=spec({"prompt": "x", "task": task}, "stable_audio"))
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"


def test_stable_audio_context_audio_positive_control_needs_trusted_attestation(env):
    app, _ = env
    cl = local(app)
    req = {"prompt": "x", "source_rights": HOLDER}
    files = {"audio": ("ctx.wav", wav_bytes(), "audio/wav")}
    assert cl.post("/api/jobs", data=spec(req, "stable_audio"), files=files).status_code == 403   # no session header
    assert cl.post("/api/jobs", data=spec(req, "stable_audio"), files=files, headers=UI).status_code == 200


# ================================================================ 3. expired / revoked / mismatched / reused declarations
def test_expired_inline_attestation_is_refused_at_submit_and_at_start(env, monkeypatch):
    app, _ = env
    cl = local(app)
    files = {"audio": ("ref.wav", wav_bytes(), "audio/wav")}
    past = {**HOLDER, "expires_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()}
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "source_rights": past}), files=files, headers=UI)
    assert r.status_code == 403 and code(r) == "CONSENT_REVOKED"
    live = {"prompt": "x", "task_type": "cover", "source_rights": {**HOLDER, "expires_at": soon(1)}}
    r = cl.post("/api/jobs", data=spec(live), files=files, headers=UI)
    assert r.status_code == 200
    jid = r.json()["jobs"][0]["id"]
    assert wiring.start_gate(jid, live, has_audio=True)["task_type"] == "cover"       # still valid now
    later(monkeypatch, 2)                                                             # lapses before the job starts
    with pytest.raises(gen_queue.JobError) as ei:
        wiring.start_gate(jid, live, has_audio=True)
    assert str(ei.value).startswith("CONSENT_REVOKED")
    assert "job.start_blocked" in audit_actions()


def test_revoked_track_attestation_blocks_new_jobs_exports_stems_midi_and_cancels_queued(env):
    app, d = env
    cl = local(app)
    up = upload_track(cl)
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True},
                   headers=UI).status_code == 200
    assert cl.get(f"/api/tracks/{up}/download").status_code == 200
    jid = cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up}, "yue2")).json()["jobs"][0]["id"]
    assert db.get_job(jid)["status"] == "queued"
    r = cl.post("/api/l23/source-rights/revoke", json={"track_id": up})
    assert r.status_code == 200 and jid in r.json()["jobs_to_cancel"] and jid in r.json()["jobs_cancelled"]
    assert db.get_job(jid)["status"] == "cancelled"
    for resp in (cl.get(f"/api/tracks/{up}/download"), cl.post(f"/api/tracks/{up}/stems"),
                 cl.post(f"/api/tracks/{up}/midi/{midi.FULL_SOURCE}"), cl.get(f"/api/tracks/{up}/midi/{midi.FULL_SOURCE}"),
                 cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up}, "yue2"))):
        assert resp.status_code == 403 and code(resp) == "CONSENT_REVOKED", resp.text
    acts = audit_actions()
    assert "source.revoked" in acts and "source.revoke_cancel_jobs" in acts and "source.blocked" in acts


def test_revoke_blocks_a_job_that_was_already_submitted_when_it_starts(env):
    app, _ = env
    cl = local(app)
    up = upload_track(cl)
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True}, headers=UI)
    req = {"prompt": "x", "continue_from": up}
    jid = cl.post("/api/jobs", data=spec(req, "yue2")).json()["jobs"][0]["id"]
    source_rights.revoke_track(up)                                                    # revoked behind the queue's back
    with pytest.raises(gen_queue.JobError) as ei:
        wiring.start_gate(jid, req)
    assert str(ei.value).startswith("CONSENT_REVOKED")


def test_declaration_for_another_track_is_a_mismatch_and_attestation_is_not_reusable(env):
    app, d = env
    cl = local(app)
    a, b = gen_track(d), gen_track(d)
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "task_type": "cover", "continue_from": b,
                                        "source_rights": {"basis": "own_generated", "track_id": a}}))
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED" and "mismatch" in r.json()["error"]["message"]
    up1, up2 = upload_track(cl), upload_track(cl)
    cl.post("/api/l23/source-rights", json={"track_id": up1, "holder": "Fake Holder", "attested": True}, headers=UI)
    assert cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up1}, "yue2")).status_code == 200
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up2}, "yue2"))  # up1's attestation is not up2's
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up2, "source_rights": {**HOLDER, "track_id": up1}},
                                       "yue2"), headers=UI)
    assert r.status_code == 403 and "mismatch" in r.json()["error"]["message"]


def test_own_generated_declaration_cannot_cover_an_uploaded_second_source(env):
    app, d = env
    cl = local(app)
    gid, up = gen_track(d, "ace_music"), upload_track(cl)
    r = cl.post("/api/jobs", data=spec({"caption": "x", "cover_of": up,
                                        "source_rights": {"basis": "own_generated", "track_id": gid}}, "ace_music"))
    assert r.status_code == 403


# ================================================================ 4. bypass attempts
@pytest.mark.parametrize("key", ["src_audio_path", "reference_audio_path", "audio_path", "init_audio", "source_audio"])
def test_path_in_body_is_refused_even_with_valid_rights(env, key):
    app, d = env
    cl = local(app)
    gid = gen_track(d)
    req = {"prompt": "x", key: "C:/Users/someone/private/take.wav",
           "source_rights": {"basis": "own_generated", "track_id": gid}}
    r = cl.post("/api/jobs", data=spec(req))
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED" and "path" in r.json()["error"]["message"]


def test_nested_path_in_body_is_refused(env):
    app, _ = env
    r = local(app).post("/api/jobs", data=spec({"prompt": "x", "extra": {"deep": {"src_audio_path": "/etc/x.wav"}}}))
    assert r.status_code == 403


def test_forged_or_replayed_session_cannot_attest(env):
    app, _ = env
    cl = local(app)
    files = {"audio": ("ref.wav", wav_bytes(), "audio/wav")}
    req = spec({"prompt": "x", "source_rights": HOLDER})
    assert cl.post("/api/jobs", data=req, files=files, headers={trust.UI_SESSION_HEADER: "guess"}).status_code == 403
    assert cl.post("/api/jobs", data=req, files=files, headers={trust.UI_SESSION_HEADER: "1"}).status_code == 403
    assert cl.post("/api/jobs", data=req, files=files, headers=UI).status_code == 200      # positive control
    trust.reset_for_tests("a-new-backend-process-secret")                                  # backend restarted
    assert cl.post("/api/jobs", data=req, files=files, headers=UI).status_code == 403      # old secret replayed


def test_session_bootstrap_refuses_foreign_origin_and_non_loopback_peer(env):
    app, _ = env
    cl = local(app)
    assert cl.post("/api/l23/ui-session", headers={"Origin": "https://evil.example"}).status_code == 403
    assert cl.post("/api/l23/ui-session").status_code == 403                                # no Origin at all
    assert TestClient(app, client=("10.1.2.3", 5)).post("/api/l23/ui-session",
                                                        headers={"Origin": "http://127.0.0.1:8000"}).status_code == 403
    r = cl.post("/api/l23/ui-session", headers={"Origin": "http://127.0.0.1:8000"})
    assert r.status_code == 200 and r.json()["secret"] == SECRET                            # the loopback UI gets it


def test_mcp_actor_cannot_attest_even_with_the_secret_but_can_use_own_generated(env):
    app, d = env
    cl = local(app)
    files = {"audio": ("ref.wav", wav_bytes(), "audio/wav")}
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "source_rights": HOLDER}), files=files, headers={**UI, **MCP})
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    up = upload_track(cl)
    r = cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True}, headers={**UI, **MCP})
    assert r.status_code == 403                                                             # cannot self-attest a track
    gid = gen_track(d)
    r = cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": gid}, "yue2"), headers=MCP)
    assert r.status_code == 200                                                             # own_generated is allowed
    assert cl.post("/api/jobs", data=spec({"prompt": "x", "continue_from": up}, "yue2"), headers=MCP).status_code == 403


def test_mcp_cannot_bring_audio_into_the_library(env):
    app, _ = env
    cl = local(app)
    f = {"audio": ("a.wav", wav_bytes(), "audio/wav")}
    r = cl.post("/api/tracks/upload", files=f, headers=MCP)
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    r = cl.post("/api/tracks", data={"model": "ace_step", "title": "x"}, files=f, headers=MCP)  # cannot launder as generated
    assert r.status_code == 403
    assert cl.post("/api/tracks/upload", files=f).status_code == 200                       # the desktop UI can


def test_mcp_download_of_uploaded_track_follows_the_same_gate(env):
    app, _ = env
    cl = local(app)
    up = upload_track(cl)
    assert cl.get(f"/api/tracks/{up}/download", headers=MCP).status_code == 403
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True}, headers=UI)
    assert cl.get(f"/api/tracks/{up}/download", headers=MCP).status_code == 200            # already-attested record is usable


# ================================================================ 5. sync routes and engine proxies
def test_transcribe_upload_needs_declaration(env):
    app, _ = env
    cl = local(app)
    f = {"file": ("song.wav", wav_bytes(), "audio/wav")}
    r = cl.post("/api/engines/ace_music/transcribe", files=f)
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    r = cl.post("/api/engines/ace_music/transcribe", files=f, headers=decl(HOLDER))        # declared but no session
    assert r.status_code == 403
    r = cl.post("/api/engines/ace_music/transcribe", files=f, headers={**decl(HOLDER), **UI, **MCP})
    assert r.status_code == 403
    expired = {**HOLDER, "expires_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()}
    r = cl.post("/api/engines/ace_music/transcribe", files=f, headers={**decl(expired), **UI})
    assert r.status_code == 403 and code(r) == "CONSENT_REVOKED"
    r = cl.post("/api/engines/ace_music/transcribe", files=f, headers={**decl(HOLDER), **UI})
    assert r.status_code != 403                                                             # positive control: past the gate
    assert "source.rights_recorded" in audit_actions()


def test_lora_dataset_upload_needs_a_trusted_attestation(env):
    app, d = env
    cl = local(app)
    files = [("files", ("a.wav", wav_bytes(), "audio/wav"))]
    assert cl.post("/api/lora-dataset/upload", data={"dataset_name": "x"}, files=files).status_code == 403
    gid = gen_track(d)
    own = decl({"basis": "own_generated", "track_id": gid})
    assert cl.post("/api/lora-dataset/upload", data={"dataset_name": "x"}, files=files, headers={**own, **UI}).status_code == 403
    assert cl.post("/api/lora-dataset/upload", data={"dataset_name": "x"}, files=files, headers=decl(HOLDER)).status_code == 403


@pytest.mark.parametrize("prefix,path,kw", [
    ("ace", "release_task", {"files": {"ctx_audio": ("c.wav", wav_bytes(), "audio/wav")}, "data": {"prompt": "x"}}),
    ("ace", "release_task", {"json": {"prompt": "x", "task_type": "cover"}}),
    ("ace", "release_task", {"json": {"prompt": "x", "src_audio_path": "C:/private/a.wav"}}),
    ("ace", "v1/dataset/scan", {"json": {"audio_dir": "datasets/x"}}),
    ("ace", "v1/training/start", {"json": {"tensor_dir": "x"}}),
    ("sa3", "v1/jobs", {"files": {"audio": ("c.wav", wav_bytes(), "audio/wav")}, "data": {"prompt": "x"}}),
    ("sa3", "v1/jobs", {"data": {"prompt": "x", "task": "inpaint"}}),
    ("sa3cpu", "v1/jobs", {"files": {"audio": ("c.wav", wav_bytes(), "audio/wav")}, "data": {"prompt": "x"}}),
    ("yue2", "v1/ui/upload", {"content": wav_bytes(), "headers": {"Content-Type": "audio/wav"}}),
    ("yue2", "v1/tasks/run", {"json": {"model": "m", "request": {"audio": "C:/private/a.wav"}}}),
    ("acemusic", "api/sessions", {"json": {"caption": "x", "reference_audio": "C:/a.wav"}}),
])
def test_engine_proxy_audio_calls_are_refused_without_rights(env, prefix, path, kw):
    app, _ = env
    r = local(app).post(f"/api/{prefix}/{path}", **kw)
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", r.text


def test_engine_proxy_positive_controls_pass_the_gate(env):
    app, d = env
    cl = local(app)
    # text-only calls are not source-taking: the gate lets them through (503 = the engine is not running here)
    assert cl.post("/api/ace/release_task", json={"prompt": "a calm piano", "task_type": "text2music"}).status_code in (502, 503)
    assert cl.post("/api/sa3/v1/jobs", data={"prompt": "rain"}).status_code in (502, 503)
    # with a trusted attestation the audio call passes the gate
    r = cl.post("/api/sa3/v1/jobs", files={"audio": ("c.wav", wav_bytes(), "audio/wav")}, data={"prompt": "x"},
                headers={**decl(HOLDER), **UI})
    assert r.status_code in (502, 503)
    assert cl.post("/api/ace/release_task", files={"ctx_audio": ("c.wav", wav_bytes(), "audio/wav")},
                   data={"prompt": "x"}, headers={**decl(HOLDER), **UI}).status_code in (502, 503)
    # the same call from the MCP actor, or with a forged / absent session, does not
    assert cl.post("/api/sa3/v1/jobs", files={"audio": ("c.wav", wav_bytes(), "audio/wav")}, data={"prompt": "x"},
                   headers={**decl(HOLDER), **UI, **MCP}).status_code == 403
    assert cl.post("/api/sa3/v1/jobs", files={"audio": ("c.wav", wav_bytes(), "audio/wav")}, data={"prompt": "x"},
                   headers={**decl(HOLDER), trust.UI_SESSION_HEADER: "forged"}).status_code == 403
    gid = gen_track(d)
    assert cl.post("/api/sa3/v1/jobs", files={"audio": ("c.wav", wav_bytes(), "audio/wav")}, data={"prompt": "x"},
                   headers=decl({"basis": "own_generated", "track_id": gid})).status_code in (502, 503)


def test_engine_proxy_declaration_with_expiry_and_mismatch(env, monkeypatch):
    app, d = env
    cl = local(app)
    f = {"files": {"audio": ("c.wav", wav_bytes(), "audio/wav")}, "data": {"prompt": "x"}}
    live = decl({**HOLDER, "expires_at": soon(1)})
    assert cl.post("/api/sa3/v1/jobs", headers={**live, **UI}, **f).status_code in (502, 503)
    later(monkeypatch, 3)
    r = cl.post("/api/sa3/v1/jobs", headers={**live, **UI}, **f)
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    bad = decl({"basis": "own_generated", "track_id": upload_track(cl)})          # an uploaded file cannot be 'own_generated'
    assert cl.post("/api/sa3/v1/jobs", headers=bad, **f).status_code == 403
    assert cl.post("/api/sa3/v1/jobs", headers={source_rights.DECL_HEADER: "{not json"}, **f).status_code in (400, 403)


def test_yue2_audio_path_must_come_from_a_declared_upload(env):
    app, _ = env
    cl = local(app)
    r = cl.post("/api/yue2/v1/tasks/run", json={"model": "m", "request": {"audio": "C:/Users/x/private.wav"}})
    assert r.status_code == 403
    # a path the backend issued for a declared upload is accepted (and re-checked each time)
    proxy_gate._issued["c:/issued/upload.wav"] = {**HOLDER, "_sha256": None}
    r = cl.post("/api/yue2/v1/tasks/run", json={"model": "m", "request": {"audio": "C:\\issued\\upload.wav"}})
    assert r.status_code in (502, 503)                                                              # past the gate
    r = cl.post("/api/yue2/v1/tasks/run", json={"model": "m", "request": {"audio": "C:/issued/upload.wav"}}, headers=MCP)
    assert r.status_code == 403                                                              # attested record, MCP actor
    proxy_gate._issued["c:/issued/old.wav"] = {**HOLDER, "expires_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
                                               "_sha256": None}
    r = cl.post("/api/yue2/v1/tasks/run", json={"model": "m", "request": {"audio": "C:/issued/old.wav"}})
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"


def test_revoking_an_uploaded_file_by_sha256_blocks_it(env):
    app, _ = env
    cl = local(app)
    data = wav_bytes()
    import hashlib
    sha = hashlib.sha256(data).hexdigest()
    f = {"files": {"audio": ("c.wav", data, "audio/wav")}, "data": {"prompt": "x"}}
    assert cl.post("/api/sa3/v1/jobs", headers={**decl(HOLDER), **UI}, **f).status_code in (502, 503)
    assert cl.post("/api/l23/source-rights/revoke", json={"sha256": sha}).status_code == 200
    r = cl.post("/api/sa3/v1/jobs", headers={**decl(HOLDER), **UI}, **f)
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    assert cl.post("/api/l23/source-rights/revoke", json={"sha256": "zz"}).status_code == 400
    assert cl.post("/api/l23/source-rights/revoke", json={}).status_code == 400


# ================================================================ 6. exports and downloads of imported audio
def test_download_stems_midi_expire_with_the_attestation(env, monkeypatch):
    app, _ = env
    cl = local(app)
    up = upload_track(cl)
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True,
                                            "expires_at": soon(1)}, headers=UI)
    assert cl.get(f"/api/tracks/{up}/download").status_code == 200
    later(monkeypatch, 2)
    r = cl.get(f"/api/tracks/{up}/download")
    assert r.status_code == 403 and code(r) == "CONSENT_REVOKED"
    assert cl.post(f"/api/tracks/{up}/stems").status_code == 403
    assert cl.get(f"/api/l23/source-rights/{up}").json()["state"] == "expired"


def test_attestation_with_a_past_expiry_is_refused_and_reattesting_after_revoke_works(env):
    app, _ = env
    cl = local(app)
    up = upload_track(cl)
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    r = cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True, "expires_at": past}, headers=UI)
    assert r.status_code == 400
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True, "expires_at": "tomorrow"},
                   headers=UI).status_code == 400
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True}, headers=UI)
    cl.post("/api/l23/source-rights/revoke", json={"track_id": up})
    assert cl.get(f"/api/tracks/{up}/download").status_code == 403
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True}, headers=UI)  # deliberate again
    assert cl.get(f"/api/tracks/{up}/download").status_code == 200


def test_only_uploaded_tracks_can_have_an_attestation_revoked(env):
    app, d = env
    cl = local(app)
    assert cl.post("/api/l23/source-rights/revoke", json={"track_id": gen_track(d)}).status_code == 400
    assert cl.post("/api/l23/source-rights/revoke", json={"track_id": 424242}).status_code == 404


# ================================================================ 7. voice conversion / training
def _asset(source="upload", sha="a" * 64, prov=None):
    return {"source": source, "sha256": sha, "provenance": json.dumps(prov or {})}


def test_voice_jobs_are_trusted_ui_only(env):
    app, _ = env
    cl = local(app)
    body = {"kind": "voice_convert", "voice_profile_id": "p", "purpose": "render", "params": {}}
    for h in ({}, {trust.UI_SESSION_HEADER: "forged"}, {**UI, **MCP}):
        r = cl.post("/api/l23/voice/jobs", json=body, headers=h)
        assert r.status_code == 403 and "trusted desktop UI" in r.json()["error"]["message"]
    r = cl.post("/api/l23/voice/jobs", json=body, headers=UI)                                # past the trust gate
    assert "trusted desktop UI" not in r.text
    r = cl.post("/api/l23/voice/profiles/p/assets/from-library", json={"track_id": 1, "role": "train"}, headers=MCP)
    assert r.status_code == 403 and "trusted desktop UI" in r.json()["error"]["message"]
    assert "voice.denied" in audit_actions()


def test_voice_guide_recording_source_rights(env):
    app, d = env
    cl = local(app)
    live = _asset("mic")
    assert voice.source_gate(live) is None                                                   # recorded live: no gate
    upl = _asset("upload", "b" * 64)
    with pytest.raises(L23Error) as ei:
        voice.source_gate(upl)                                                               # missing
    assert ei.value.code.value == "RIGHTS_REQUIRED"
    with pytest.raises(L23Error):
        voice.source_gate(upl, HOLDER, trusted=False)                                        # not trusted (MCP / bare API)
    with pytest.raises(L23Error) as ei:
        voice.source_gate(upl, {"basis": "own_generated", "track_id": gen_track(d)}, trusted=True)
    assert ei.value.code.value == "RIGHTS_REQUIRED"                                          # uploads cannot be 'own_generated'
    with pytest.raises(L23Error) as ei:
        voice.source_gate(upl, {**HOLDER, "expires_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()}, True)
    assert ei.value.code.value == "CONSENT_REVOKED"                                          # expired
    assert voice.source_gate(upl, HOLDER, trusted=True)["basis"] == "attested"               # positive control (recorded)
    assert voice.source_gate(upl, at_start=True)["basis"] == "attested"                      # still valid at start
    source_rights.revoke_audio("b" * 64)
    with pytest.raises(L23Error) as ei:
        voice.source_gate(upl, at_start=True)                                                # revoked before start
    assert ei.value.code.value == "CONSENT_REVOKED"


def test_voice_guide_from_library_follows_the_track_record(env):
    app, d = env
    cl = local(app)
    own, up = gen_track(d), upload_track(cl)
    assert voice.source_gate(_asset("library", prov={"track_id": own}))["basis"] == "own_generated"
    with pytest.raises(L23Error):
        voice.source_gate(_asset("library", prov={"track_id": up}), at_start=True)
    source_rights.attest_track(up, "Fake Holder")
    assert voice.source_gate(_asset("library", prov={"track_id": up}), at_start=True)["basis"] == "attested"
    source_rights.revoke_track(up)
    with pytest.raises(L23Error) as ei:
        voice.source_gate(_asset("library", prov={"track_id": up}), at_start=True)
    assert ei.value.code.value == "CONSENT_REVOKED"


# ================================================================ 8. the reusable gate API (mashup and others call it)
def test_require_source_rights_api(env):
    app, d = env
    cl = local(app)
    up, own = upload_track(cl), gen_track(d)
    req = source_rights.require_source_rights
    with pytest.raises(L23Error) as ei:
        req(None, kind="mashup", trusted=True)
    assert ei.value.code.value == "RIGHTS_REQUIRED"                                          # missing
    assert req(None, kind="mashup", trusted=False, track_id=own)["basis"] == "own_generated"  # derived from the track record
    with pytest.raises(L23Error):
        req(None, kind="mashup", trusted=True, track_id=up)                                  # uploaded, not attested
    with pytest.raises(L23Error) as ei:
        req({"basis": "own_generated", "track_id": own}, kind="mashup", trusted=True, track_id=up)
    assert "mismatch" in ei.value.message                                                    # declaration for another track
    with pytest.raises(L23Error):
        req({**HOLDER, "track_id": up}, kind="mashup", trusted=True, track_id=up, expected_holder="Someone Else")
    assert req({**HOLDER, "track_id": up}, kind="mashup", trusted=True, track_id=up,
               expected_holder="fake holder")["basis"] == "attested"                         # positive control
    source_rights.revoke_track(up)
    with pytest.raises(L23Error) as ei:
        req({**HOLDER, "track_id": up}, kind="mashup", trusted=True, track_id=up)
    assert ei.value.code.value == "CONSENT_REVOKED"                                          # revoked
    acts = audit_actions()
    assert "source.blocked" in acts and "source.rights_recorded" in acts and "source.revoked" in acts


def test_every_denial_and_grant_is_in_the_hash_chained_audit_log(env):
    app, d = env
    cl = local(app)
    up = upload_track(cl)
    cl.get(f"/api/tracks/{up}/download")                                                     # denied
    cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True}, headers=UI)  # grant
    cl.get(f"/api/tracks/{up}/download")                                                     # passed
    cl.post("/api/l23/source-rights/revoke", json={"track_id": up})                          # revoke
    acts = audit_actions()
    for a in ("source.blocked", "source.rights_recorded", "source.gate_passed", "source.revoked"):
        assert a in acts
    assert store.verify_audit_chain()["ok"] is True
