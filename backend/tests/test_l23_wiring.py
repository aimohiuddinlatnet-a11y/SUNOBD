"""L23 rights wired into job submit / worker start / revoke. Fake fixtures, no engine, no GPU, temp data dir."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-l23wiring-"))
os.environ["REMIQORA_DATA_DIR"] = str(_TMP / "data")
os.environ["REMIQORA_LOG_DIR"] = str(_TMP / "logs")
os.environ["ACE_STEP_OFFLOAD_DIT"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, gen_queue  # noqa: E402
from app.api.routes_jobs import router as jobs_router  # noqa: E402
from app.l23 import register_l23, store  # noqa: E402

NOW = datetime.now(timezone.utc)


@pytest.fixture()
def client(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23w_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    app = FastAPI()
    app.include_router(jobs_router)
    register_l23(app)
    yield TestClient(app)
    if db._db is not None:
        db._db.close()


def profile(purposes=("render",), projects=("*",), expires=None):
    c = store.create_consent("Fake Person", "self", list(purposes), list(projects), False, expires)
    store.review_consent(c["id"], "approve", "fake-reviewer", now=NOW - timedelta(days=1))
    return c, store.create_voice_profile("fake voice", "owner", c["id"], "v1")


def spec(extra=None, title="t"):
    req = {"prompt": "x"}
    req.update(extra or {})
    return {"spec": json.dumps({"engine": "ace_step", "batch": [{"request": req, "takes": 1,
                                                                 "save": {"title": title}}]})}


def run_job(job_id):
    """Run the real worker path (_run_one -> _execute) with the engine start and runner faked."""
    ran = []

    async def ensure(self, cur, overrides=None):
        pass

    async def runner(self, cur, row, request, save):
        ran.append(request)

    q = gen_queue.GenQueue()
    orig_e, orig_r = gen_queue.GenQueue._ensure_engine, gen_queue._RUNNERS["ace_step"]
    gen_queue.GenQueue._ensure_engine = ensure
    gen_queue._RUNNERS["ace_step"] = runner
    try:
        asyncio.run(q._run_one(db.get_job(job_id)))
    finally:
        gen_queue.GenQueue._ensure_engine = orig_e
        gen_queue._RUNNERS["ace_step"] = orig_r
    return ran


def actions():
    return [e["action"] for e in store.list_audit(100)["items"]]


def test_no_voice_no_key_unaffected(client):
    r = client.post("/api/jobs", data=spec())
    assert r.status_code == 200
    jid = r.json()["jobs"][0]["id"]
    ran = run_job(jid)
    assert ran == [{"prompt": "x"}]
    assert db.get_job(jid)["status"] == "done"
    assert not [a for a in actions() if a.startswith("job.")]


def test_voice_ok_submit_and_start_strips_fields(client):
    _, p = profile()
    r = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"]}))
    assert r.status_code == 200
    jid = r.json()["jobs"][0]["id"]
    assert "job.submit" in actions()
    assert run_job(jid) == [{"prompt": "x"}]  # voice fields never reach the engine
    assert db.get_job(jid)["status"] == "done"


def test_revoke_after_queue_before_start_blocks(client):
    c, p = profile()
    jid = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"]})).json()["jobs"][0]["id"]
    # revoke WITHOUT the endpoint's cancel: only the start-time check can stop it
    from app.l23 import rights
    assert rights.revoke(c["id"]) == [jid]
    assert run_job(jid) == []
    row = db.get_job(jid)
    assert row["status"] == "failed" and row["error"].startswith("CONSENT_REVOKED")
    assert "job.start_blocked" in actions()


def test_revoke_endpoint_cancels_queued(client):
    c, p = profile()
    jid = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"]})).json()["jobs"][0]["id"]
    other = client.post("/api/jobs", data=spec(title="other")).json()["jobs"][0]["id"]
    r = client.post(f"/api/l23/consents/{c['id']}/revoke")
    assert r.status_code == 200 and r.json()["jobs_to_cancel"] == [jid] and r.json()["jobs_cancelled"] == [jid]
    assert db.get_job(jid)["status"] == "cancelled"
    assert db.get_job(other)["status"] == "queued"
    assert "consent.revoke_cancel_jobs" in actions()


def test_revoke_endpoint_flags_running(client):
    c, p = profile()
    jid = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"]})).json()["jobs"][0]["id"]
    assert db.mark_job_running(jid)
    client.post(f"/api/l23/consents/{c['id']}/revoke")
    assert db.get_job(jid)["cancel_requested"] == 1 or db.get_job(jid)["status"] == "cancelled"


def test_expired_blocked_at_submit_typed(client):
    past = (NOW - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _, p = profile(expires=past)
    r = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"]}))
    assert r.status_code >= 400 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    assert db.list_active_jobs("ace_step") == []
    assert "job.submit_blocked" in actions()


def test_purpose_mismatch(client):
    _, p = profile(purposes=("render",))
    r = client.post("/api/jobs", data=spec({"voice_profile_id": p["id"], "purpose": "training"}))
    assert r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert db.list_active_jobs("ace_step") == []


def test_unknown_profile_rights_required(client):
    r = client.post("/api/jobs", data=spec({"voice_profile_id": "nope"}))
    assert r.json()["error"]["code"] == "RIGHTS_REQUIRED"


def test_duplicate_submit_same_key_returns_original(client):
    h = {"Idempotency-Key": "k1"}
    a = client.post("/api/jobs", data=spec(), headers=h).json()["jobs"]
    b = client.post("/api/jobs", data=spec(), headers=h).json()["jobs"]
    assert [j["id"] for j in a] == [j["id"] for j in b]
    assert len(db.list_active_jobs("ace_step")) == 1


def test_same_key_different_payload_rejected(client):
    h = {"Idempotency-Key": "k2"}
    client.post("/api/jobs", data=spec(), headers=h)
    r = client.post("/api/jobs", data=spec(title="different"), headers=h)
    assert r.json()["error"]["code"] == "INVALID_INPUT"
    assert len(db.list_active_jobs("ace_step")) == 1


def test_no_key_two_submits_two_jobs(client):
    client.post("/api/jobs", data=spec())
    client.post("/api/jobs", data=spec())
    assert len(db.list_active_jobs("ace_step")) == 2
