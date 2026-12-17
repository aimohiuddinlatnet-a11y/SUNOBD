"""L23 rights, consent, audit chain, idempotency and redaction. Fake fixtures only; temp DB per test."""
from __future__ import annotations

import logging
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.l23 import ErrorCode, L23Error, register_l23, rights, store  # noqa: E402
from app.l23.errors import RedactingFilter, redact, redact_text  # noqa: E402

NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def fresh(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="l23test_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    yield
    if db._db is not None:
        db._db.close()


def approved_profile(purposes=("render",), projects=("proj-1",), expires=None, commercial=False):
    c = store.create_consent("Fake Person", "self", list(purposes), list(projects), commercial, expires)
    store.review_consent(c["id"], "approve", "fake-reviewer", now=NOW - timedelta(days=1))
    p = store.create_voice_profile("fake voice", "fake-owner", c["id"], "v1")
    return c, p


def code_of(fn, *a, **k):
    with pytest.raises(L23Error) as ei:
        fn(*a, **k)
    return ei.value.code


def test_schema_versioned(fresh):
    assert store.schema_version() == 2  # v2 = voice module tables (app/l23/voice.py)


def test_approved_ok(fresh):
    c, p = approved_profile()
    assert rights.check_voice_use(p["id"], "render", "proj-1", NOW)["id"] == c["id"]


def test_unreviewed_denied(fresh):
    c = store.create_consent("Fake Person", "self", ["render"], ["proj-1"])
    assert c["status"] == "pending"
    p = store.create_voice_profile("v", "o", c["id"])
    assert code_of(rights.check_voice_use, p["id"], "render", "proj-1", NOW) == ErrorCode.RIGHTS_REQUIRED


def test_rejected_denied(fresh):
    c = store.create_consent("Fake Person", "self", ["render"], ["proj-1"])
    store.review_consent(c["id"], "reject", "fake-reviewer")
    p = store.create_voice_profile("v", "o", c["id"])
    assert code_of(rights.check_voice_use, p["id"], "render", "proj-1", NOW) == ErrorCode.RIGHTS_REQUIRED


def test_cannot_review_twice_or_without_reviewer(fresh):
    c = store.create_consent("Fake Person", "self", ["render"], ["p"])
    assert code_of(store.review_consent, c["id"], "approve", "  ") == ErrorCode.INVALID_INPUT
    store.review_consent(c["id"], "approve", "r")
    assert code_of(store.review_consent, c["id"], "approve", "r") == ErrorCode.INVALID_INPUT


def test_non_self_needs_document(fresh):
    c = store.create_consent("Fake Person", "collaborator", ["render"], ["p"])
    assert code_of(store.review_consent, c["id"], "approve", "r") == ErrorCode.INVALID_INPUT
    assert store.review_consent(c["id"], "approve", "r", document_ref="DOC-FAKE-1")["status"] == "approved"


def test_expired(fresh):
    _, p = approved_profile(expires=(NOW - timedelta(seconds=1)).isoformat())
    assert code_of(rights.check_voice_use, p["id"], "render", "proj-1", NOW) == ErrorCode.CONSENT_REVOKED


def test_purpose_mismatch(fresh):
    _, p = approved_profile()
    assert code_of(rights.check_voice_use, p["id"], "training", "proj-1", NOW) == ErrorCode.RIGHTS_REQUIRED


def test_project_not_allowed(fresh):
    _, p = approved_profile()
    assert code_of(rights.check_voice_use, p["id"], "render", "other", NOW) == ErrorCode.RIGHTS_REQUIRED
    assert code_of(rights.check_voice_use, p["id"], "render", None, NOW) == ErrorCode.RIGHTS_REQUIRED


def test_commercial_flag(fresh):
    _, p = approved_profile(commercial=False)
    assert code_of(rights.check_voice_use, p["id"], "render", "proj-1", NOW, True) == ErrorCode.RIGHTS_REQUIRED


def test_revoked_and_race_between_check_and_use(fresh):
    c, p = approved_profile()
    rights.check_voice_use(p["id"], "render", "proj-1", NOW)  # submit-time check passes
    rights.revoke(c["id"])                                      # revoke lands before the engine call
    assert code_of(rights.check_voice_use, p["id"], "render", "proj-1", NOW) == ErrorCode.CONSENT_REVOKED
    assert store.get_voice_profile(p["id"])["status"] == "revoked"
    assert rights.revoke(c["id"]) == []  # idempotent


def test_revoke_returns_affected_jobs(fresh):
    c, p = approved_profile()
    cx = store.conn()
    cx.execute("INSERT INTO jobs (engine,status,request_json,created_at) VALUES ('e','queued',?,'t')",
               ('{"voice_profile_id": "%s"}' % p["id"],))
    cx.execute("INSERT INTO jobs (engine,status,request_json,created_at) VALUES ('e','done',?,'t')",
               ('{"voice_profile_id": "%s"}' % p["id"],))
    cx.execute("INSERT INTO jobs (engine,status,request_json,created_at) VALUES ('e','queued','{}','t')")
    cx.commit()
    assert rights.revoke(c["id"]) == [1]


def test_idempotency(fresh):
    req = {"purpose": "render", "seed": 1}
    assert store.record_idempotency("k1", req, "job-9") == {"status": "new", "job_id": "job-9"}
    again = store.record_idempotency("k1", dict(req), "job-10")
    assert again["status"] == "replay" and again["job_id"] == "job-9"
    assert code_of(store.record_idempotency, "k1", {"purpose": "render", "seed": 2}) == ErrorCode.INVALID_INPUT
    assert store.check_idempotency("k2", req)["status"] == "new"


def test_audit_chain_and_tamper(fresh):
    approved_profile()
    ok = store.verify_audit_chain()
    assert ok["ok"] and ok["count"] >= 3
    c = store.conn()
    # append-only triggers block casual edits
    with pytest.raises(Exception):
        c.execute("UPDATE audit_event SET actor='x' WHERE id=1")
    c.execute("DROP TRIGGER audit_event_no_update")
    c.execute("UPDATE audit_event SET actor='mallory' WHERE id=2")
    c.commit()
    bad = store.verify_audit_chain()
    assert not bad["ok"] and bad["first_bad_id"] == 2


def test_audit_deletion_detected(fresh):
    approved_profile()
    c = store.conn()
    c.execute("DROP TRIGGER audit_event_no_delete")
    c.execute("DELETE FROM audit_event WHERE id=2")
    c.commit()
    assert not store.verify_audit_chain()["ok"]


def test_redaction(fresh):
    d = redact({"lyrics": "la la secret song", "audio_path": r"C:\Users\fake\v.wav", "note": r"see D:\x\y.wav now",
                "hdr": "Bearer abcdef123456", "k": "hf_abcdefgh12345678", "posix": "at /home/fake/a.wav ok",
                "nested": [{"token": "zzz"}], "keep": "hello"})
    s = str(d)
    for leak in ("la la", "fake", "abcdef", "hf_abc", "zzz", "D:\\"):
        assert leak not in s
    assert d["keep"] == "hello"
    e = L23Error(ErrorCode.ENGINE_CRASH, r"crashed reading C:\Users\fake\x.wav with token=abc123")
    assert "fake" not in e.message and "abc123" not in e.message
    rec = logging.LogRecord("t", logging.INFO, "f", 1, "load %s", (r"E:\data\secret.wav",), None)
    RedactingFilter().filter(rec)
    assert "secret.wav" not in rec.getMessage()
    assert "[REDACTED-PATH]" in redact_text(r"/Users/fake/a")


def test_audit_details_redacted(fresh):
    store.append_audit("a", "x", "s", {"lyrics": "my words", "p": r"C:\fake\a.wav"})
    row = store.list_audit()["items"][-1]
    assert "my words" not in str(row) and "fake" not in str(row)


def _client():
    app = FastAPI()
    register_l23(app)
    return TestClient(app)


def test_api_flow(fresh):
    cl = _client()
    body = {"subject_name": "Fake Person", "kind": "self", "allowed_purposes": ["render"], "allowed_projects": ["p1"]}
    r = cl.post("/api/l23/consents", json=body)
    assert r.status_code == 201 and r.json()["consent"]["status"] == "pending"
    cid = r.json()["consent"]["id"]
    prof = store.create_voice_profile("v", "o", cid)
    chk = {"voice_profile_id": prof["id"], "purpose": "render", "project_id": "p1"}
    r = cl.post("/api/l23/jobs/check", json=chk)
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert set(r.json()["error"]) == {"code", "message", "hint"} and r.json()["schema_version"] == 1
    rv = {"decision": "approve", "reviewer": "fake-reviewer"}
    assert cl.post(f"/api/l23/consents/{cid}/review", json=rv).status_code == 403  # no trusted-UI header
    assert cl.post(f"/api/l23/consents/{cid}/review", json=rv,
                   headers={"X-L23-Trusted-UI": "1"}).json()["consent"]["status"] == "approved"
    assert cl.post("/api/l23/jobs/check", json={**chk, "idempotency_key": "a"}).json()["idempotency"]["status"] == "new"
    vp = cl.get("/api/l23/voice-profiles").json()["items"]
    assert vp and not any("path" in k for k in vp[0])
    r = cl.post(f"/api/l23/consents/{cid}/revoke")
    assert r.status_code == 200 and r.json()["jobs_to_cancel"] == []
    assert cl.post("/api/l23/jobs/check", json=chk).json()["error"]["code"] == "CONSENT_REVOKED"
    a = cl.get("/api/l23/audit?limit=2").json()
    assert len(a["items"]) == 2 and a["next_after_id"] and a["chain"]["ok"]
    assert cl.post("/api/l23/consents", json={"kind": "self"}).json()["error"]["code"] == "INVALID_INPUT"


def test_no_grant_without_review():
    import app.l23.router as rt
    paths = {(m, r.path) for r in rt.router.routes for m in r.methods}
    assert not any("grant" in p or "approve" in p for _, p in paths)
    assert [p for m, p in paths if p.endswith("/review")] == ["/api/l23/consents/{consent_id}/review"]
