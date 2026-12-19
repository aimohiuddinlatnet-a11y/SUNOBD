"""The editor assistant's inbox (app/assistant_inbox.py, routes_assistant_inbox.py): a plan from the user's connected Claude
client is validated and queued; it is never applied here. Negative tests: unknown op, bad field, oversize, stale revision,
replay, editor not listening, MCP actor on editor-only routes, expiry. No model, no GPU, no network.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-inbox-test-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import assistant_inbox as ib  # noqa: E402
from app.api import routes_assistant_inbox as routes  # noqa: E402

REV = "a" * 64
REV2 = "b" * 64
MCP = {"X-L23-Actor": "mcp"}
OPS = [{"op": "set_lane_muted", "lane_id": "l-drums", "muted": True}]


class Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def env(monkeypatch):
    clock = Clock()
    box = ib.Inbox(clock=clock)
    monkeypatch.setattr(routes, "inbox", box)
    audit: list = []
    monkeypatch.setattr(routes, "_audit", lambda actor, action, subject, details: audit.append((actor, action, subject, details)))
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app), box, clock, audit


def listen(c, rev=REV, share=True):
    r = c.put("/api/editor-assistant/context", json={"revision": rev, "share_outline": share, "bpm": 120,
              "lanes": [{"id": "l-drums", "name": "Drums", "clips": [{"id": "c1", "label": "kick", "start": 0, "end": 4}]}], "buses": []})
    assert r.status_code == 200, r.text
    return r


def submit(c, cid="plan-0001-aaaa", ops=None, **kw):
    return c.post("/api/editor-assistant/plans", json={"client_plan_id": cid, "ops": ops if ops is not None else OPS, **kw}, headers=MCP)


def code(r):
    return r.json()["error"]["code"]


# ---------------------------------------------------------------- the happy path never applies anything
def test_plan_is_queued_for_the_editor_and_nothing_is_applied(env):
    c, box, clock, audit = env
    listen(c)
    r = submit(c, summary="mute the drums", base_revision=REV)
    assert r.status_code == 201
    body = r.json()
    assert body["state"] == "queued" and body["operation_count"] == 1 and "ops" not in body and "Nothing was applied" in body["note"]
    assert audit[0][1] == "editor_assistant.plan_queued" and audit[0][0] == "mcp"
    # the editor sees the operations and the plan becomes 'delivered'; a Claude client sees only the status
    got = c.get("/api/editor-assistant/inbox").json()["plans"]
    assert got[0]["ops"] == OPS and got[0]["id"] == body["id"]
    assert c.get(f"/api/editor-assistant/plans/{body['id']}").json()["state"] == "delivered"
    assert "ops" not in c.get(f"/api/editor-assistant/plans/{body['id']}").json()
    # only the editor resolves; applying is not a backend operation
    res = c.post(f"/api/editor-assistant/plans/{body['id']}/resolve", json={"state": "applied"})
    assert res.status_code == 200 and res.json()["state"] == "applied"
    assert audit[-1][1] == "editor_assistant.plan_applied"
    assert not [r_ for r_ in c.app.routes if "apply" in getattr(r_, "path", "")]


def test_context_hides_names_unless_the_user_shares_the_outline(env):
    c, *_ = env
    assert c.get("/api/editor-assistant/context").json() == {"editor_listening": False}
    listen(c, share=False)
    ctx = c.get("/api/editor-assistant/context").json()
    assert ctx["revision"] == REV and ctx["lane_count"] == 1 and "lanes" not in ctx and ctx["outline_shared"] is False
    listen(c, share=True)
    ctx = c.get("/api/editor-assistant/context").json()
    assert ctx["lanes"][0]["name"] == "Drums" and ctx["lanes"][0]["clips"][0]["id"] == "c1"
    c.put("/api/editor-assistant/listening", json={"accepting": False})
    assert c.get("/api/editor-assistant/context").json() == {"editor_listening": False}


def test_clip_count_is_reported_when_the_outline_is_hidden(env):
    c, *_ = env
    c.put("/api/editor-assistant/context", json={"revision": REV, "share_outline": False, "clip_count": 7, "lanes": [{"id": "a", "name": "", "clips": []}]})
    ctx = c.get("/api/editor-assistant/context").json()
    assert ctx["clip_count"] == 7 and ctx["lane_count"] == 1 and "lanes" not in ctx
    c.put("/api/editor-assistant/context", json={"revision": REV, "share_outline": False, "clip_count": "many", "lanes": []})
    assert c.get("/api/editor-assistant/context").json()["clip_count"] == 0


def test_context_drops_paths_and_junk(env):
    c, box, *_ = env
    c.put("/api/editor-assistant/context", json={"revision": REV, "share_outline": True, "lanes": [
        {"id": "ok", "name": r"C:\Users\me\secret.wav", "clips": [{"id": "c", "label": "https://x.example/a", "start": 1}]}, {"id": "bad id!", "name": "x"}]})
    ln = c.get("/api/editor-assistant/context").json()["lanes"]
    assert len(ln) == 1 and ln[0]["name"] == "" and ln[0]["clips"][0]["label"] == ""


# ---------------------------------------------------------------- negative tests
@pytest.mark.parametrize("ops,fragment", [
    ([{"op": "run_shell", "cmd": "del *"}], "not supported"),
    ([{"op": "set_tempo", "bpm": 100, "extra": 1}], "does not accept"),
    ([{"op": "set_tempo"}], "needs bpm"),
    ([{"op": "set_tempo", "bpm": 1000}], "bpm must be a number from 30 to 300"),
    ([{"op": "set_tempo", "bpm": True}], "bpm must be a number"),
    ([{"op": "set_tempo", "bpm": float("nan")}], "bpm"),
    ([{"op": "rename_lane", "lane_id": "l", "name": "C:\\Users\\x\\a.wav"}], "path or URL"),
    ([{"op": "set_lane_muted", "lane_id": "../etc", "muted": True}], "must be an id"),
    ([{"op": "set_insert_order", "lane_id": "l", "order": ["eq"]}], "each of"),
    ([{"op": "set_lane_bypass", "lane_id": "l", "stage": "shell", "bypassed": True}], "one of"),
    ([], "1 to 25"),
    ([{"op": "set_tempo", "bpm": 100}] * 26, "1 to 25"),
    ("set_tempo", "1 to 25"),
    ([["op"]], "object"),
])
def test_invalid_plans_are_refused_and_nothing_is_queued(env, ops, fragment):
    c, box, *_ = env
    listen(c)
    # json can't carry NaN strictly; send it through the library directly for that case
    if ops and isinstance(ops[0], dict) and isinstance(ops[0].get("bpm"), float) and ops[0]["bpm"] != ops[0]["bpm"]:
        with pytest.raises(ib.InboxError) as ei:
            ib.validate_ops(ops)
        assert fragment in ei.value.message
        return
    r = submit(c, ops=ops)
    assert r.status_code == 400 and code(r) == "INVALID_OP" and fragment in r.json()["error"]["message"]
    assert box.plans == {}


def test_oversize_plan_and_summary_are_refused(env):
    c, box, *_ = env
    listen(c)
    big = [{"op": "rename_lane", "lane_id": "l", "name": "x" * 50}] * 25
    pad = submit(c, ops=big, summary="s" * 300)
    assert pad.status_code == 201  # 25 operations at the field limits are within the size limit
    r = c.post("/api/editor-assistant/plans", content=b"{" + b" " * (ib.MAX_BODY_BYTES + 10) + b"}", headers={**MCP, "content-type": "application/json"})
    assert r.status_code == 413 and code(r) == "TOO_LARGE"
    r = submit(c, cid="plan-0002-bbbb", summary="s" * 301)
    assert r.status_code == 413 and code(r) == "TOO_LARGE"
    r = submit(c, cid="plan-0003-cccc", summary="see https://evil.example/x")
    assert r.status_code == 400 and code(r) == "INVALID_INPUT"


def test_unknown_fields_and_bad_ids_are_refused(env):
    c, *_ = env
    listen(c)
    r = c.post("/api/editor-assistant/plans", json={"client_plan_id": "plan-0001-aaaa", "ops": OPS, "path": "C:\\x"}, headers=MCP)
    assert r.status_code == 400 and "path" in r.json()["error"]["message"] and "C:" not in r.json()["error"]["message"]
    assert code(c.post("/api/editor-assistant/plans", json={"ops": OPS}, headers=MCP)) == "INVALID_INPUT"
    assert code(c.post("/api/editor-assistant/plans", json={"client_plan_id": "x", "ops": OPS}, headers=MCP)) == "INVALID_INPUT"
    assert code(c.post("/api/editor-assistant/plans", content=b"not json", headers={**MCP, "content-type": "application/json"})) == "INVALID_INPUT"


def test_stale_revision_is_refused(env):
    c, box, *_ = env
    listen(c, rev=REV2)
    r = submit(c, base_revision=REV)
    assert r.status_code == 409 and code(r) == "STALE_REVISION" and box.plans == {}
    assert code(submit(c, cid="plan-0009-zzzz", base_revision="nothex")) == "INVALID_INPUT"


def test_revision_check_needs_a_context(env):
    c, box, *_ = env
    c.put("/api/editor-assistant/listening", json={"accepting": True})
    r = submit(c, base_revision=REV)
    assert r.status_code == 409 and code(r) == "NO_EDITOR_CONTEXT"


def test_replayed_plan_is_refused(env):
    c, box, *_ = env
    listen(c)
    first = submit(c, base_revision=REV)
    again = submit(c, base_revision=REV)                       # same call while waiting: idempotent, not a second plan
    assert again.status_code == 200 and again.json()["duplicate"] is True and again.json()["id"] == first.json()["id"]
    assert len(box.plans) == 1
    assert code(submit(c, ops=[{"op": "set_tempo", "bpm": 90}])) == "REPLAYED"          # same id, different plan
    c.post(f"/api/editor-assistant/plans/{first.json()['id']}/resolve", json={"state": "applied"})
    assert code(submit(c, base_revision=REV)) == "REPLAYED"                             # same id after it was decided
    assert code(submit(c, cid="plan-0002-bbbb", base_revision=REV)) == "REPLAYED"       # same ops on the same revision, new id
    assert code(submit(c, cid="plan-0003-cccc", base_revision=REV2)) == "STALE_REVISION"  # a different revision is not a replay (it is checked against the editor's)


def test_resolved_plan_cannot_be_resolved_again(env):
    c, *_ = env
    listen(c)
    pid = submit(c).json()["id"]
    assert c.post(f"/api/editor-assistant/plans/{pid}/resolve", json={"state": "rejected", "reason": "no"}).status_code == 200
    r = c.post(f"/api/editor-assistant/plans/{pid}/resolve", json={"state": "applied"})
    assert r.status_code == 409 and code(r) == "ALREADY_RESOLVED"
    assert c.get(f"/api/editor-assistant/plans/{pid}").json()["state"] == "rejected"
    assert code(c.post(f"/api/editor-assistant/plans/{pid}/resolve", json={"state": "bogus"})) == "INVALID_INPUT"
    assert code(c.post("/api/editor-assistant/plans/nope/resolve", json={"state": "applied"})) == "NOT_FOUND"


def test_editor_not_listening_or_gone_stale(env):
    c, box, clock, _ = env
    assert code(submit(c)) == "EDITOR_NOT_LISTENING"
    listen(c)
    assert submit(c).status_code == 201
    clock.t += ib.LISTEN_TTL_S + 1                             # the editor stopped polling (closed, crashed)
    assert code(submit(c, cid="plan-0002-bbbb")) == "EDITOR_NOT_LISTENING"
    assert c.get("/api/editor-assistant/context").json() == {"editor_listening": False}


def test_a_plan_expires_and_cannot_be_decided_after(env):
    c, box, clock, _ = env
    listen(c)
    pid = submit(c).json()["id"]
    clock.t += ib.PLAN_TTL_S + 1
    assert c.get(f"/api/editor-assistant/plans/{pid}").json()["state"] == "expired"
    assert c.get("/api/editor-assistant/inbox").json()["plans"] == []
    assert code(c.post(f"/api/editor-assistant/plans/{pid}/resolve", json={"state": "applied"})) == "ALREADY_RESOLVED"


def test_queue_is_bounded(env):
    c, *_ = env
    listen(c)
    for i in range(ib.MAX_PENDING):
        assert submit(c, cid=f"plan-{i:04d}-xxxx", ops=[{"op": "set_tempo", "bpm": 60 + i}]).status_code == 201
    r = submit(c, cid="plan-9999-xxxx", ops=[{"op": "set_tempo", "bpm": 200}])
    assert r.status_code == 429 and code(r) == "QUEUE_FULL"


def test_mcp_actor_cannot_use_editor_only_routes(env):
    c, box, *_ = env
    listen(c)
    pid = submit(c).json()["id"]
    for method, path, body in (("put", "/context", {"revision": REV}), ("put", "/listening", {"accepting": True}),
                               ("get", "/inbox", None), ("post", f"/plans/{pid}/resolve", {"state": "applied"})):
        r = getattr(c, method)("/api/editor-assistant" + path, headers=MCP, **({"json": body} if body is not None else {}))
        assert r.status_code == 403 and code(r) == "EDITOR_ONLY", path
    assert box.plans[pid]["state"] == "queued"


def test_spec_file_is_the_one_the_validator_loads():
    spec = json.loads(ib.SPEC_PATH.read_text(encoding="utf-8"))
    assert spec["max_ops"] == 25 and "set_master_limiter" in spec["ops"] and "run_shell" not in spec["ops"]
    for name, o in spec["ops"].items():
        for f in o["required"] + o["optional"]:
            assert f in spec["fields"], (name, f)


def test_valid_extreme_values_are_accepted():
    ops = ib.validate_ops([{"op": "set_lane_sidechain", "lane_id": "a", "enabled": True, "source_lane_id": None, "ratio": 40},
                           {"op": "set_insert_order", "lane_id": "a", "order": ["comp", "eq", "delay", "chorus", "dist", "bitcrush", "filter"]},
                           {"op": "set_master_limiter", "enabled": True, "ceiling_db": -24, "release_ms": 5}])
    assert ops[0]["source_lane_id"] is None and len(ops) == 3


# ---- generate_clip (DAW-027 / STU-035): the backend queues it for the editor like any plan; it never starts a job itself ----
def _gen(**kw):
    return {"op": "generate_clip", "lane_id": "l-vox", "new_clip_id": "gen1", "timeline_start": 4, "prompt": "warm lo-fi piano loop", "duration": 20, **kw}


def test_generate_clip_is_valid_and_normalised():
    ops = ib.validate_ops([_gen(prompt="  slow\x07   pads \n in D ")])
    assert ops[0]["prompt"] == "slow pads in D" and ops[0]["duration"] == 20


@pytest.mark.parametrize("kw", [
    {"prompt": ""}, {"prompt": "x" * 401}, {"prompt": "open C:\\Users\\me\\a.wav"}, {"prompt": "see https://x.test/a.wav"},
    {"prompt": 5}, {"duration": 4}, {"duration": 61}, {"duration": "20"}, {"duration": True},
    {"source_track_id": 3}, {"audio_url": "/api/x.wav"}, {"reference_path": "C:/a.wav"}, {"lane_id": "../x"},
])
def test_generate_clip_refuses_bad_or_source_carrying_fields(kw):
    with pytest.raises(ib.InboxError) as e:
        ib.validate_ops([_gen(**kw)])
    assert e.value.code == "INVALID_OP"


def test_generate_clip_one_per_plan_and_needs_every_field():
    with pytest.raises(ib.InboxError):
        ib.validate_ops([_gen(), _gen(new_clip_id="gen2")])
    with pytest.raises(ib.InboxError):
        ib.validate_ops([{"op": "generate_clip", "lane_id": "l-vox"}])


def test_generate_clip_plan_is_queued_only_and_no_job_is_started(env, monkeypatch):
    c, box, clock, audit = env
    import app.gen_queue as gq

    def boom(*a, **k):
        raise AssertionError("the inbox must never start a generation job")
    for name in ("submit", "enqueue", "add"):
        if hasattr(gq.queue, name):
            monkeypatch.setattr(gq.queue, name, boom)
    listen(c)
    r = submit(c, cid="plan-gen-0001", ops=[_gen()], base_revision=REV, summary="make a piano loop")
    assert r.status_code in (200, 201), r.text
    assert r.json()["state"] == "queued" and r.json()["operation_count"] == 1
    pend = c.get("/api/editor-assistant/inbox").json()["plans"]
    assert pend[0]["ops"][0]["op"] == "generate_clip"
