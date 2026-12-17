"""MCP tools of the editor assistant's inbox (assistant_inbox_tools.py): a plan from the user's connected Claude client is
queued for the human; no tool applies anything. Protocol-level (in-memory MCP client over the real server).

Two layers: FakeInbox (httpx.MockTransport, a hand-written stand-in for the contract; proves wiring, hygiene and the refusals
that happen before any backend call) and, last, the REAL backend router in a subprocess (backend venv; skipped when missing).
No Claude session is involved anywhere: NOT VERIFIED WITH A LIVE CLAUDE SESSION.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from l23_mcp.api import Api
from l23_mcp.approvals import ApprovalStore
from l23_mcp.assistant_inbox_tools import ASSISTANT_INBOX_TOOL_NAMES
from l23_mcp.config import Config
from l23_mcp.plans import PlanStore
from l23_mcp.server import build_server
from mcp import Client

REV = "c" * 64
OPS = [{"op": "set_lane_muted", "lane_id": "l-drums", "muted": True}]
SECRET = r"C:\Users\someone\private\voice.wav"


async def t(c, _tool, /, **a):
    return (await c.call_tool(_tool, a)).structured_content


class FakeInbox:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.plans: dict[str, dict] = {}
        self.listening = True

    def handler(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        self.calls.append((req.method, req.url.path, {"body": body, "headers": dict(req.headers)}))
        p = req.url.path
        if req.method == "GET" and p == "/api/editor-assistant/context":
            return httpx.Response(200, json={"editor_listening": self.listening, "revision": REV, "bpm": 120, "lane_count": 1, "clip_count": 0,
                                             "outline_shared": False, "debug_path": SECRET} if self.listening else {"editor_listening": False})
        if req.method == "POST" and p == "/api/editor-assistant/plans":
            if body["client_plan_id"] in {x["client_plan_id"] for x in self.plans.values()}:
                return httpx.Response(409, json={"error": {"code": "REPLAYED", "message": "already used", "hint": "new id"}})
            if body["ops"][0]["op"] not in ("set_lane_muted", "set_tempo"):
                return httpx.Response(400, json={"error": {"code": "INVALID_OP", "message": "operation is not supported", "hint": ""}})
            pid = "ib_" + f"{len(self.plans) + 1:016x}"
            self.plans[pid] = {"id": pid, "client_plan_id": body["client_plan_id"], "state": "queued", "operation_count": len(body["ops"]),
                               "ops_hash": "d" * 64, "reason": "", "expires_at": 1.0}
            return httpx.Response(201, json={**self.plans[pid], "duplicate": False})
        if req.method == "GET" and p.startswith("/api/editor-assistant/plans/ib_"):
            pl = self.plans.get(p.rsplit("/", 1)[1])
            return httpx.Response(200, json=pl) if pl else httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "no such plan", "hint": ""}})
        return httpx.Response(404, json={"detail": "not found"})


@pytest.fixture
async def env():
    be = FakeInbox()
    api = Api(Config(base_url="http://127.0.0.1:9000", token=None), transport=httpx.MockTransport(be.handler))
    server = build_server(api, PlanStore(), ApprovalStore())
    box: dict = {}
    ready, stop = asyncio.Event(), asyncio.Event()

    async def runner():
        async with Client(server) as c:
            box["c"] = c
            ready.set()
            await stop.wait()
    task = asyncio.create_task(runner())
    await asyncio.wait_for(ready.wait(), 30)
    yield be, box["c"]
    stop.set()
    await task
    await api.aclose()


def blob(x) -> str:
    return json.dumps(x)


async def test_surface_has_no_apply_tool_and_safe_schemas(env):
    _, c = env
    tools = {x.name: x for x in (await c.list_tools()).tools}
    assert set(ASSISTANT_INBOX_TOOL_NAMES) <= set(tools)
    assert not [n for n in tools if "assistant" in n and any(w in n for w in ("apply", "confirm", "approve", "execute", "run"))]
    banned = ("path", "file", "dir", "cmd", "command", "shell", "url", "uri", "token", "consent", "grant", "model", "weights")
    for n in ASSISTANT_INBOX_TOOL_NAMES:
        assert tools[n].description
        for pname in tools[n].input_schema.get("properties") or {}:
            assert not any(b in pname.lower() for b in banned), (n, pname)
    assert "Confirm" in tools["assistant_submit_plan"].description or "confirm" in tools["assistant_submit_plan"].description


async def test_editor_state_is_redacted_and_says_who_interprets(env):
    be, c = env
    r = await t(c, "assistant_editor_state")
    assert r["ok"] and r["revision"] == REV and "NOT VERIFIED WITH A LIVE CLAUDE SESSION" in r["interpretation"]
    assert SECRET not in blob(r) and "C:\\" not in blob(r)
    be.listening = False
    off = await t(c, "assistant_editor_state")
    assert off["editor_listening"] is False and "Accept plans" in off["next_step"]


async def test_submit_queues_but_never_applies(env):
    be, c = env
    r = await t(c, "assistant_submit_plan", client_plan_id="plan-0001-aaaa", ops=OPS, summary="mute the drums", base_revision=REV)
    assert r["ok"] and r["state"] == "queued" and r["applied"] is False and "Nothing was applied" in r["note"]
    assert r["plan_id"].startswith("ib_") and "press Confirm" in r["note"] or "Confirm" in r["note"]
    post = [x for x in be.calls if x[0] == "POST"]
    assert len(post) == 1 and post[0][2]["headers"]["x-l23-actor"] == "mcp"
    assert not [x for x in be.calls if x[0] in ("PUT", "DELETE", "PATCH")], "no write other than the queue POST"
    st = await t(c, "assistant_plan_status", plan_id=r["plan_id"])
    assert st["state"] == "queued" and st["applied"] is False


@pytest.mark.parametrize("kw,expect", [
    (dict(ops=[]), "1 to 25"),
    (dict(ops=OPS * 26), "1 to 25"),
    (dict(ops=[{"op": "set_lane_muted", "lane_id": "C:\\Users\\x\\a.wav", "muted": True}]), "paths or URLs"),
    (dict(ops=[{"op": "rename_lane", "lane_id": "l", "name": "https://evil.example/x"}]), "paths or URLs"),
    (dict(ops=[{"lane_id": "l"}]), '"op" name'),
    (dict(ops=[{"op": "rename_lane", "lane_id": "l", "name": "x" * 40000}]), "KiB"),
    (dict(ops=OPS, summary="see file:///etc/passwd"), "summary"),
    (dict(ops=OPS, base_revision="short"), "base_revision"),
    (dict(ops=OPS, client_plan_id="x"), "client_plan_id"),
])
async def test_oversize_and_unsafe_plans_are_refused_before_any_backend_call(env, kw, expect):
    be, c = env
    args = {"client_plan_id": "plan-0001-aaaa", **kw}
    r = await t(c, "assistant_submit_plan", **args)
    assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT" and expect in r["error"]["message"]
    assert be.calls == [] and "evil.example" not in blob(r) and "C:\\Users" not in blob(r)


async def test_unknown_parameter_and_unknown_op_and_replay(env):
    be, c = env
    res = await c.call_tool("assistant_submit_plan", {"client_plan_id": "plan-0001-aaaa", "ops": OPS, "path": "C:\\x"})
    assert res.structured_content["error"]["code"] == "UNKNOWN_PARAMETER" and be.calls == []
    unk = await t(c, "assistant_submit_plan", client_plan_id="plan-0002-bbbb", ops=[{"op": "run_shell", "cmd": "del *"}])
    assert unk["ok"] is False and unk["error"]["code"] == "INVALID_OP"          # the backend's whitelist answers
    ok = await t(c, "assistant_submit_plan", client_plan_id="plan-0003-cccc", ops=OPS)
    assert ok["ok"]
    rep = await t(c, "assistant_submit_plan", client_plan_id="plan-0003-cccc", ops=OPS)
    assert rep["ok"] is False and rep["error"]["code"] == "REPLAYED"


async def test_plan_status_input_and_missing(env):
    _, c = env
    assert (await t(c, "assistant_plan_status", plan_id="../../etc"))["error"]["code"] == "INVALID_INPUT"
    assert (await t(c, "assistant_plan_status", plan_id="ib_" + "0" * 16))["error"]["code"] == "NOT_FOUND"


# ---- the real router
ROOT = Path(__file__).resolve().parents[3]
BACKEND_PY = ROOT / ".venv-backend" / "Scripts" / "python.exe"


@pytest.fixture
def real_backend(tmp_path):
    if not BACKEND_PY.exists():
        pytest.skip("backend venv missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(BACKEND_PY), str(Path(__file__).with_name("_real_inbox_backend.py")), str(ROOT / "source" / "backend"),
                             str(tmp_path), str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{base}/api/editor-assistant/context", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                pytest.skip(f"real backend did not start: {proc.stderr.read().decode(errors='replace')[-300:]}")
            time.sleep(0.5)
        else:
            pytest.skip("real backend start timeout")
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=20)


async def test_real_router_end_to_end_negative_and_positive(real_backend):
    base = real_backend
    async with Client(build_server(Api(Config(base_url=base), None), PlanStore(), ApprovalStore())) as c:
        # the editor is not listening: refused, with the instruction for the user
        r = await t(c, "assistant_submit_plan", client_plan_id="plan-real-0001", ops=OPS)
        assert r["ok"] is False and r["error"]["code"] == "EDITOR_NOT_LISTENING"
        # the editor (here: plain HTTP without the MCP actor header) starts listening and reports its revision
        assert httpx.put(f"{base}/api/editor-assistant/context", json={"revision": REV, "share_outline": False, "lanes": [], "bpm": 100}).status_code == 200
        st = await t(c, "assistant_editor_state")
        assert st["editor_listening"] and st["revision"] == REV and "lanes" not in st
        # unknown op / stale revision / oversize are the backend's refusals
        assert (await t(c, "assistant_submit_plan", client_plan_id="plan-real-0002", ops=[{"op": "run_shell"}]))["error"]["code"] == "INVALID_OP"
        assert (await t(c, "assistant_submit_plan", client_plan_id="plan-real-0003", ops=OPS, base_revision="e" * 64))["error"]["code"] == "STALE_REVISION"
        assert (await t(c, "assistant_submit_plan", client_plan_id="plan-real-0004", ops=[{"op": "set_tempo", "bpm": 999}]))["error"]["code"] == "INVALID_OP"
        # the good plan queues, the same id again is a replay, and MCP can neither read the inbox nor resolve it
        ok = await t(c, "assistant_submit_plan", client_plan_id="plan-real-0005", ops=OPS, base_revision=REV, summary="mute drums")
        assert ok["ok"] and ok["state"] == "queued" and ok["applied"] is False
        dup = await t(c, "assistant_submit_plan", client_plan_id="plan-real-0005", ops=OPS, base_revision=REV)
        assert dup["ok"] and dup["duplicate"] is True and dup["plan_id"] == ok["plan_id"]
        assert (await t(c, "assistant_submit_plan", client_plan_id="plan-real-0005", ops=[{"op": "set_tempo", "bpm": 90}]))["error"]["code"] == "REPLAYED"
        mcp_h = {"X-L23-Actor": "mcp"}
        assert httpx.get(f"{base}/api/editor-assistant/inbox", headers=mcp_h).status_code == 403
        assert httpx.post(f"{base}/api/editor-assistant/plans/{ok['plan_id']}/resolve", json={"state": "applied"}, headers=mcp_h).status_code == 403
        assert (await t(c, "assistant_plan_status", plan_id=ok["plan_id"]))["state"] == "queued"
        # the editor decides
        inbox = httpx.get(f"{base}/api/editor-assistant/inbox").json()["plans"]
        assert inbox[0]["ops"] == OPS
        httpx.post(f"{base}/api/editor-assistant/plans/{ok['plan_id']}/resolve", json={"state": "rejected", "reason": "not now"})
        fin = await t(c, "assistant_plan_status", plan_id=ok["plan_id"])
        assert fin["state"] == "rejected" and fin["applied"] is False and fin["reason"] == "not now"
        # decided on this revision: the same operations are a replay
        assert (await t(c, "assistant_submit_plan", client_plan_id="plan-real-0006", ops=OPS, base_revision=REV))["error"]["code"] == "REPLAYED"
