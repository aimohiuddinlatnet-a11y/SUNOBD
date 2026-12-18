from __future__ import annotations

import json

import httpx
import pytest

from conftest import SECRET_PATH, TOKEN, call

GEN = {"engine": "ace_step", "request": {"prompt": "smoky jazz trio", "lyrics": "la"}, "takes": 1, "title": "Jazz"}


async def plan(client, **kw):
    return await call(client, "plan_job", task="generate", parameters=kw.get("parameters", GEN),
                      **({"project_id": kw["project_id"]} if "project_id" in kw else {}))


async def test_plan_submit_happy_path(client, backend):
    p = await plan(client, project_id=1)
    assert p["ok"] and p["status"] == "planned" and p["plan_id"].startswith("plan_")
    assert p["estimated_resources"]["engine_ready"] is True
    r = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678", expected_hash=p["request_hash"])
    assert r["ok"] and r["status"] == "submitted" and r["job_ids"] == [1]
    post = [c for c in backend.calls if c[0] == "POST" and c[1] == "/api/jobs"][0]
    assert post[2]["headers"]["idempotency-key"] == "key-12345678"
    assert post[2]["headers"]["x-l23-token"] == TOKEN
    # replay with the same key returns the same job, a different key is refused
    r2 = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert r2["job_ids"] == [1] and len(backend.jobs) == 1
    r3 = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="other-key-1234")
    assert not r3["ok"] and r3["error"]["code"] == "INVALID_INPUT"
    st = await call(client, "job_status", job_id=1)
    assert st["job"]["status"] == "queued" and st["job"]["project_id"] == 1
    lst = await call(client, "job_list", project_id=1)
    assert lst["total"] == 1
    assert (await call(client, "job_list", project_id=2))["total"] == 0
    arts = await call(client, "job_artifacts", job_id=1)
    assert arts["artifacts"][0]["download_endpoint"].startswith("GET /api/tracks/")
    can = await call(client, "job_cancel", job_id=1)
    assert can["job"]["status"] == "cancelled"


async def test_hash_mismatch_rejected(client, store, backend):
    p = await plan(client)
    bad = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678", expected_hash="0" * 64)
    assert bad["status"] == "hash_mismatch"
    # tampering with the stored plan after planning is detected too
    store.get(p["plan_id"]).spec["batch"][0]["takes"] = 40
    bad2 = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert bad2["status"] == "hash_mismatch"
    assert not [c for c in backend.calls if c[1] == "/api/jobs" and c[0] == "POST"]


async def test_expired_plan(client, clock, backend):
    p = await plan(client)
    clock.t += 601
    r = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert r["status"] == "plan_expired_or_unknown" and r["error"]["code"] == "PLAN_EXPIRED"
    assert not backend.jobs


@pytest.mark.parametrize("task,params", [
    ("voice_render", {"engine": "ace_step", "voice_profile_id": "vp1", "purpose": "render"}),
    ("train", {"dataset": "x"}),
    ("export", {"format": "wav"}),
    ("generate", {"engine": "ace_step", "voice_profile_id": "vp1"}),
    ("generate", {"engine": "ace_step", "upload": True}),
])
async def test_needs_desktop_approval(client, backend, task, params):
    p = await call(client, "plan_job", task=task, parameters=params)
    assert p["ok"] and p["status"] == "needs_desktop_approval" and p["approval_reason"]
    r = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert not r["ok"] and r["status"] == "needs_desktop_approval"
    assert not backend.jobs  # nothing was ever posted to /api/jobs


async def test_voice_rights_precheck_reported(client, backend):
    backend.rights_response = httpx.Response(403, json={"schema_version": 1, "error": {
        "code": "RIGHTS_REQUIRED", "message": "no consent", "hint": "Record a consent."}})
    p = await call(client, "plan_job", task="voice_render", parameters={"voice_profile_id": "vp1"})
    assert p["status"] == "needs_desktop_approval" and p["rights"]["code"] == "RIGHTS_REQUIRED"


async def test_redaction(client, backend):
    await call(client, "submit_job", plan_id=(await plan(client))["plan_id"], idempotency_key="key-12345678")
    out = []
    out.append(await call(client, "system_capabilities"))
    out.append(await call(client, "engines_list"))
    out.append(await call(client, "library_search", query=""))
    out.append(await call(client, "job_status", job_id=1))
    out.append(await call(client, "job_artifacts", job_id=1))
    out.append(await call(client, "job_list"))
    res = await client.read_resource("l23://jobs/1/status")
    out.append(res.contents[0].text)
    cap = await client.read_resource("l23://capabilities")
    out.append(cap.contents[0].text)
    blob = json.dumps(out)
    for secret in (SECRET_PATH, "someone", "sample.wav", TOKEN, "abcdefghijkl12345"):
        assert secret not in blob, secret
    t = (await call(client, "library_search"))["tracks"][0]
    assert len(t["lyrics_preview"]) <= 120 and "lyrics" not in t


async def test_pagination(client):
    p1 = await call(client, "library_search", limit=25)
    assert len(p1["tracks"]) == 25 and p1["total"] == 60 and p1["next_cursor"] == "25"
    p2 = await call(client, "library_search", limit=25, cursor=p1["next_cursor"])
    p3 = await call(client, "library_search", limit=25, cursor=p2["next_cursor"])
    ids = [t["id"] for t in p1["tracks"] + p2["tracks"] + p3["tracks"]]
    assert ids == list(range(1, 61)) and p3["next_cursor"] is None
    big = await call(client, "library_search", limit=10_000)
    assert len(big["tracks"]) == 50  # capped
    bad = await call(client, "library_search", cursor="abc")
    assert bad["error"]["code"] == "INVALID_INPUT"
    filt = await call(client, "library_search", query="jazz")
    assert filt["total"] == 30


async def test_backend_errors_actionable(client, backend):
    nf = await call(client, "job_status", job_id=999)
    assert nf["error"]["code"] == "NOT_FOUND" and "deleted" in nf["error"]["hint"]
    pr = await plan(client, project_id=7)
    assert pr["error"]["code"] == "NOT_FOUND"
    backend.fail["GET /api/engines"] = httpx.Response(401, json={"detail": "token required"})
    e = await call(client, "engines_list")
    assert e["error"]["code"] == "AUTH_REQUIRED" and "L23_API_TOKEN" in e["error"]["hint"]
    del backend.fail["GET /api/engines"]
    p = await plan(client)
    backend.fail["POST /api/jobs"] = httpx.Response(409, json={"detail": "engine busy"})
    s = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert s["error"]["code"] == "CONFLICT" and s["error"]["message"] == "engine busy"
    backend.fail["POST /api/jobs"] = httpx.Response(403, json={"schema_version": 1, "error": {
        "code": "CONSENT_REVOKED", "message": "revoked", "hint": "new consent"}})
    s = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key="key-12345678")
    assert s["error"]["code"] == "CONSENT_REVOKED"


async def test_backend_unreachable(store):
    from l23_mcp.api import Api
    from l23_mcp.config import Config
    from l23_mcp.server import build_server
    from mcp import Client

    def boom(req):
        raise httpx.ConnectError("refused")
    api = Api(Config(), transport=httpx.MockTransport(boom))
    async with Client(build_server(api, store)) as c:
        r = await call(c, "engines_list")
    assert r["error"]["code"] == "BACKEND_UNREACHABLE"


@pytest.mark.parametrize("params", [
    {"engine": "ace_step", "request": {"ref_audio_path": "x"}},
    {"engine": "ace_step", "request": {"prompt": r"C:\Users\x\voice.wav"}},
    {"engine": "ace_step", "request": {"nested": {"lora": "a"}}},
    {"engine": "ace_step", "consent_id": "c1"},
    {"engine": "ace_step", "request": {"prompt": "https://evil.example/x"}},
    {"engine": "nope"},
    {"engine": "ace_step", "takes": 999},
    {"engine": "ace_step", "request": {"audio_format": "ogg"}},
])
async def test_plan_rejects_unsafe_or_invalid(client, params):
    p = await call(client, "plan_job", task="generate", parameters=params)
    assert not p["ok"] and p["error"]["code"] == "INVALID_INPUT"


async def test_tool_surface_has_no_shell_or_path_tools(client):
    tools = (await client.list_tools()).tools
    names = {t.name for t in tools}
    from l23_mcp.arrange_tools import ARRANGE_TOOL_NAMES  # WP-25C
    from l23_mcp.assistant_inbox_tools import ASSISTANT_INBOX_TOOL_NAMES  # WP-05b: the user's Claude client queues editor plans
    from l23_mcp.studio_tools import STUDIO_TOOL_NAMES  # MCP-004/006/007/008/010
    from l23_mcp.video_tools import TOOL_NAMES  # WP-09 adds the 14 vs_* tools (tests/test_video_tools.py covers them)
    assert names == {"system_capabilities", "engines_list", "library_search", "projects_list", "plan_job", "submit_job",
                     "job_status", "job_cancel", "job_artifacts", "job_list", *TOOL_NAMES, *ARRANGE_TOOL_NAMES, *STUDIO_TOOL_NAMES, *ASSISTANT_INBOX_TOOL_NAMES}
    banned_names = ("shell", "exec", "run", "command", "subprocess", "file", "path", "consent", "model", "audio_bytes", "read")
    for t in tools:
        assert not any(b in t.name for b in banned_names), t.name
        for pname, spec in (t.input_schema.get("properties") or {}).items():
            assert not any(b in pname.lower() for b in ("path", "file", "dir", "cmd", "command", "shell", "url", "uri", "token")), (t.name, pname)
            if spec.get("type") == "string":
                assert "format" not in spec or spec["format"] not in ("path", "file-path", "uri")


async def test_prompts_and_resources_listed(client):
    prompts = {p.name for p in (await client.list_prompts()).prompts}
    assert prompts == {"jazz_cover", "ad_cue", "bengali_lyric_draft"}
    g = await client.get_prompt("ad_cue", {"product": "tea"})
    assert "tea" in g.messages[0].content.text
    uris = {str(r.uri) for r in (await client.list_resources()).resources}
    assert "l23://capabilities" in uris
    tmpl = {t.uri_template for t in (await client.list_resource_templates()).resource_templates}
    assert "l23://jobs/{id}/status" in tmpl


def test_config_loopback_only(monkeypatch):
    from l23_mcp.config import Config
    monkeypatch.setenv("L23_API_URL", "http://example.com:9000")
    with pytest.raises(ValueError):
        Config.from_env()
    monkeypatch.setenv("L23_API_URL", "http://127.0.0.1:9100/")
    assert Config.from_env().base_url == "http://127.0.0.1:9100"
    monkeypatch.delenv("L23_API_URL")
    assert Config.from_env().base_url == "http://127.0.0.1:9000"


async def test_cover_and_reference_by_library_track(client, backend):
    """MCP-003: cover/reference are reachable only by library track id; the audio never crosses the tool boundary."""
    for use in ("cover", "reference"):
        params = {**GEN, "request": {"prompt": "jazz", "lyrics": ""}, "source_track_id": 3, "source_use": use}
        p = await call(client, "plan_job", task="generate", parameters=params)
        assert p["ok"] and p["status"] == "planned"
        r = await call(client, "submit_job", plan_id=p["plan_id"], idempotency_key=f"key-src-{use}-1")
        assert r["ok"] and r["job_ids"]
        assert backend.uploaded == "track-3.wav"
        sent = backend.jobs[r["job_ids"][0]]["request"]
        assert "audio" not in json.dumps(r)  # no bytes in the tool result
    # a source task without a track id, a path, a non-ace engine and a bad use are all refused
    for bad in ({**GEN, "request": {"task_type": "cover", "prompt": "x"}},
                {**GEN, "request": {"prompt": "x", "src_audio_path": "C:/x.wav"}},
                {**GEN, "engine": "yue2", "source_track_id": 3, "source_use": "cover"},
                {**GEN, "source_track_id": 3, "source_use": "remix"}):
        out = await call(client, "plan_job", task="generate", parameters=bad)
        assert not out["ok"] and out["error"]["code"] == "INVALID_INPUT", bad
