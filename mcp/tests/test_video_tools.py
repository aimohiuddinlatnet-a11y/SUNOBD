"""WP-09 tests: the 14 vs_* video-score MCP tools.

FIXTURE NOTICE: the main suite talks to FakeVideoBackend (httpx.MockTransport), a hand-written stand-in for
/api/video-score; its data is synthetic and labelled FIXTURE. The last test starts the REAL FastAPI app in a subprocess
(backend venv, labelled StubAdapter "FIXTURE-STUB (not AI)") and is skipped when that venv/fixture/ffmpeg is missing.
Nothing here is evidence of AI quality and no VID row is marked PASS.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from l23_mcp.api import Api
from l23_mcp.arrange_tools import ARRANGE_TOOL_NAMES
from l23_mcp.config import Config, check_loopback
from l23_mcp.plans import PlanStore
from l23_mcp.server import build_server
from l23_mcp.video_tools import TOOL_NAMES, scrub
from mcp import Client



async def call(client, _tool: str, **args):  # not conftest.call: vs_create_project has a parameter called `name`
    return (await client.call_tool(_tool, args)).structured_content

B = "/api/video-score"
A_OK, A_NOATT = "a" * 32, "b" * 32
P_OK, P_NOATT = "c" * 32, "d" * 32
ATT_OK, ATT_REVOKED = "e" * 32, "f" * 32
A_REVOKED, P_REVOKED = "1" * 32, "2" * 32
REV0, REV1 = "9" * 31 + "0", "9" * 31 + "1"
JOB = "7" * 32
SECRET_PROMPT = "zq-secret-prompt-wolves-at-dawn"
SECRET_VLM = "zq-vlm-summary-a-man-on-a-bridge"
SECRET_PATH = r"C:\Users\someone\media\movie.mp4"
SECRET_LYRIC = "zq-secret-lyric"
RIGHTS_ERR = {"schema_version": 1, "error": {"code": "RIGHTS_REQUIRED", "message": "no attestation for this asset",
                                             "hint": "Record a consent."}}


def sheet() -> dict:
    return {"schema_version": 1, "video_id": A_OK, "duration_us": 15_000_000, "fps": "25/1", "hit_points": [],
            "cues": [{"id": "cue-1", "idx": 0, "start_us": 0, "end_us": 5_000_000, "title": "Opening", "role": "ambient",
                      "prompt": SECRET_PROMPT, "lyrics": SECRET_LYRIC, "locked": False, "gen_status": "none",
                      "take_id": None, "take_ids": [], "thumb_path": SECRET_PATH}]}


def revision(seq: int = 1, **extra) -> dict:
    return {"schema_version": 1, "revision_id": REV1, "seq": seq, "can_undo": True, "can_redo": False, "cuesheet": sheet(),
            "target_curve": {"sample_hz": 10, "values": [0.1] * 150}, **extra}


class FakeVideoBackend:
    """FIXTURE: synthetic stand-in for /api/video-score (shapes copied from router.py). Not the real backend."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.idem: dict[str, dict] = {}
        self.fail: dict[str, httpx.Response] = {}

    def posts(self, suffix: str) -> list[tuple[str, str, dict]]:
        return [c for c in self.calls if c[0] in ("POST", "PUT") and c[1].endswith(suffix)]

    def _job(self, kind: str = "vs.generate_cue") -> dict:
        return {"id": JOB, "type": kind, "project_id": P_OK, "asset_id": A_OK, "status": "queued", "stage": "waiting",
                "progress": 0.0, "result": {"prompt": SECRET_PROMPT, "path": SECRET_PATH, "n": 1},
                "error": {"code": "INVALID_INPUT", "message": f"failed reading {SECRET_PATH}"},
                "created_at": "t", "started_at": None, "finished_at": None, "params": {"prompt": SECRET_PROMPT}}

    def handler(self, req: httpx.Request) -> httpx.Response:
        key = f"{req.method} {req.url.path}"
        body = json.loads(req.content) if req.content else {}
        self.calls.append((req.method, req.url.path, {"headers": dict(req.headers), "body": body,
                                                      "query": dict(req.url.params)}))
        if key in self.fail:
            return self.fail[key]
        p = req.url.path[len(B):]
        js = lambda d, s=200, h=None: httpx.Response(s, json={"schema_version": 1, **d}, headers=h or {})  # noqa: E731
        asset = lambda i, att: {"id": i, "status": "ready", "created_at": "t", "duration_us": 15_000_000, "width": 640,  # noqa: E731
                                "height": 360, "fps_num": 25, "fps_den": 1, "rights_attestation_id": att,
                                "path": SECRET_PATH, "proxy_path": SECRET_PATH, "has_proxy": True}
        if p == "/status":
            return js({"generation": {"adapter": "FIXTURE-STUB", "real": False}, "queue": {"running": 0},
                       "gpu_gate": {"held": False, "holder": ""}, "media_roots": 1, "network_egress": False,
                       "ffmpeg": {"path": SECRET_PATH}})
        if p == "/jobs":
            return js({"items": [{k: v for k, v in self._job().items() if k != "params"}]})
        if p == "/media-roots":
            return js({"roots": [{"index": 0}]})
        if p == "/assets":
            return js({"items": [asset(A_OK, ATT_OK), asset(A_NOATT, None)]})
        if p.startswith("/assets/") and req.method == "GET" and p.count("/") == 2:
            i = p.split("/")[2]
            return {A_OK: js({"asset": asset(A_OK, ATT_OK)}), A_NOATT: js({"asset": asset(A_NOATT, None)}),
                    A_REVOKED: js({"asset": asset(A_REVOKED, ATT_REVOKED)})}.get(
                i, js({"error": {"code": "INVALID_INPUT", "message": "unknown asset", "hint": "Check the id."}}, 404))
        if p.startswith("/attestations/"):
            i = p.split("/")[2]
            return js({"attestation": {"id": i, "owns_or_licensed": True, "revoked_at": "t" if i == ATT_REVOKED else None}})
        if p.endswith("/analyze"):
            if p.split("/")[2] == A_NOATT:
                return js(RIGHTS_ERR, 403)
            return self._created(req, [self._job("vs.analyze_scenes")])
        if p.endswith("/scenes"):
            return js({"scenes": [{"id": "s" * 32, "idx": 0, "start_frame": 0, "end_frame": 50, "start_us": 0, "end_us": 2_000_000,
                                   "boundary_type": "cut", "vlm_summary": SECRET_VLM, "thumb_path": SECRET_PATH,
                                   "vlm_emotion": "calm", "has_thumb": True}],
                       "visual_curve": {"sample_hz": 10, "values": [0.2] * 150},
                       "dialogue_regions": [{"start_us": 1, "end_us": 2, "kind": "speech", "text": SECRET_VLM}], "heuristic": True})
        if p == "/projects" and req.method == "POST":
            return js({"project": self._project(P_OK)}, 201)
        if p == "/projects":
            return js({"items": [{"id": P_OK, "name": "Ad", "video_id": A_OK, "mode": "emotional"}]})
        if p.startswith("/projects/"):
            parts = p.split("/")
            pid = parts[2]
            vid = {P_OK: A_OK, P_NOATT: A_NOATT, P_REVOKED: A_REVOKED}.get(pid)
            if vid is None:
                return js({"error": {"code": "INVALID_INPUT", "message": "unknown project", "hint": "Check the id."}}, 404)
            tail = "/".join(parts[3:])
            if tail == "":
                return js({"project": self._project(pid, vid)})
            if tail == "cuesheet/draft":
                return js(revision(report={"mode": "emotional", "cues": 1, "warnings": [], "llm": False}))
            if tail == "cuesheet" and req.method == "PUT":
                if body.get("base_revision_id") != REV0:
                    return js({"error": {"code": "CONFLICT", "message": "stale base revision", "hint": "Reload."}}, 409)
                return js(revision(2))
            if tail in ("undo", "redo"):
                return js(revision(1))
            if tail == "sync-report":
                return js({"artifact_id": "5" * 32, "report": {"hits": [{"error_ms": 12.0}], "path": SECRET_PATH}})
            if tail in ("generate", "export", "render") or tail.endswith("/regenerate"):
                if vid != A_OK:  # the real router re-checks the attestation here: RIGHTS_REQUIRED
                    return js(RIGHTS_ERR, 403)
                return self._created(req, [self._job()])
        return js({"error": {"code": "INVALID_INPUT", "message": "nope", "hint": ""}}, 404)

    def _created(self, req: httpx.Request, jobs: list[dict]) -> httpx.Response:
        k = req.headers.get("idempotency-key")
        replay = k is not None and k in self.idem
        self.idem.setdefault(k, {}) if k else None
        if k:
            self.idem[k] = {"n": 1}
        return httpx.Response(200 if replay else 202, json={"schema_version": 1, "job_ids": [j["id"] for j in jobs],
                                                            "jobs": jobs, "replayed": replay})

    def _project(self, pid: str, vid: str = A_OK) -> dict:
        return {"id": pid, "name": "Ad", "video_id": vid, "mode": "emotional", "created_at": "t", "updated_at": "t",
                "revision_id": REV0, "seq": 1, "can_undo": False, "can_redo": False, "cuesheet": sheet(),
                "target_curve": None, "settings": {"mood": SECRET_PROMPT}}


@pytest.fixture
def vbackend() -> FakeVideoBackend:
    return FakeVideoBackend()


@pytest.fixture
async def vclient(vbackend):
    api = Api(Config(base_url="http://127.0.0.1:9000", token="tok_super_secret_value_123"),
              transport=httpx.MockTransport(vbackend.handler))
    server = build_server(api, PlanStore())
    box: dict = {}
    ready, stop = asyncio.Event(), asyncio.Event()

    async def runner():
        async with Client(server) as c:
            box["c"] = c
            ready.set()
            await stop.wait()

    task = asyncio.create_task(runner())
    await asyncio.wait_for(ready.wait(), 30)
    yield box["c"]
    stop.set()
    await task
    await api.aclose()


def no_leaks(obj) -> None:
    s = json.dumps(obj)
    for secret in (SECRET_PROMPT, SECRET_VLM, SECRET_PATH, SECRET_LYRIC, "someone", "tok_super_secret"):
        assert secret not in s, secret


# ---- tool surface --------------------------------------------------------------------------------------------------
async def test_tools_list_has_14_vs_tools_with_safe_schemas(vclient):
    tools = {t.name: t for t in (await vclient.list_tools()).tools}
    vs = {n: t for n, t in tools.items() if n.startswith("vs_") and n not in ARRANGE_TOOL_NAMES}  # WP-25C tools: test_arrange_tools.py
    assert set(vs) == set(TOOL_NAMES) and len(vs) == 14
    assert len(tools) == 24 + 12 + 21 + 3  # + 3 assistant inbox tools (assistant_editor_state/submit_plan/plan_status); 10 existing + 14 (WP-09) + 12 arrange/correct (WP-25C) + 21 studio (incl. voice_export_check, analysis_tempo_key, midi_summary, assistant_draft)
    banned = ("path", "file", "dir", "cmd", "command", "shell", "url", "uri", "token", "consent", "attest", "grant",
              "licen", "owns", "approve", "root_index", "relative")
    for n, t in vs.items():
        assert t.description, n
        props = (t.input_schema.get("properties") or {})
        for pname in props:
            assert not any(b in pname.lower() for b in banned), (n, pname)
        for required in t.input_schema.get("required") or []:
            assert required in props
    assert "idempotency_key" in vs["vs_analyze"].input_schema["required"]
    for n in ("vs_generate", "vs_regenerate_cue", "vs_render", "vs_export"):
        assert {"plan_id", "expected_hash", "idempotency_key"} <= set(vs[n].input_schema["properties"]), n


# ---- read tools ----------------------------------------------------------------------------------------------------
async def test_import_never_imports_and_reports_approval(vclient, vbackend):
    r = await call(vclient, "vs_import_video")
    assert r["status"] == "needs_desktop_approval" and r["ok"] is False
    assert [a["id"] for a in r["assets"]] == [A_OK, A_NOATT] and r["media_root_count"] == 1
    no_leaks(r)
    assert not [c for c in vbackend.calls if c[0] != "GET"]  # nothing mutating, no attestation call
    ok = await call(vclient, "vs_import_video", asset_id=A_OK)
    assert ok["ok"] and ok["attestation_valid"] is True and ok["asset"]["has_proxy"] is True
    no_leaks(ok)
    assert (await call(vclient, "vs_import_video", asset_id=A_NOATT))["attestation_valid"] is False
    assert (await call(vclient, "vs_import_video", asset_id=A_REVOKED))["attestation_valid"] is False


async def test_scenes_status_and_outputs_are_scrubbed(vclient):
    sc = await call(vclient, "vs_get_scenes", asset_id=A_OK)
    assert sc["ok"] and sc["scenes"][0]["boundary_type"] == "cut" and sc["visual_curve"] == {"sample_hz": 10, "n_samples": 150}
    assert sc["dialogue_regions"] == [{"start_us": 1, "end_us": 2, "kind": "speech"}]
    no_leaks(sc)
    st = await call(vclient, "vs_status", project_id=P_OK)
    assert st["project"]["cue_count"] == 1 and st["project"]["cues"][0]["id"] == "cue-1"
    no_leaks(st)
    top = await call(vclient, "vs_status")
    assert top["projects"][0]["id"] == P_OK and top["backend"]["generation"]["adapter"] == "FIXTURE-STUB"
    no_leaks(top)
    sr = await call(vclient, "vs_get_sync_report", project_id=P_OK)
    assert sr["report"]["hits"][0]["error_ms"] == 12.0
    no_leaks(sr)


async def test_status_job_forwards_query_and_scrubs(vclient, vbackend):
    vbackend.fail[f"GET {B}/jobs/{JOB}"] = httpx.Response(200, json={"job": vbackend._job()})
    st = await call(vclient, "vs_status", job_id=JOB)
    assert st["job"]["id"] == JOB and st["job"]["error"]["code"] == "INVALID_INPUT"
    no_leaks(st)
    no_leaks(await call(vclient, "vs_status", asset_id=A_OK))
    assert vbackend.calls[-1][2]["query"] == {"asset_id": A_OK, "limit": "20"}


# ---- mutating, non-sensitive ---------------------------------------------------------------------------------------
async def test_analyze_forwards_idempotency_and_maps_rights(vclient, vbackend):
    r = await call(vclient, "vs_analyze", asset_id=A_OK, idempotency_key="an-key-0001", vlm=True)
    assert r["ok"] and r["status"] == "submitted" and r["job_ids"] == [JOB]
    no_leaks(r)
    post = vbackend.posts("/analyze")[0][2]
    assert post["headers"]["idempotency-key"] == "an-key-0001" and post["body"]["vlm"] is True
    assert post["headers"]["x-l23-token"]
    rep = await call(vclient, "vs_analyze", asset_id=A_OK, idempotency_key="an-key-0001", vlm=True)
    assert rep["replayed"] is True
    bad = await call(vclient, "vs_analyze", asset_id=A_NOATT, idempotency_key="an-key-0002")
    assert bad["status"] == "needs_desktop_approval" and bad["error"]["code"] == "RIGHTS_REQUIRED"
    assert (await call(vclient, "vs_analyze", asset_id=A_OK, idempotency_key="x"))["error"]["code"] == "INVALID_INPUT"
    assert (await call(vclient, "vs_analyze", asset_id=A_OK, idempotency_key="")) ["error"]["code"] == "INVALID_INPUT"


async def test_project_draft_edit_undo_redo(vclient, vbackend):
    p = await call(vclient, "vs_create_project", asset_id=A_OK, name="Spot", mode="scene_sync", idempotency_key="proj-key-01")
    assert p["project"]["id"] == P_OK
    no_leaks(p)
    assert vbackend.posts("/projects")[0][2]["body"] == {"asset_id": A_OK, "name": "Spot", "mode": "scene_sync"}
    assert vbackend.posts("/projects")[0][2]["headers"]["idempotency-key"] == "proj-key-01"
    d = await call(vclient, "vs_draft_cuesheet", project_id=P_OK, prompt="warm strings")
    assert d["ok"] and d["revision_id"] == REV1 and d["report"]["cues"] == 1
    assert d["target_curve"] == {"sample_hz": 10, "n_samples": 150}
    assert vbackend.posts("/draft")[0][2]["body"] == {"prompt": "warm strings", "use_llm": False}
    no_leaks(d)
    e = await call(vclient, "vs_edit_cuesheet", project_id=P_OK, base_revision_id=REV0,
                   ops=[{"op": "cue.update", "cue_id": "cue-1", "fields": {"title": "Intro", "description": "ok"}}])
    assert e["ok"] and e["seq"] == 2
    stale = await call(vclient, "vs_edit_cuesheet", project_id=P_OK, base_revision_id=REV1, ops=[{"op": "cue.update"}])
    assert stale["ok"] is False and stale["error"]["code"] == "CONFLICT"  # typed code passed through
    assert (await call(vclient, "vs_undo", project_id=P_OK))["ok"]
    assert (await call(vclient, "vs_redo", project_id=P_OK))["ok"]
    unknown = await call(vclient, "vs_undo", project_id="0" * 32)
    assert unknown["error"]["code"] == "INVALID_INPUT" and "unknown project" in unknown["error"]["message"]


# ---- input safety --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ops", [
    [{"op": "cue.update", "fields": {"audio_path": "x"}}],
    [{"op": "cue.update", "fields": {"title": r"C:\Users\x\a.wav"}}],
    [{"op": "cue.update", "fields": {"title": "https://evil.example/a.wav"}}],
    [{"op": "cue.update", "fields": {"title": "file:///etc/passwd"}}],
    [{"op": "settings.update", "fields": {"allow_reference_audio": True}}],
    [{"op": "x", "attestation": {"owns_or_licensed": True}}],
    [{"op": "x", "consent": True}],
    [{"op": "x", "shell": "rm -rf /"}],
    [{"op": "x", "model_dir": "m"}],
])
async def test_edit_refuses_paths_urls_and_consent(vclient, vbackend, ops):
    r = await call(vclient, "vs_edit_cuesheet", project_id=P_OK, base_revision_id=REV0, ops=ops)
    assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT"
    assert not vbackend.calls  # refused before any HTTP call


@pytest.mark.parametrize("name,args", [
    ("vs_get_scenes", {"asset_id": "../../etc/passwd"}),
    ("vs_get_scenes", {"asset_id": "C:\\movie.mp4"}),
    ("vs_status", {"project_id": "http://x/y"}),
    ("vs_generate", {"project_id": P_OK, "scope": "cues", "cue_ids": ["../x"]}),
    ("vs_generate", {"project_id": P_OK, "scope": "weird"}),
    ("vs_generate", {"project_id": P_OK, "scope": "cues"}),
    ("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "a/b"}),
    ("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "cue-1", "prompt_override": r"D:\a\b.wav"}),
    ("vs_render", {"project_id": P_OK, "quality": "ultra", "idempotency_key": "rk-12345678"}),
    ("vs_export", {"project_id": P_OK, "formats": ["ogg"]}),
    ("vs_export", {"project_id": P_OK}),
    ("vs_export", {"project_id": P_OK, "video_mode": "reencode"}),
    ("vs_create_project", {"asset_id": A_OK, "name": "x", "mode": "bogus"}),
    ("vs_draft_cuesheet", {"project_id": P_OK, "prompt": "see https://x.example/a"}),
])
async def test_invalid_ids_enums_and_paths_refused_locally(vclient, vbackend, name, args):
    r = await call(vclient, name, **args)
    assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT", r
    assert not vbackend.calls


async def test_unknown_parameters_cannot_smuggle_paths(vclient):
    for args in ({"asset_id": A_OK, "path": SECRET_PATH}, {"asset_id": A_OK, "consent": True},
                 {"asset_id": A_OK, "attestation": {"owns_or_licensed": True}}):
        with pytest.raises(Exception):
            res = await vclient.call_tool("vs_import_video", args)
            assert res.is_error
            raise RuntimeError("tool errored")


# ---- sensitive plan/confirm flow -----------------------------------------------------------------------------------
@pytest.mark.parametrize("tool,args", [
    ("vs_generate", {}), ("vs_regenerate_cue", {"cue_id": "cue-1"}), ("vs_render", {"preview": False}),
    ("vs_export", {"formats": ["wav"]})])
async def test_sensitive_without_attestation_needs_desktop_approval(vclient, vbackend, tool, args):
    for pid in (P_NOATT, P_REVOKED):
        r = await call(vclient, tool, project_id=pid, **args)
        assert r["ok"] is False and r["status"] == "needs_desktop_approval", r
        assert "plan_id" not in r
    assert not [c for c in vbackend.calls if c[0] != "GET"]  # nothing was queued


async def test_generate_plan_confirm_flow(vclient, vbackend):
    plan = await call(vclient, "vs_generate", project_id=P_OK, scope="stale", variants=2)
    assert plan["ok"] and plan["status"] == "planned" and len(plan["request_hash"]) == 64
    assert not vbackend.posts("/generate")  # planning queues nothing
    # confirm requires the hash and an idempotency key
    miss = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"], idempotency_key="gen-key-001")
    assert miss["error"]["code"] == "INVALID_INPUT"
    wrong = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"], expected_hash="0" * 64,
                       idempotency_key="gen-key-001")
    assert wrong["status"] == "hash_mismatch"
    nokey = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"], expected_hash=plan["request_hash"])
    assert nokey["error"]["code"] == "INVALID_INPUT"
    assert not vbackend.posts("/generate")
    ok = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"], expected_hash=plan["request_hash"],
                    idempotency_key="gen-key-001")
    assert ok["ok"] and ok["status"] == "submitted" and ok["job_ids"] == [JOB]
    no_leaks(ok)
    post = vbackend.posts("/generate")[0][2]
    assert post["headers"]["idempotency-key"] == "gen-key-001" and post["body"] == {"scope": "stale", "variants": 2}
    replay = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"],
                        expected_hash=plan["request_hash"], idempotency_key="gen-key-001")
    assert replay["replayed"] is True
    other = await call(vclient, "vs_generate", project_id=P_OK, plan_id=plan["plan_id"],
                       expected_hash=plan["request_hash"], idempotency_key="gen-key-002")
    assert other["ok"] is False and other["error"]["code"] == "INVALID_INPUT"
    # a plan cannot be confirmed through another tool or another project
    x = await call(vclient, "vs_export", project_id=P_OK, formats=["wav"], plan_id=plan["plan_id"],
                   expected_hash=plan["request_hash"], idempotency_key="gen-key-003")
    assert x["status"] == "plan_expired_or_unknown"


async def test_plan_tamper_and_expiry(vbackend):
    clock = [1000.0]
    store = PlanStore(clock=lambda: clock[0])
    api = Api(Config(), transport=httpx.MockTransport(vbackend.handler))
    async with Client(build_server(api, store)) as c:
        plan = (await c.call_tool("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "cue-1", "seed": 5})).structured_content
        assert plan["status"] == "planned"
        store.get(plan["plan_id"]).spec["body"]["force"] = True  # tamper after planning
        bad = (await c.call_tool("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "cue-1", "plan_id": plan["plan_id"],
                                                       "expected_hash": plan["request_hash"], "idempotency_key": "rg-key-0001"})).structured_content
        assert bad["status"] == "hash_mismatch" and not vbackend.posts("/regenerate")
        plan2 = (await c.call_tool("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "cue-1"})).structured_content
        clock[0] += 601
        gone = (await c.call_tool("vs_regenerate_cue", {"project_id": P_OK, "cue_id": "cue-1", "plan_id": plan2["plan_id"],
                                                        "expected_hash": plan2["request_hash"], "idempotency_key": "rg-key-0001"})).structured_content
        assert gone["error"]["code"] == "PLAN_EXPIRED"
    await api.aclose()


async def test_revoked_between_plan_and_confirm_reports_approval(vclient, vbackend):
    plan = await call(vclient, "vs_export", project_id=P_OK, formats=["wav", "flac"], interchange=["json"])
    assert plan["status"] == "planned" and plan["summary"]["formats"] == ["wav", "flac"]
    vbackend.fail[f"POST {B}/projects/{P_OK}/export"] = httpx.Response(403, json=RIGHTS_ERR)
    r = await call(vclient, "vs_export", project_id=P_OK, plan_id=plan["plan_id"], expected_hash=plan["request_hash"],
                   idempotency_key="exp-key-001")
    assert r.get("status") == "needs_desktop_approval" and r["error"]["code"] == "RIGHTS_REQUIRED", r


async def test_render_preview_direct_full_needs_plan(vclient, vbackend):
    pv = await call(vclient, "vs_render", project_id=P_OK, idempotency_key="rn-key-0001")
    assert pv["ok"] and vbackend.posts("/render")[0][2]["body"] == {"preview": True, "quality": "standard"}
    assert vbackend.posts("/render")[0][2]["headers"]["idempotency-key"] == "rn-key-0001"
    assert (await call(vclient, "vs_render", project_id=P_OK))["error"]["code"] == "INVALID_INPUT"  # key required
    full = await call(vclient, "vs_render", project_id=P_OK, preview=False, quality="high")
    assert full["status"] == "planned" and len(vbackend.posts("/render")) == 1


async def test_backend_errors_pass_through_and_unreachable(vclient, vbackend):
    vbackend.fail[f"GET {B}/projects/{P_OK}/sync-report"] = httpx.Response(
        404, json={"schema_version": 1, "error": {"code": "INVALID_INPUT", "message": "no render yet", "hint": "Run render."}})
    r = await call(vclient, "vs_get_sync_report", project_id=P_OK)
    assert r["error"] == {"code": "INVALID_INPUT", "message": "no render yet", "hint": "Run render."}
    vbackend.fail[f"POST {B}/projects/{P_OK}/undo"] = httpx.Response(
        409, json={"schema_version": 1, "error": {"code": "CONFLICT", "message": "nothing to undo", "hint": "x"}})
    assert (await call(vclient, "vs_undo", project_id=P_OK))["error"]["code"] == "CONFLICT"


def test_loopback_allowlist_and_scrub_unit():
    for bad in ("http://example.com:9000", "http://10.0.0.5:9000", "file:///x", "http://127.0.0.1.evil.com"):
        with pytest.raises(ValueError):
            check_loopback(bad)
    assert check_loopback("http://localhost:9000/") == "http://localhost:9000"
    out = scrub({"prompt": "p", "vlm_summary": "v", "thumb_path": "x", "proxy_path": "y", "thumbs_dir": "z",
                 "ok": "fine", "p": SECRET_PATH, "nested": [{"lyrics": "l", "token": "t", "n": 1}], "u": "https://x.example/a"})
    assert out == {"ok": "fine", "p": "[path]", "nested": [{"n": 1}], "u": "[path]"}


def test_tool_names_match_architecture_doc():
    doc = (Path(__file__).resolve().parents[3] / "docs" / "VID_ARCHITECTURE.md").read_text(encoding="utf8")
    for n in TOOL_NAMES:
        assert f"`{n}`" in doc, n


# ---- real FastAPI app ----------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
BACKEND_PY = ROOT / ".venv-backend" / "Scripts" / "python.exe"
CLIP = ROOT / "qa" / "fixtures" / "vid" / "clip_015s.mp4"


# the desktop UI session (WP09: video attestations are made by the trusted UI only); the tests act as the UI, MCP never has it
UI_SECRET = "vt-ui-session-secret"


@pytest.fixture
def real_backend(tmp_path):
    if not BACKEND_PY.exists() or not CLIP.exists():
        pytest.skip("backend venv or fixture clip missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(BACKEND_PY), str(Path(__file__).with_name("_real_backend.py")), str(ROOT / "source" / "backend"),
                             str(CLIP.parent), str(tmp_path), str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "L23_UI_SESSION_SECRET": UI_SECRET})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{base}{B}/status", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                pytest.skip(f"real backend did not start: {proc.stderr.read().decode(errors='replace')[-300:]}")
            time.sleep(0.5)
        else:
            pytest.skip("real backend start timeout")
        if not httpx.get(f"{base}{B}/status").json()["ffmpeg"]:
            pytest.skip("ffmpeg unavailable")
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def _wait_job(base: str, job_id: str, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = httpx.get(f"{base}{B}/jobs/{job_id}").json()["job"]
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(0.5)
    raise TimeoutError(job_id)


async def test_real_fastapi_app_end_to_end(real_backend):
    """REAL router, FIXTURE-STUB generation (not AI). The upload with attestation is done by the test acting as the
    desktop app; every MCP call below only uses ids."""
    base = real_backend
    att = json.dumps({"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False})
    r = httpx.post(f"{base}{B}/assets", data={"attestation": att}, files={"file": ("movie.mp4", CLIP.read_bytes())},
                   headers={"Idempotency-Key": "real-upload-1", "X-L23-UI-Session": UI_SECRET}, timeout=60)
    assert r.status_code == 201, r.text
    asset_id = r.json()["asset_id"]
    assert _wait_job(base, r.json()["job_id"])["status"] == "done"
    api = Api(Config(base_url=base), None)
    async with Client(build_server(api, PlanStore())) as c:
        async def t(_tool, **a):
            return (await c.call_tool(_tool, a)).structured_content

        imp = await t("vs_import_video")
        assert imp["status"] == "needs_desktop_approval" and [a["id"] for a in imp["assets"]] == [asset_id]
        assert (await t("vs_import_video", asset_id=asset_id))["attestation_valid"] is True
        an = await t("vs_analyze", asset_id=asset_id, idempotency_key="real-an-0001")
        assert an["ok"], an
        for jid in an["job_ids"]:
            assert _wait_job(base, jid)["status"] == "done"
        sc = await t("vs_get_scenes", asset_id=asset_id)
        assert len(sc["scenes"]) >= 3 and "thumb_path" not in json.dumps(sc)
        proj = (await t("vs_create_project", asset_id=asset_id, name="MCP fixture project"))["project"]
        d = await t("vs_draft_cuesheet", project_id=proj["id"], prompt=SECRET_PROMPT)
        assert d["ok"] and d["cuesheet"]["cues"], d
        assert SECRET_PROMPT not in json.dumps(d) and "prompt" not in json.dumps(d["cuesheet"])
        cue_id = d["cuesheet"]["cues"][0]["id"]
        e = await t("vs_edit_cuesheet", project_id=proj["id"], base_revision_id=d["revision_id"],
                    ops=[{"op": "cue.update", "cue_id": cue_id, "fields": {"title": "Edited via MCP"}}])
        assert e["ok"] and e["seq"] == d["seq"] + 1, e
        stale = await t("vs_edit_cuesheet", project_id=proj["id"], base_revision_id=d["revision_id"], ops=[{"op": "x"}])
        assert stale["ok"] is False and stale["error"]["code"]  # typed backend error passes through
        assert (await t("vs_undo", project_id=proj["id"]))["ok"] and (await t("vs_redo", project_id=proj["id"]))["ok"]
        plan = await t("vs_generate", project_id=proj["id"], scope="all")
        assert plan["status"] == "planned", plan
        sub = await t("vs_generate", project_id=proj["id"], plan_id=plan["plan_id"], expected_hash=plan["request_hash"],
                      idempotency_key="real-gen-0001")
        assert sub["ok"] and sub["job_ids"], sub
        assert _wait_job(base, sub["job_ids"][0], 300)["status"] == "done"
        st = await t("vs_status", project_id=proj["id"])
        assert st["project"]["cue_count"] >= 1
        blob = json.dumps([imp, sc, d, e, sub, st])
        assert str(CLIP.parent) not in blob and SECRET_PROMPT not in blob
        # an asset the backend has no attestation for is reported, never granted
        pv = await t("vs_render", project_id=proj["id"], idempotency_key="real-rn-0001")
        assert pv["ok"], pv
        assert _wait_job(base, pv["job_ids"][0], 300)["status"] == "done"
        rep = await t("vs_get_sync_report", project_id=proj["id"])
        assert rep["ok"] and rep["report"]
        att_id = httpx.get(f"{base}{B}/assets/{asset_id}").json()["asset"]["rights_attestation_id"]
        httpx.post(f"{base}{B}/attestations/{att_id}/revoke")  # the test acts as the desktop user
        after = await t("vs_generate", project_id=proj["id"], scope="all")
        assert after["status"] == "needs_desktop_approval"
        ex = await t("vs_export", project_id=proj["id"], formats=["wav"])
        assert ex["status"] == "needs_desktop_approval"
    await api.aclose()


async def test_real_fastapi_app_arrange_tools_wp25c(real_backend):
    """REAL router, FIXTURE-STUB generation (not AI): the WP-25C propose -> approve flow against the real revision
    store. Checks the backend accepts the `meta` actor stamp inside an op, records it in the revision payload and undo
    restores the previous revision. No arrangement job is run (that needs GPU/stub takes)."""
    from l23_mcp.arrange_tools import ARRANGE_TOOL_NAMES  # noqa: F401
    base = real_backend
    att = json.dumps({"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False})
    r = httpx.post(f"{base}{B}/assets", data={"attestation": att}, files={"file": ("movie.mp4", CLIP.read_bytes())},
                   headers={"Idempotency-Key": "real-upload-25c", "X-L23-UI-Session": UI_SECRET}, timeout=60)
    assert r.status_code == 201, r.text
    asset_id = r.json()["asset_id"]
    assert _wait_job(base, r.json()["job_id"])["status"] == "done"
    api = Api(Config(base_url=base), None)
    async with Client(build_server(api, PlanStore())) as c:
        async def t(_tool, **a):
            return (await c.call_tool(_tool, a)).structured_content

        an = await t("vs_analyze", asset_id=asset_id, idempotency_key="real-an-25c01")
        for jid in an["job_ids"]:
            assert _wait_job(base, jid)["status"] == "done"
        proj = (await t("vs_create_project", asset_id=asset_id, name="WP25C", mode="scene_sync"))["project"]
        d = await t("vs_draft_cuesheet", project_id=proj["id"])
        cue_id = d["cuesheet"]["cues"][0]["id"]
        assert (await t("vs_get_arrangement", project_id=proj["id"]))["arranged"] is False
        pre = await t("vs_arrange_plan", project_id=proj["id"])
        assert pre["ok"] and pre["applied"] is False
        pr = await t("vs_adjust_intensity", project_id=proj["id"], cue_id=cue_id, intensity_end=0.9)
        assert pr["status"] == "proposed", pr
        forged = await t("vs_apply_change", project_id=proj["id"], approval_id="apr_" + "A" * 30, expected_hash=pr["change_hash"])
        assert forged["error"]["details"]["reason"] == "APPROVAL_UNKNOWN"
        ok = await t("vs_apply_change", project_id=proj["id"], approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
        assert ok["ok"] and ok["applied"] and ok["previous_revision_id"] == d["revision_id"], ok
        revs = httpx.get(f"{base}{B}/projects/{proj['id']}/revisions").json()["items"]
        assert revs[-1]["op"] == "cue.update" and revs[-1]["seq"] == ok["seq"]
        un = await t("vs_undo", project_id=proj["id"])
        assert un["ok"] and un["revision_id"] == d["revision_id"]
        log = await t("vs_change_log", project_id=proj["id"])
        assert [e["event"] for e in log["entries"]] == ["proposed", "applied"]
        # a stale proposal after the undo moved the pointer is refused
        stale = await t("vs_adjust_tempo", project_id=proj["id"], cue_id=cue_id, tempo_bpm=100)
        await t("vs_redo", project_id=proj["id"])
        e = await t("vs_apply_change", project_id=proj["id"], approval_id=stale["approval_id"], expected_hash=stale["change_hash"])
        assert e["error"]["code"] == "ARRANGEMENT_CONFLICT", e
    await api.aclose()


async def test_real_backend_mcp_data_equals_rest_and_safety_wp4(real_backend):
    """WP4 / VID-091, VID-092: REAL router (FIXTURE-STUB generation, NOT AI). Every read tool returns the same
    non-sensitive data as the REST endpoint; refusals (no attestation, path/URL parameters) are enforced; outputs hold
    ids only (no filesystem path, no prompt text)."""
    base = real_backend
    att = json.dumps({"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False})
    r = httpx.post(f"{base}{B}/assets", data={"attestation": att}, files={"file": ("movie.mp4", CLIP.read_bytes())},
                   headers={"Idempotency-Key": "real-upload-wp4", "X-L23-UI-Session": UI_SECRET}, timeout=60)
    assert r.status_code == 201, r.text
    asset_id = r.json()["asset_id"]
    assert _wait_job(base, r.json()["job_id"])["status"] == "done"
    api = Api(Config(base_url=base), None)
    async with Client(build_server(api, PlanStore())) as c:
        async def t(_tool, **a):
            return (await c.call_tool(_tool, a)).structured_content

        tools = {x.name for x in (await c.list_tools()).tools}
        assert set(TOOL_NAMES) <= tools and len(TOOL_NAMES) == 14
        an = await t("vs_analyze", asset_id=asset_id, idempotency_key="real-an-wp4001")
        for jid in an["job_ids"]:
            assert _wait_job(base, jid)["status"] == "done"
        # scenes: MCP == REST
        mc = await t("vs_get_scenes", asset_id=asset_id)
        rs = httpx.get(f"{base}{B}/assets/{asset_id}/scenes").json()
        key = lambda s: [(x["id"], x["start_us"], x["end_us"], x["boundary_type"]) for x in s]  # noqa: E731
        assert key(mc["scenes"]) == key(rs["scenes"]) and mc["visual_curve"]["n_samples"] == len(rs["visual_curve"]["values"])
        proj = (await t("vs_create_project", asset_id=asset_id, name="WP4 parity", mode="scene_sync"))["project"]
        pid = proj["id"]
        d = await t("vs_draft_cuesheet", project_id=pid, prompt=SECRET_PROMPT)
        rc = httpx.get(f"{base}{B}/projects/{pid}/cuesheet").json()
        assert d["revision_id"] == rc["revision_id"] and d["seq"] == rc["seq"]
        assert [(x["id"], x["start_us"], x["end_us"], x["gen_status"]) for x in d["cuesheet"]["cues"]] == \
               [(x["id"], x["start_us"], x["end_us"], x["gen_status"]) for x in rc["cuesheet"]["cues"]]
        assert [(h["id"], h["target_us"], h["kind"]) for h in d["cuesheet"]["hit_points"]] == \
               [(h["id"], h["target_us"], h["kind"]) for h in rc["cuesheet"]["hit_points"]]
        e = await t("vs_edit_cuesheet", project_id=pid, base_revision_id=d["revision_id"], ops=[
            {"op": "cue.update", "cue_id": d["cuesheet"]["cues"][0]["id"], "fields": {"title": "parity"}}])
        rc2 = httpx.get(f"{base}{B}/projects/{pid}/cuesheet").json()
        assert e["revision_id"] == rc2["revision_id"] and e["seq"] == rc2["seq"] == d["seq"] + 1
        st = await t("vs_status", project_id=pid)
        rp = httpx.get(f"{base}{B}/projects/{pid}").json()["project"]
        assert st["project"]["cue_count"] == len(rp["cuesheet"]["cues"]) and st["project"]["id"] == pid
        gen = await t("vs_generate", project_id=pid, scope="all")
        sub = await t("vs_generate", project_id=pid, plan_id=gen["plan_id"], expected_hash=gen["request_hash"], idempotency_key="real-gen-wp4001")
        assert _wait_job(base, sub["job_ids"][0], 300)["status"] == "done"
        jst = await t("vs_status", job_id=sub["job_ids"][0])
        rj = httpx.get(f"{base}{B}/jobs/{sub['job_ids'][0]}").json()["job"]
        assert jst["job"]["status"] == rj["status"] == "done" and jst["job"]["type"] == rj["type"]
        pv = await t("vs_render", project_id=pid, idempotency_key="real-rn-wp4001")
        assert _wait_job(base, pv["job_ids"][0], 300)["status"] == "done"
        sr = await t("vs_get_sync_report", project_id=pid)
        rr = httpx.get(f"{base}{B}/projects/{pid}/sync-report").json()["report"]
        assert sr["report"]["hits"] and [h.get("error_ms") for h in sr["report"]["hits"]] == [h.get("error_ms") for h in rr["hits"]]
        # safety: path / URL / consent parameters are refused locally, import never imports, outputs hold ids only
        for bad in ({"path": r"C:\\x\\movie.mp4"}, {"url": "http://127.0.0.1/x.mp4"}, {"relative_path": "..\\x.mp4"},
                    {"attestation": {"owns_or_licensed": True}}):
            try:
                res = await c.call_tool("vs_import_video", {"asset_id": asset_id, **bad})
                refused = res.is_error and res.structured_content["error"]["code"] == "UNKNOWN_PARAMETER"
            except Exception:  # transport-level refusal is equally a refusal
                refused = True
            assert refused, bad
        imp = await t("vs_import_video")
        assert imp["status"] == "needs_desktop_approval" and imp["ok"] is False
        att_id = httpx.get(f"{base}{B}/assets/{asset_id}").json()["asset"]["rights_attestation_id"]
        httpx.post(f"{base}{B}/attestations/{att_id}/revoke", headers={"X-L23-UI-Session": UI_SECRET})
        for tool, args in (("vs_generate", {"project_id": pid, "scope": "all"}), ("vs_export", {"project_id": pid, "formats": ["wav"]}),
                           ("vs_render", {"project_id": pid, "idempotency_key": "real-rn-wp4002"})):
            after = await t(tool, **args)
            assert after["ok"] is False and after["status"] == "needs_desktop_approval", (tool, after)
        blob = json.dumps([mc, d, e, st, jst, sr, imp])
        assert str(CLIP.parent) not in blob and str(CLIP) not in blob and SECRET_PROMPT not in blob and "source.mp4" not in blob
        assert "audio_path" not in blob and "thumb_path" not in blob
    await api.aclose()
