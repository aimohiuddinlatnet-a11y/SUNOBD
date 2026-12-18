"""Tests for the general music MCP tools (MCP-004/006/007/008/010): fake backend plus one REAL-router test.

FIXTURE NOTICE: FakeStudioBackend is a hand-written stand-in (httpx.MockTransport); its data is synthetic and proves
nothing about audio or AI quality. The real-router test runs the backend's own projects/collections/tracks/l23 routers
with no model or GPU.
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
from l23_mcp.config import Config
from l23_mcp.plans import PlanStore
from l23_mcp.server import build_server
from l23_mcp.studio_tools import STUDIO_TOOL_NAMES
from mcp import Client

SECRET = r"C:\Users\someone\private\a.wav"


def lane_data():
    return {"version": 1, "lanes": [{"id": "l1", "name": "Drums", "clips": [
        {"id": "c1", "sourceLabel": "kick", "timelineStart": 1.0, "trimStart": 0.0, "trimEnd": 4.0, "sourceUrl": "/api/x"},
        {"id": "c2", "sourceLabel": "snare", "timelineStart": 5.0, "trimStart": 0.0, "trimEnd": 2.0}]}]}


class FakeStudioBackend:
    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []
        self.active_jobs: list[dict] = []
        self.no_voice_route = False
        self.tracks = [{"id": 1, "model": "ace_step", "title": "One", "favorite": False, "tags": ["a"], "created_at": "t",
                        "audio_path": SECRET, "lyrics": "x"}, {"id": 2, "model": "upload", "title": "Two", "favorite": False, "tags": []}]
        self.collections = [{"id": 1, "name": "Faves", "track_ids": [1]}]
        self.project = {"id": 1, "name": "P", "created_at": "t", "updated_at": "u1", "data": lane_data()}
        self.stems = {"status": "idle", "stems": None}

    def handler(self, req: httpx.Request) -> httpx.Response:
        m, p = req.method, req.url.path
        body = json.loads(req.content) if req.content else None
        self.calls.append((m, p + (("?" + req.url.query.decode()) if req.url.query else ""), req.headers.get("x-l23-actor", "")))
        J = lambda o, s=200: httpx.Response(s, json=o)  # noqa: E731
        if (m, p) == ("GET", "/api/l23/voice-profiles"):
            return J({"detail": "nf"}, 404) if self.no_voice_route else J({"items": [
                {"id": "v" * 32, "name": "Mine", "owner": "me", "consent_id": "c1", "model_version": "", "status": "active", "created_at": "t"}]})
        if (m, p) == ("POST", "/api/l23/jobs/check"):
            if body.get("purpose") == "training":
                return J({"schema_version": 1, "error": {"code": "RIGHTS_REQUIRED", "message": "consent does not allow purpose", "hint": "h"}}, 403)
            if body.get("commercial"):
                return J({"schema_version": 1, "error": {"code": "CONSENT_REVOKED", "message": "consent has expired", "hint": "h"}}, 403)
            return J({"rights": {"checked": True, "consent_id": "c1", "expires_at": None}})
        if (m, p) == ("GET", "/api/l23/voice/export-check"):  # VOX-012 dry run, mirrors the backend's typed answers
            q = dict(req.url.params)
            if q.get("track_id") == "3":
                return J({"schema_version": 1, "error": {"code": "CONSENT_REVOKED", "message": "consent has expired", "hint": "h"}}, 403)
            if q.get("commercial") == "true":
                return J({"schema_version": 1, "error": {"code": "RIGHTS_REQUIRED", "message": "consent does not allow commercial use", "hint": "h"}}, 403)
            return J({"schema_version": 1, "ok": True, "voice": q.get("track_id") == "2",
                      "provenance": {"ai_voice_conversion": True, "consent_id": "c1", "audio_path": SECRET} if q.get("track_id") == "2" else None})
        if (m, p) == ("GET", "/api/tracks"):
            return J({"data": [x for x in self.tracks if not x.get("deleted_at")]})  # the real backend hides the trash
        if (m, p) == ("GET", "/api/tracks/trash"):
            return J({"data": [x for x in self.tracks if x.get("deleted_at")]})
        if (m, p) == ("POST", "/api/tracks/bulk") and body.get("action") == "restore":
            for x in self.tracks:
                if x["id"] in body["ids"]:
                    x["deleted_at"] = None
            return J({"data": [x for x in self.tracks if x["id"] in body["ids"]], "missing": []})
        if (m, p) == ("GET", "/api/collections"):
            return J({"data": self.collections})
        if (m, p) == ("GET", "/api/jobs"):
            return J({"jobs": self.active_jobs})
        if p.startswith("/api/tracks/") and m == "PUT":
            t = next(x for x in self.tracks if x["id"] == int(p.split("/")[3]))
            t.update({k: v for k, v in body.items()})
            return J(t)
        if p.startswith("/api/tracks/") and m == "DELETE":
            for x in self.tracks:
                if x["id"] == int(p.split("/")[3]):
                    x["deleted_at"] = "2030-01-01T00:00:00Z"
            return J({"trashed": True})
        if p.startswith("/api/collections/") and p.endswith("/order") and m == "PUT":
            if sorted(body["track_ids"]) != sorted(self.collections[0]["track_ids"]):
                return httpx.Response(422, json={"detail": "track_ids must list exactly the tracks in the collection"})
            self.collections[0]["track_ids"] = body["track_ids"]
            return J(self.collections[0])
        if p.startswith("/api/collections/") and p.endswith("/tracks/2") and m == "PUT":
            self.collections[0]["track_ids"].append(2)
            return J(self.collections[0])
        if p == "/api/projects/1" and m == "GET":
            return J(self.project)
        if p == "/api/projects/1" and m == "PUT":
            if body.get("data") is not None:
                self.project["data"] = body["data"]
            if body.get("name"):
                self.project["name"] = body["name"]
            self.project["updated_at"] = f"u{len(self.calls)}"
            return J(self.project)
        if p.startswith("/api/projects/"):
            return J({"detail": "project not found"}, 404)
        if p == "/api/tracks/1/stems/status":
            return J(self.stems)
        if p == "/api/tracks/1/midi/status":
            return J({"sources": {"mix": {"status": "idle"}}, "urls": {}, "available": ["mix"]})
        if p == "/api/library/tracks/1/analysis":
            return J({"track_id": 1, "tempo_bpm": 96.0, "key": "A minor", "key_correlation": 0.8, "analysed_seconds": 12.0,
                      "method": {"tempo": "librosa", "key": "KS"}, "cached": False, "audio_path": SECRET})
        if p == "/api/library/tracks/1/midi/full/summary":
            return J({"track_id": 1, "source": "full", "format": 1, "track_chunks": 2, "ticks_per_quarter": 480, "notes": 3,
                      "pitch_min": 60, "pitch_max": 72, "channels": [1], "tempo_bpm": 120.0, "tempo_changes": 0,
                      "time_signature": "4/4", "duration_s": 2.0, "path": SECRET})
        if p == "/api/assistant/v1/write" and m == "POST":
            if body.get("task") == "sa3":
                return J({"detail": "boom"}, 422)
            return J({"task": body["task"], "fields": {"lyrics": "la la\nla", "caption": "warm jazz trio at " + SECRET},
                      "tokens": 10, "took_ms": 5, "device": "cpu", "model": "small-local"})
        if p in ("/api/tracks/1/stems", "/api/tracks/1/midi/full") and m == "POST":
            return J({"status": "running", "error": None})
        if p == "/api/tracks/1/stems/cancel":
            return J({"cancelled": True})
        if p == "/api/system/features":
            return J({"demucs": True, "root": SECRET})
        if p == "/api/system/resources":
            return J({"ram": {"used": 1}})
        if p == "/api/system/gpu-probe":
            return J({"status": "ok", "arch": "sm_120", "capability": "12.0", "device": "NVIDIA GeForce RTX 5090", "vram_mib": 32579,
                      "torch": "2.7.1+cu128", "torch_cuda": "12.8", "kernel_ran": True})
        if p == "/api/system/engine-versions":
            return J({"engines": {"ace_step": {"engine_version": "1.5.0", "model": "acestep-v15-turbo", "model_revision": "config.json sha256:abc"},
                                  "demucs": {"engine_version": "4.1.0", "model": "htdemucs", "model_revision": "hf snapshot cbc8"}}})
        if p == "/api/engines":
            return J({"engines": {"ace_step": {"status": "stopped", "ready": True, "on_disk": 1}, "demucs": {"ready": True},
                                  "cover": {"status": "stopped", "ready": True},
                                  "yue2": {"status": "stopped", "ready": False}}})
        return J({"detail": "nope"}, 404)

    def writes(self, prefix=""):
        return [c for c in self.calls if c[0] in ("POST", "PUT", "DELETE") and c[1].startswith(prefix) and "/jobs/check" not in c[1]]


@pytest.fixture
async def env():
    be = FakeStudioBackend()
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


async def t(c, _tool, /, **a):
    return (await c.call_tool(_tool, a)).structured_content


async def test_surface_registered_and_schemas_safe(env):
    _, c = env
    tools = {x.name: x for x in (await c.list_tools()).tools}
    assert set(STUDIO_TOOL_NAMES) <= set(tools)
    banned = ("path", "file", "dir", "cmd", "command", "shell", "url", "uri", "token", "consent", "grant", "model", "weights")
    for n in STUDIO_TOOL_NAMES:
        for pname in tools[n].input_schema.get("properties") or {}:
            assert not any(b in pname.lower().replace("profile", "") for b in banned), (n, pname)


# ---- MCP-004
async def test_voice_list_select_and_denials(env):
    be, c = env
    lst = await t(c, "voices_list")
    assert lst["ok"] and lst["profiles"][0]["name"] == "Mine" and "grant" not in json.dumps(lst["consent_note"]).lower().replace("granted", "")
    ok = await t(c, "voice_select", voice_id="v" * 32, purpose="render")
    assert ok["selected"] is True and ok["use_with"]["tool"] == "plan_job"
    den = await t(c, "voice_select", voice_id="v" * 32, purpose="training")
    assert den["selected"] is False and den["denied"]["code"] == "RIGHTS_REQUIRED"
    exp = await t(c, "voice_select", voice_id="v" * 32, purpose="render", commercial=True)
    assert exp["selected"] is False and exp["denied"]["code"] == "CONSENT_REVOKED"
    assert await t(c, "voice_select", voice_id="x" * 32) is not None
    assert (await t(c, "voice_select", voice_id="n" * 32))["error"]["code"] == "NOT_FOUND"
    assert not be.writes("/api/l23/consents")


async def test_voice_not_available_typed(env):
    be, c = env
    be.no_voice_route = True
    r = await t(c, "voices_list")
    assert r["status"] == "not_available" and r["error"]["code"] == "NOT_AVAILABLE"
    assert r["error"]["details"]["missing_routes"] == ["GET /api/l23/voice-profiles"]


async def test_vox012_voice_export_check_dry_run(env):
    be, c = env
    ok = await t(c, "voice_export_check", track_id=2)
    assert ok["exportable"] and ok["voice"] and ok["provenance"]["ai_voice_conversion"]
    assert SECRET not in json.dumps(ok)
    com = await t(c, "voice_export_check", track_id=2, commercial=True)
    assert not com["exportable"] and com["denied"]["code"] == "RIGHTS_REQUIRED"
    exp = await t(c, "voice_export_check", track_id=3)
    assert not exp["exportable"] and exp["denied"]["code"] == "CONSENT_REVOKED"
    assert not be.writes()  # nothing exported or recorded


# ---- MCP-006
async def test_library_propose_apply_and_conflict(env):
    be, c = env
    pr = await t(c, "library_propose_change", kind="track_update", track_id=1, title="Renamed", favorite=True)
    assert pr["status"] == "proposed" and not be.writes("/api/tracks/1")
    # forged / unknown approval
    bad = await t(c, "library_apply_change", approval_id="apr_" + "x" * 30, expected_hash=pr["change_hash"])
    assert bad["error"]["details"]["reason"] == "APPROVAL_UNKNOWN"
    wrong = await t(c, "library_apply_change", approval_id=pr["approval_id"], expected_hash="0" * 64)
    assert wrong["error"]["details"]["reason"] == "APPROVAL_HASH_MISMATCH"
    ok = await t(c, "library_apply_change", approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["applied"] and be.tracks[0]["title"] == "Renamed" and ok["revision"] != ok["previous_revision"]
    assert be.writes("/api/tracks/1")[0][2] == "mcp"
    again = await t(c, "library_apply_change", approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert again["error"]["details"]["reason"] == "APPROVAL_ALREADY_USED"
    # revision conflict: change the track after proposing
    pr2 = await t(c, "library_propose_change", kind="track_update", track_id=1, tags=["z"])
    be.tracks[0]["title"] = "Changed elsewhere"
    conf = await t(c, "library_apply_change", approval_id=pr2["approval_id"], expected_hash=pr2["change_hash"])
    assert conf["error"]["code"] == "ARRANGEMENT_CONFLICT" and conf["error"]["details"]["reason"] == "STALE_REVISION"
    assert be.tracks[0]["tags"] == ["a"]


async def test_library_scoped_kinds_and_refusals(env):
    be, c = env
    for kind in ("track_delete", "project_delete", "track_purge"):
        assert (await t(c, "library_propose_change", kind=kind, track_id=1))["error"]["code"] == "INVALID_INPUT"
    assert (await t(c, "library_propose_change", kind="track_update", track_id=1))["error"]["code"] == "INVALID_INPUT"
    assert (await t(c, "library_propose_change", kind="collection_rename", collection_id=1, name=""))["error"]["code"] == "INVALID_INPUT"
    pr = await t(c, "library_propose_change", kind="collection_add_track", collection_id=1, track_id=2)
    assert (await t(c, "library_apply_change", approval_id=pr["approval_id"], expected_hash=pr["change_hash"]))["applied"]
    assert be.collections[0]["track_ids"] == [1, 2]
    # MCP-006 / LIB-002: reorder with revision check
    ro = await t(c, "library_propose_change", kind="collection_reorder", collection_id=1, track_ids=[2, 1])
    assert (await t(c, "library_apply_change", approval_id=ro["approval_id"], expected_hash=ro["change_hash"]))["applied"]
    assert be.collections[0]["track_ids"] == [2, 1]
    stale = await t(c, "library_propose_change", kind="collection_reorder", collection_id=1, track_ids=[1, 2])
    be.collections[0]["track_ids"] = [1, 2]   # changed elsewhere between propose and apply
    conf = await t(c, "library_apply_change", approval_id=stale["approval_id"], expected_hash=stale["change_hash"])
    assert conf["error"]["code"] == "ARRANGEMENT_CONFLICT" and conf["error"]["details"]["reason"] == "STALE_REVISION"
    for bad in ([1, 1], [], [1, True], "x"):
        assert (await t(c, "library_propose_change", kind="collection_reorder", collection_id=1, track_ids=bad))["error"]["code"] == "INVALID_INPUT"
    trash = await t(c, "library_propose_change", kind="track_trash", track_id=2)
    assert "permanent" not in trash["summary"]["request"]
    cl = await t(c, "collections_list")
    assert cl["collections"][0]["revision"] and cl["collections"][0]["track_count"] == 2
    gt = await t(c, "library_get_track", track_id=1)
    assert gt["track"]["provenance"]["ai_output"] is True and SECRET not in json.dumps(gt)


async def test_track_trash_and_restore_work_for_trashed_tracks(env):
    """D-C1 regression: the backend hides trashed rows from GET /api/tracks; trash apply and restore must still find them."""
    be, c = env
    pr = await t(c, "library_propose_change", kind="track_trash", track_id=2)
    assert pr["status"] == "proposed"
    ok = await t(c, "library_apply_change", approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok.get("applied") is True and be.tracks[1]["deleted_at"], ok
    assert ok["revision"] != ok["previous_revision"]
    rp = await t(c, "library_propose_change", kind="track_restore", track_id=2)
    assert rp["status"] == "proposed", rp
    rk = await t(c, "library_apply_change", approval_id=rp["approval_id"], expected_hash=rp["change_hash"])
    assert rk.get("applied") is True and not be.tracks[1]["deleted_at"], rk


# ---- MCP-007
async def test_timeline_edit_stale_and_undo(env):
    be, c = env
    g = await t(c, "timeline_get", project_id=1)
    assert g["lanes"][0]["clips"][0]["timeline_start"] == 1.0 and "sourceUrl" not in json.dumps(g)
    ops = [{"op": "move_clip", "lane_id": "l1", "clip_id": "c1", "timeline_start": 2.5}]
    pr = await t(c, "timeline_propose_edit", project_id=1, ops=ops)
    assert pr["status"] == "proposed" and be.project["data"]["lanes"][0]["clips"][0]["timelineStart"] == 1.0
    ok = await t(c, "timeline_apply_edit", project_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["applied"] and be.project["data"]["lanes"][0]["clips"][0]["timelineStart"] == 2.5
    # undo
    up = await t(c, "timeline_propose_undo", project_id=1)
    assert up["status"] == "proposed"
    # a stale proposal is rejected
    pr2 = await t(c, "timeline_propose_edit", project_id=1, ops=[{"op": "set_clip_muted", "lane_id": "l1", "clip_id": "c2", "muted": True}])
    be.project["updated_at"] = "changed-by-user"
    st = await t(c, "timeline_apply_edit", project_id=1, approval_id=pr2["approval_id"], expected_hash=pr2["change_hash"])
    assert st["error"]["code"] == "ARRANGEMENT_CONFLICT" and st["error"]["details"]["reason"] == "STALE_REVISION"
    assert "muted" not in be.project["data"]["lanes"][0]["clips"][1]
    # undo refused once the project moved on
    assert (await t(c, "timeline_propose_undo", project_id=1))["error"]["code"] == "ARRANGEMENT_CONFLICT"


async def test_timeline_undo_restores_and_validation(env):
    be, c = env
    pr = await t(c, "timeline_propose_edit", project_id=1, ops=[{"op": "remove_clip", "lane_id": "l1", "clip_id": "c1"}])
    await t(c, "timeline_apply_edit", project_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert [x["id"] for x in be.project["data"]["lanes"][0]["clips"]] == ["c2"]
    up = await t(c, "timeline_propose_undo", project_id=1)
    r = await t(c, "timeline_apply_edit", project_id=1, approval_id=up["approval_id"], expected_hash=up["change_hash"])
    assert r["applied"] and [x["id"] for x in be.project["data"]["lanes"][0]["clips"]] == ["c1", "c2"]
    for bad in ([{"op": "move_clip", "lane_id": "nope", "clip_id": "c1", "timeline_start": 1}],
                [{"op": "run_script", "x": 1}], [{"op": "move_clip", "lane_id": "l1", "clip_id": "c1", "timeline_start": -3}],
                [{"op": "move_clip", "lane_id": "l1", "clip_id": "c1", "timeline_start": 1, "sourceUrl": "http://x"}],
                [{"op": "rename_lane", "lane_id": "../x", "name": "a"}], []):
        assert (await t(c, "timeline_propose_edit", project_id=1, ops=bad))["error"]["code"] == "INVALID_INPUT"
    assert (await t(c, "timeline_get", project_id=99))["error"]["code"] == "NOT_FOUND"


# ---- MCP-008
async def test_analysis_flow_licence_and_gpu_gate(env):
    be, c = env
    need = await t(c, "analysis_propose", track_id=1, kind="stems")
    assert need["status"] == "licence_acknowledgement_required" and not be.writes("/api/tracks/1/stems")
    pr = await t(c, "analysis_propose", track_id=1, kind="stems", acknowledge_internal_use_only=True)
    assert pr["summary"]["licence"]["bug"] == "B016"
    be.active_jobs = [{"id": 5, "status": "running"}]
    busy = await t(c, "analysis_apply", track_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert busy["error"]["code"] == "GPU_BUSY" and busy["error"]["retryable"] and not be.writes("/api/tracks/1/stems")
    be.active_jobs = []
    ok = await t(c, "analysis_apply", track_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["applied"] and ("POST", "/api/tracks/1/stems", "mcp") in be.calls
    st = await t(c, "analysis_status", track_id=1)
    assert st["stems"]["artifacts"] == [] and st["midi"]["artifacts"] == []     # nothing fabricated
    be.stems = {"status": "done", "stems": {"vocals": "/api/tracks/1/stems/vocals"}}
    st = await t(c, "analysis_status", track_id=1)
    assert st["stems"]["artifacts"] == [{"name": "vocals", "endpoint": "GET /api/tracks/1/stems/vocals"}]
    assert (await t(c, "analysis_propose", track_id=1, kind="midi", source="../x"))["error"]["code"] == "INVALID_INPUT"
    md = await t(c, "analysis_propose", track_id=1, kind="midi", source="full")
    assert (await t(c, "analysis_apply", track_id=2, approval_id=md["approval_id"], expected_hash=md["change_hash"]))["error"]["details"]["reason"] == "APPROVAL_MISMATCH"
    assert (await t(c, "analysis_cancel", track_id=1, kind="stems"))["cancelled"]


# ---- MCP-010
async def test_capability_report_and_provenance(env):
    _, c = env
    r = (await t(c, "capability_report"))["report"]
    assert r["licence_flags"]["demucs"]["bug"] == "B016" and r["licence_flags"]["yue2"]["company_use_blocked"] is True
    assert r["sm_120_probe"]["state"] == "VERIFIED" and r["sm_120_probe"]["arch"] == "sm_120"
    assert r["engines"]["ace_step"]["engine_version"] == "1.5.0" and r["engines"]["ace_step"]["model_revision"].startswith("config.json")
    # features has no `cover` flag: the album-art engine is not ready even though /api/engines said so
    assert r["engines"]["cover"]["ready"] is False and r["engines"]["cover"]["ready_sources"]["features.cover"] is False
    assert r["engines"]["ace_step"]["ai_output"] is True and r["engines"]["demucs"]["licence"]["release_blocker"] is True
    assert r["engines"]["ace_step"]["licence"]["state"] == "MIT" and r["engines"]["ace_step"]["licence"]["release_blocker"] is False
    assert "ace_step" not in r["release_blockers"]
    assert SECRET not in json.dumps(r) and r["gaps"]
    pv = await t(c, "resource_provenance", track_id=2)
    assert pv["ai_output"] is False and pv["origin"] == "imported"
    assert (await t(c, "resource_provenance", track_id=1))["ai_output"] is True
    res = await c.read_resource("l23://provenance/tracks/1")
    assert json.loads(res.contents[0].text)["ai_output"] is True
    res = await c.read_resource("l23://capability-report")
    assert "licence_flags" in res.contents[0].text and SECRET not in res.contents[0].text


# ---- real routers
ROOT = Path(__file__).resolve().parents[3]
BACKEND_PY = ROOT / ".venv-backend" / "Scripts" / "python.exe"


@pytest.fixture
def real_backend(tmp_path):
    if not BACKEND_PY.exists():
        pytest.skip("backend venv missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(BACKEND_PY), str(Path(__file__).with_name("_real_studio_backend.py")), str(ROOT / "source" / "backend"),
                             str(tmp_path), str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{base}/api/l23/voice-profiles", timeout=2).status_code == 200:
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


async def test_real_routers_voice_library_timeline(real_backend):
    base = real_backend
    proj = httpx.post(f"{base}/api/projects", json={"name": "Real", "data": lane_data()}).json()
    pid = proj["id"]
    async with Client(build_server(Api(Config(base_url=base), None), PlanStore(), ApprovalStore())) as c:
        profs = (await t(c, "voices_list"))["profiles"]
        by = {p["name"]: p["id"] for p in profs}
        assert (await t(c, "voice_select", voice_id=by["Valid voice"], purpose="render"))["selected"] is True
        den = await t(c, "voice_select", voice_id=by["Expired voice"], purpose="render")
        assert den["selected"] is False and den["denied"]["code"] == "CONSENT_REVOKED" and "expired" in den["denied"]["message"]
        assert (await t(c, "voice_select", voice_id=by["Valid voice"], purpose="training"))["selected"] is False
        # library: create + rename a project, create a collection
        cp = await t(c, "library_propose_change", kind="collection_create", name="Real playlist")
        assert (await t(c, "library_apply_change", approval_id=cp["approval_id"], expected_hash=cp["change_hash"]))["applied"]
        assert any(x["name"] == "Real playlist" for x in httpx.get(f"{base}/api/collections").json()["data"])
        rp = await t(c, "library_propose_change", kind="project_rename", project_id=pid, name="Renamed real")
        assert (await t(c, "library_apply_change", approval_id=rp["approval_id"], expected_hash=rp["change_hash"]))["applied"]
        assert httpx.get(f"{base}/api/projects/{pid}").json()["name"] == "Renamed real"
        # timeline edit on the real project, stale proposal rejected, undo
        pr = await t(c, "timeline_propose_edit", project_id=pid, ops=[{"op": "move_clip", "lane_id": "l1", "clip_id": "c2", "timeline_start": 9}])
        stale = await t(c, "timeline_propose_edit", project_id=pid, ops=[{"op": "set_clip_muted", "lane_id": "l1", "clip_id": "c1", "muted": True}])
        ok = await t(c, "timeline_apply_edit", project_id=pid, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
        assert ok["applied"]
        assert httpx.get(f"{base}/api/projects/{pid}").json()["data"]["lanes"][0]["clips"][1]["timelineStart"] == 9
        rej = await t(c, "timeline_apply_edit", project_id=pid, approval_id=stale["approval_id"], expected_hash=stale["change_hash"])
        assert rej["error"]["details"]["reason"] == "STALE_REVISION"
        up = await t(c, "timeline_propose_undo", project_id=pid)
        assert (await t(c, "timeline_apply_edit", project_id=pid, approval_id=up["approval_id"], expected_hash=up["change_hash"]))["applied"]
        assert httpx.get(f"{base}/api/projects/{pid}").json()["data"]["lanes"][0]["clips"][1]["timelineStart"] == 5.0
        assert (await t(c, "library_get_track", track_id=9999))["error"]["code"] == "NOT_FOUND"
        # MCP-006 / LIB-002 on the real routers: add three tracks, reorder through MCP, stale revision refused, REST agrees
        cid = next(x["id"] for x in httpx.get(f"{base}/api/collections").json()["data"] if x["name"] == "Real playlist")
        for tid in (1, 2, 3):
            ap = await t(c, "library_propose_change", kind="collection_add_track", collection_id=cid, track_id=tid)
            assert (await t(c, "library_apply_change", approval_id=ap["approval_id"], expected_hash=ap["change_hash"]))["applied"]
        assert httpx.get(f"{base}/api/collections").json()["data"][0]["track_ids"] == [1, 2, 3]
        ro = await t(c, "library_propose_change", kind="collection_reorder", collection_id=cid, track_ids=[3, 1, 2])
        stale = await t(c, "library_propose_change", kind="collection_reorder", collection_id=cid, track_ids=[2, 3, 1])
        assert (await t(c, "library_apply_change", approval_id=ro["approval_id"], expected_hash=ro["change_hash"]))["applied"]
        assert httpx.get(f"{base}/api/collections").json()["data"][0]["track_ids"] == [3, 1, 2]
        rej = await t(c, "library_apply_change", approval_id=stale["approval_id"], expected_hash=stale["change_hash"])
        assert rej["error"]["details"]["reason"] == "STALE_REVISION" and httpx.get(f"{base}/api/collections").json()["data"][0]["track_ids"] == [3, 1, 2]
        page1 = await t(c, "collections_list", limit=1)
        assert page1["total"] >= 1 and len(page1["collections"]) == 1
