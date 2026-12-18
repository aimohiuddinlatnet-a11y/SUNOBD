"""Fake local backend (httpx.MockTransport) + in-memory MCP client."""
from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs

import httpx
import pytest

from l23_mcp.api import Api
from l23_mcp.config import Config
from l23_mcp.plans import PlanStore
from l23_mcp.server import build_server
from mcp import Client

SECRET_PATH = r"C:\Users\someone\private\voices\sample.wav"
TOKEN = "tok_super_secret_value_123"


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.jobs: dict[int, dict] = {}
        self.idem: dict[str, list[int]] = {}
        self.fail: dict[str, httpx.Response] = {}  # "METHOD /path" -> forced response
        self.rights_response: httpx.Response | None = None
        self.tracks = [
            {"id": i, "model": "ace_step", "title": f"Song {i}", "created_at": "2026-01-01T00:00:00Z",
             "duration_ms": 1000 * i, "favorite": False, "tags": ["jazz"] if i % 2 else [],
             "lyrics": "la la la\n" * 50, "audio_path": SECRET_PATH, "filename": "sample.wav",
             "stems": None, "midi": None} for i in range(1, 61)]

    def handler(self, req: httpx.Request) -> httpx.Response:
        key = f"{req.method} {req.url.path}"
        body = req.content.decode() if req.content else ""
        self.calls.append((req.method, req.url.path, {"headers": dict(req.headers), "body": body}))
        if key in self.fail:
            return self.fail[key]
        p = req.url.path
        if key == "GET /api/system/features":
            return httpx.Response(200, json={"demucs": True, "root": SECRET_PATH, "hf_token": TOKEN})
        if key == "GET /api/system/resources":
            return httpx.Response(200, json={"ram": {"used": 1}, "note": f"cache at {SECRET_PATH}"})
        if key == "GET /api/engines":
            return httpx.Response(200, json={"engines": {
                "ace_step": {"status": "stopped", "ready": True, "on_disk": 5, "parts": [{"path": SECRET_PATH}]},
                "demucs": {"ready": True}, "yue2": {"status": "stopped", "ready": False}}, "downloading": []})
        if p.startswith("/api/tracks/") and p.endswith("/audio"):
            return httpx.Response(200, content=b"RIFF....WAVEfmt ")
        if key == "GET /api/tracks":
            return httpx.Response(200, json={"data": self.tracks})
        if key == "GET /api/library/search":  # mirrors backend/app/api/routes_music_tools.py (tested there)
            terms = (req.url.params.get("q") or "").lower().split()
            limit, offset = int(req.url.params.get("limit", "40")), int(req.url.params.get("offset", "0"))
            found = [t for t in self.tracks if all(term in " ".join(
                [str(t.get("title") or ""), str(t.get("model") or ""), str(t.get("lyrics") or "")]
                + list(t.get("tags") or [])).lower() for term in terms)]
            nxt = offset + limit if offset + limit < len(found) else None
            return httpx.Response(200, json={"data": found[offset:offset + limit], "total": len(found), "offset": offset,
                                             "limit": limit, "next_offset": nxt})
        if key == "GET /api/projects":
            return httpx.Response(200, json={"data": [{"id": 1, "name": "Demo", "created_at": "t", "updated_at": "t"}]})
        if p.startswith("/api/projects/"):
            return httpx.Response(200, json={"id": 1}) if p.endswith("/1") else httpx.Response(404, json={"detail": "project not found"})
        if key == "POST /api/l23/jobs/check":
            if self.rights_response is not None:
                return self.rights_response
            return httpx.Response(200, json={"schema_version": 1, "ok": True, "rights": {"checked": False},
                                              "idempotency": {"status": "none", "job_id": None}})
        if key == "POST /api/jobs":
            if "multipart/form-data" in req.headers.get("content-type", ""):  # cover/reference: spec + the track audio
                import re
                spec = json.loads(re.search(r'name="spec"\r\n\r\n(.*?)\r\n--', body, re.S).group(1))
                self.uploaded = re.search(r'filename="([^"]+)"', body).group(1)
            else:
                spec = json.loads(parse_qs(body)["spec"][0])
            k = req.headers.get("idempotency-key")
            if k in self.idem:
                ids = self.idem[k]
            else:
                jid = len(self.jobs) + 1
                ids = [jid]
                self.idem[k] = ids
                self.jobs[jid] = {
                    "id": jid, "engine": spec["engine"], "status": "queued", "stage": "waiting", "progress": 0,
                    "error": f"failed at {SECRET_PATH} using Bearer abcdefghijkl12345", "title": "T", "takes": 1,
                    "request": {"prompt": "x", "ref_audio_path": SECRET_PATH},
                    "save": spec["batch"][0]["save"], "tracks": [self.tracks[0]],
                    "created_at": "c", "started_at": None, "finished_at": None}
            return httpx.Response(200, json={"jobs": [self.jobs[i] for i in ids]})
        if key == "GET /api/jobs":
            return httpx.Response(200, json={"jobs": list(self.jobs.values())})
        if p.startswith("/api/jobs/"):
            parts = p.split("/")
            jid = int(parts[3])
            if jid not in self.jobs:
                return httpx.Response(404, json={"detail": "job not found"})
            if req.method == "POST" and p.endswith("/cancel"):
                self.jobs[jid]["status"] = "cancelled"
            return httpx.Response(200, json=self.jobs[jid])
        return httpx.Response(404, json={"detail": "nope"})


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock) -> PlanStore:
    return PlanStore(clock=clock)


@pytest.fixture
async def client(backend, store):
    api = Api(Config(base_url="http://127.0.0.1:9000", token=TOKEN), transport=httpx.MockTransport(backend.handler))
    server = build_server(api, store)
    # anyio task groups must be entered and exited in the same task: run the client in its own task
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


async def call(client, name: str, **args):
    res = await client.call_tool(name, args)
    return res.structured_content


# ---- guard: the real backend data dir must not change during this suite (isolation of the spawned launchers) ----
from pathlib import Path as _P  # noqa: E402

REAL_DATA = _P(__file__).resolve().parents[2] / "backend" / "data"


def snapshot_real_data() -> dict:
    out = {}
    for sub in ("files", "jobs"):
        for f in (REAL_DATA / sub).rglob("*"):
            if f.is_file():
                st = f.stat()
                out[str(f.relative_to(REAL_DATA))] = (st.st_size, st.st_mtime_ns)
    return out


REAL_DATA_BEFORE = snapshot_real_data()
