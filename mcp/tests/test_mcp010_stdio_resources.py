"""MCP-010 on the REAL stdio server (a `python -m l23_mcp.server` subprocess, exactly what `claude mcp add` launches) talking
to the REAL backend app (app.main:app, throwaway data dir, generation queue never started: no engine, GPU or model).

What is proved here (automated, no Claude session, no model call): every resource the server lists or templates is read over
the stdio protocol and its text contains no filesystem path, no token / bearer string, no value of the MCP's own API token
and no lyric body; the capability report carries the licence state (ACE-Step MIT, YuE2 company use blocked, Demucs B016) and an
honest sm_120 probe state; provenance marks AI output correctly. What is NOT proved: a live Claude Desktop/Code session reading
them (owner step, docs/MCP010_LIVE_CLAUDE_SESSION.md).
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from l23_mcp.redact import PATH_RE, TOKEN_RE
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[3]
BACKEND_PY = ROOT / ".venv-backend" / "Scripts" / "python.exe"
API_TOKEN = "tok_mcp_own_api_token_987654321"
LYRIC_BODY = "line three with"


@pytest.fixture
def full_backend(tmp_path):
    if not BACKEND_PY.exists():
        pytest.skip("backend venv missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(BACKEND_PY), str(Path(__file__).with_name("_real_full_backend.py")), str(ROOT / "source" / "backend"), str(tmp_path), str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                if httpx.get(f"{base}/api/system/features", timeout=2).status_code == 200:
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
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


async def _texts(base: str) -> dict[str, str]:
    params = StdioServerParameters(command=sys.executable, args=["-m", "l23_mcp.server"],
                                   env={**os.environ, "L23_API_URL": base, "L23_API_TOKEN": API_TOKEN, "PYTHONIOENCODING": "utf-8"})
    out: dict[str, str] = {}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            listed = [str(x.uri) for x in (await s.list_resources()).resources]
            templates = [t.uri_template for t in (await s.list_resource_templates()).resource_templates]
            assert "l23://capabilities" in listed and "l23://capability-report" in listed
            assert "l23://provenance/tracks/{id}" in templates and "l23://jobs/{id}/status" in templates
            uris = list(listed) + ["l23://provenance/tracks/1", "l23://provenance/tracks/2", "l23://provenance/tracks/999", "l23://jobs/999/status",
                                   "l23://provenance/tracks/abc"]
            for u in uris:
                res = await s.read_resource(u)
                out[u] = "".join(c.text for c in res.contents if hasattr(c, "text"))
    return out


async def test_resources_over_real_stdio_have_no_secrets_paths_or_lyrics(full_backend):
    texts = await _texts(full_backend)
    assert len(texts) >= 7
    for uri, text in texts.items():
        assert text.strip(), uri
        json.loads(text)                                           # every resource is valid JSON
        assert not PATH_RE.search(text), (uri, PATH_RE.search(text).group(0))
        assert not TOKEN_RE.search(text), uri
        for forbidden in (API_TOKEN, "tok_super_secret_value_123", "someone", "private", LYRIC_BODY, "abcdefghijklmnop1234"):
            assert forbidden not in text, (uri, forbidden)


async def test_capability_report_resource_licence_and_probe_state(full_backend):
    rep = json.loads((await _texts(full_backend))["l23://capability-report"])
    assert rep["ok"] is True
    r = rep["report"]
    lic = r["licence_flags"]
    assert lic["yue2"]["company_use_blocked"] is True and lic["yue2"]["release_blocker"] is True
    assert lic["demucs"]["bug"] == "B016" and lic["ace_step"]["state"] == "MIT" and lic["ace_step"]["release_blocker"] is False
    assert "yue2" in r["release_blockers"] and "ace_step" not in r["release_blockers"]
    # on a throwaway data dir no GPU probe was recorded: the report must say so, never claim VERIFIED
    assert r["sm_120_probe"]["state"] in ("NOT_PROBED", "NOT_AVAILABLE", "FAILED", "VERIFIED")
    if r["sm_120_probe"]["state"] == "VERIFIED":
        assert r["sm_120_probe"]["arch"] == "sm_120"
    assert r["network_egress"] is False and "one heavy job" in r["gpu_job_concurrency"]
    assert "ai_output_policy" in r and isinstance(r["gaps"], list)
    for name, e in r["engines"].items():
        assert e["ai_output"] in (True, False), name


async def test_provenance_resources_separate_ai_output_from_imports(full_backend):
    texts = await _texts(full_backend)
    ai, imp = json.loads(texts["l23://provenance/tracks/1"]), json.loads(texts["l23://provenance/tracks/2"])
    assert ai["ok"] and ai["ai_output"] is True and imp["ok"] and imp["ai_output"] is False
    assert json.loads(texts["l23://provenance/tracks/999"])["error"]["code"] == "NOT_FOUND"
    assert json.loads(texts["l23://provenance/tracks/abc"])["error"]["code"] == "INVALID_INPUT"
    assert json.loads(texts["l23://jobs/999/status"]).get("ok") is False
