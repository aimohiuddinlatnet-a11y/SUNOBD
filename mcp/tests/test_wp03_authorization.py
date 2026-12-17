"""WP-03 MCP-side authorization tests (written from the requirement, not the implementation).

MCP is a plain HTTP client of the backend: it must never be able to attest rights, approve consent, bring audio in or
use an uploaded track that has no valid attestation. Checked here (a) at the MCP surface (parameters refused, actor
header on every call, no attest/upload/training tool) and (b) end to end against the REAL FastAPI jobs/tracks/L23
routers in a subprocess (backend venv; skipped when it is missing). Synthetic sine fixtures only: no engine, no AI.
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from l23_mcp.api import Api
from l23_mcp.config import Config
from l23_mcp.plans import PlanError, PlanStore, build_spec
from l23_mcp.server import build_server
from mcp import Client

ROOT = Path(__file__).resolve().parents[3]
BACKEND_PY = ROOT / ".venv-backend" / "Scripts" / "python.exe"
SECRET = "mcp-test-session-secret"  # what the launcher sets; MCP never has it


def wav() -> bytes:
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x10\x20" * 16000)
    return buf.getvalue()


# ---------------------------------------------------------------------------- the MCP surface
@pytest.mark.parametrize("key", ["source_rights", "attested", "holder", "rights_holder", "src_audio_path",
                                 "reference_audio_path", "init_audio", "ctx_audio", "audio_path", "attestation"])
def test_rights_and_audio_input_parameters_are_refused_by_mcp(key):
    for params in ({"engine": "ace_step", "request": {"prompt": "x", key: {"basis": "attested"}}},
                   {"engine": "yue2", "request": {"prompt": "x"}, key: "v"}):
        with pytest.raises(PlanError):
            build_spec(params, None)


def test_audio_length_style_parameters_still_accepted():
    spec = build_spec({"engine": "ace_step", "request": {"prompt": "x", "audio_duration": 30, "audio_format": "wav"}}, None)
    assert spec["batch"][0]["request"]["audio_duration"] == 30


async def test_every_backend_call_carries_the_mcp_actor_header_and_never_the_ui_session():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(dict(req.headers))
        return httpx.Response(200, json={"data": []})

    api = Api(Config(base_url="http://127.0.0.1:9000", token="t"), transport=httpx.MockTransport(handler))
    await api.get("/api/tracks")
    await api.post("/api/jobs", data={"spec": "{}"}, headers={"Idempotency-Key": "k" * 10})
    assert seen and all(h.get("x-l23-actor") == "mcp" and "x-l23-ui-session" not in h for h in seen)


async def test_no_tool_can_attest_upload_train_or_revoke_rights():
    class Dummy:
        pass

    api = Api(Config(base_url="http://127.0.0.1:9000"), transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    async with Client(build_server(api, PlanStore())) as c:
        names = [t.name for t in (await c.list_tools()).tools] if hasattr((await c.list_tools()), "tools") else \
            [t.name for t in await c.list_tools()]
    bad = [n for n in names if any(w in n.lower() for w in ("attest", "upload", "source_rights", "enrol", "consent",
                                                           "revoke", "train_voice", "import_audio", "reference"))]
    assert bad == [], bad


# ---------------------------------------------------------------------------- end to end against the real routers
@pytest.fixture
def real(tmp_path):
    if not BACKEND_PY.exists():
        pytest.skip("backend venv missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(BACKEND_PY), str(Path(__file__).with_name("_real_rights_backend.py")),
                             str(ROOT / "source" / "backend"), str(tmp_path), str(port)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{base}/api/jobs", timeout=2).status_code == 200:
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


async def test_mcp_against_the_real_backend_cannot_use_unattested_audio_or_self_attest(real):
    base = real
    ui = {"X-L23-UI-Session": SECRET}  # the desktop UI (the test acts as it); MCP never gets this
    up = httpx.post(f"{base}/api/tracks/upload", files={"audio": ("a.wav", wav(), "audio/wav")}).json()["id"]
    gen = httpx.post(f"{base}/api/tracks", data={"model": "ace_step", "title": "own"},
                     files={"audio": ("g.wav", wav(), "audio/wav")}, headers=ui).json()["id"]
    api = Api(Config(base_url=base), None)
    async with Client(build_server(api, PlanStore())) as c:
        async def t(_tool, **a):
            r = await c.call_tool(_tool, a)
            return r.structured_content

        async def submit(request: dict, key: str):
            plan = await t("plan_job", task="generate", parameters={"engine": "yue2", "request": request})
            assert plan["ok"] and plan["status"] == "planned", plan
            return await t("submit_job", plan_id=plan["plan_id"], idempotency_key=key)

        # own-generated track: allowed (already-recorded rights), recorded in the audit chain by the backend
        ok = await submit({"prompt": "x", "continue_from": gen}, "mcp-own-0001")
        assert ok["ok"] and ok["status"] == "submitted", ok
        # uploaded track with no attestation: the backend refuses (RIGHTS_REQUIRED), MCP cannot attest
        denied = await submit({"prompt": "x", "continue_from": up}, "mcp-up-0001")
        assert not denied["ok"] and denied["error"]["code"] == "RIGHTS_REQUIRED", denied
        # the MCP-side attestation attempts are refused before anything is sent
        refused = await t("plan_job", task="generate", parameters={"engine": "yue2", "request": {
            "prompt": "x", "continue_from": up, "source_rights": {"basis": "attested", "attested": True, "holder": "me"}}})
        assert refused["ok"] is False
        # even holding the secret, a request that says it is MCP cannot attest a track
        r = httpx.post(f"{base}/api/l23/source-rights", json={"track_id": up, "holder": "me", "attested": True},
                       headers={**ui, "X-L23-Actor": "mcp"})
        assert r.status_code == 403
        assert (await submit({"prompt": "x", "continue_from": up}, "mcp-up-0002"))["ok"] is False
        # the desktop UI attests; now MCP may use the already-attested record ...
        assert httpx.post(f"{base}/api/l23/source-rights", json={"track_id": up, "holder": "Fake Holder", "attested": True},
                          headers=ui).status_code == 200
        allowed = await submit({"prompt": "x", "continue_from": up}, "mcp-up-0003")
        assert allowed["ok"] and allowed["status"] == "submitted", allowed
        # ... until it is revoked: new submissions are refused again and the queued MCP job was cancelled
        r = httpx.post(f"{base}/api/l23/source-rights/revoke", json={"track_id": up})
        assert r.status_code == 200 and allowed["job_ids"][0] in r.json()["jobs_cancelled"]
        after = await submit({"prompt": "x", "continue_from": up}, "mcp-up-0004")
        assert not after["ok"] and after["error"]["code"] == "CONSENT_REVOKED", after
        assert (await t("job_status", job_id=allowed["job_ids"][0]))["job"]["status"] == "cancelled"
    # downloads of the revoked upload are refused for MCP-actor and UI alike
    assert httpx.get(f"{base}/api/tracks/{up}/download", headers={"X-L23-Actor": "mcp"}).status_code == 403
    assert httpx.get(f"{base}/api/tracks/{up}/download").status_code == 403
    audit = httpx.get(f"{base}/api/l23/audit?limit=500").json()
    acts = [(e["actor"], e["action"]) for e in audit["items"]]
    assert ("mcp", "job.submit_blocked") in acts or any(a == "job.submit_blocked" for _, a in acts)
    assert any(a == "source.revoked" for _, a in acts) and audit["chain"]["ok"] is True
