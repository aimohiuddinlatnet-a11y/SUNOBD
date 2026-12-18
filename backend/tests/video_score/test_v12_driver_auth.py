"""V12: scripts/vid_e2e.py authenticates like the served UI (POST /api/l23/ui-session with a loopback Origin, then the
X-L23-UI-Session header on every request). It never bypasses attestation or authorisation."""
import importlib.util
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "vid_e2e.py"


def _load():
    spec = importlib.util.spec_from_file_location("vid_e2e_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Be:
    base = "http://127.0.0.1:5555"
    proc = None

    def alive(self):
        return True


def test_driver_bootstraps_the_ui_session_with_a_loopback_origin_and_sends_it_afterwards():
    m = _load()
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.method, req.url.path, req.headers.get("origin"), req.headers.get("x-l23-ui-session")))
        if req.url.path == "/api/l23/ui-session":
            return httpx.Response(200, json={"schema_version": 1, "header": "X-L23-UI-Session", "secret": "s3cret-test"})
        return httpx.Response(200, json={"ok": True})

    api = m.Api(_Be())
    api.c = httpx.Client(base_url=_Be.base, transport=httpx.MockTransport(handler))
    api.bootstrap_ui_session()
    api.bootstrap_ui_session()                                   # idempotent
    api.j("x", "GET", "/status")
    assert [s[1] for s in seen].count("/api/l23/ui-session") == 1
    assert seen[0][2] == _Be.base and seen[0][3] is None         # loopback Origin, no secret yet
    assert seen[-1][3] == "s3cret-test"                          # every later call carries the session header


def test_driver_fails_closed_when_the_backend_refuses_the_session():
    m = _load()
    api = m.Api(_Be())
    api.c = httpx.Client(base_url=_Be.base, transport=httpx.MockTransport(lambda r: httpx.Response(403, json={})))
    with pytest.raises(m.StepFailed):
        api.bootstrap_ui_session()
    assert "X-L23-UI-Session" not in api.c.headers


def test_driver_source_has_no_secret_logging_or_rights_shortcut():
    src = SCRIPT.read_text(encoding="utf-8")
    assert "owns_or_licensed" in src and "--attest-rights" in src       # the attestation is still required and sent
    assert "print(" not in src.split("def bootstrap_ui_session")[1].split("def call")[0]
