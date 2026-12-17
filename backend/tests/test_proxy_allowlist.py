"""Engine proxy allowlist (app/api/routes_proxy.py).

Checks the pure path/method rules, then the HTTP behaviour: refused requests never reach the engine, allowed ones
do, and the backend's own credentials are not forwarded upstream. Run with `python tests/test_proxy_allowlist.py`
or `pytest tests/test_proxy_allowlist.py`. No engine process is started.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.api import routes_proxy  # noqa: E402
from app.api.routes_proxy import check_upstream_path  # noqa: E402
from app.config import MODELS  # noqa: E402
from app.orchestrator.state import ModelStatus  # noqa: E402


# ---------------------------------------------------------------- pure rules

@pytest.mark.parametrize("prefix, method, path", [
    ("ace", "GET", "health"),
    ("ace", "GET", "v1/audio"),
    ("ace", "POST", "release_task"),
    ("ace", "POST", "query_result"),
    ("ace", "POST", "v1/lora/load"),
    ("ace", "PUT", "v1/dataset/sample/3"),
    ("ace", "GET", "v1/dataset/preprocess_status/abc-123_x"),
    ("ace", "POST", "v1/training/export"),
    ("acemusic", "GET", "api/info"),
    ("acemusic", "POST", "api/sessions"),
    ("acemusic", "GET", "api/sessions/s-1/pcm"),
    ("yue2", "POST", "v1/tasks/run"),
    ("yue2", "POST", "v1/ui/upload"),
    ("sa3", "POST", "v1/jobs"),
    ("sa3", "POST", "v1/jobs/query"),
    ("sa3", "POST", "v1/jobs/j1/cancel"),
])
def test_listed_endpoints_are_allowed(prefix, method, path):
    assert check_upstream_path(prefix, method, path) is None


@pytest.mark.parametrize("prefix, method, path", [
    ("ace", "POST", "health"),          # right path, wrong method
    ("ace", "DELETE", "release_task"),
    ("ace", "GET", "release_task"),
    ("ace", "GET", "v1/shutdown"),      # not listed
    ("ace", "POST", "v1/dataset/sample/x"),  # placeholder must be digits
    ("ace", "POST", "v1/dataset/sample/3"),
    ("acemusic", "GET", "api/sessions/s1/stop"),
    ("yue2", "GET", "v1/tasks/run"),
    ("sa3", "GET", "v1/jobs"),
    ("cover", "GET", "health"),         # no rules for this prefix: all refused
    ("unknown", "GET", "health"),
])
def test_unlisted_or_wrong_method_is_refused_404(prefix, method, path):
    assert check_upstream_path(prefix, method, path) == (404, "not an allowed engine endpoint")


@pytest.mark.parametrize("path", [
    "",
    "..",
    "../secret",
    "v1/../../secret",
    "v1/./audio",
    "v1//audio",
    "/etc/passwd",
    "//evil.example/x",
    "http:/evil.example",
    "http://evil.example",
    "https%3A%2F%2Fevil.example",   # the router decodes this; the decoded form has ':' and '/'
    "v1\\audio",
    "..\\secret",
    "v1/audio?path=/etc/passwd",
    "v1/audio#frag",
    "v1/audio%2e%2e",               # a double-encoded traversal arrives decoded as a literal '%'
    "v1/audio/",
    "v1/audio ",
    "v1/audio\n",
    "v1@evil",
])
def test_malformed_and_traversal_paths_are_refused_400(path):
    assert check_upstream_path("ace", "GET", path) == (400, "malformed engine path")


# ---------------------------------------------------------------- HTTP behaviour

def _client(monkeypatch, upstream_calls):
    """The real router on a bare app. The engine is replaced by a mock transport that records each request."""
    def handler(request: httpx.Request) -> httpx.Response:
        upstream_calls.append(request)
        return httpx.Response(200, json={"ok": True}, headers={"content-type": "application/json"})

    monkeypatch.setattr(routes_proxy, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    # the model counts as running, so an allowed request is forwarded
    state = routes_proxy.manager.state.models["ace_step"]
    monkeypatch.setattr(state, "status", ModelStatus.RUNNING, raising=False)
    app = FastAPI()
    app.include_router(routes_proxy.router)
    return TestClient(app, base_url="http://127.0.0.1:9000")


def test_refused_request_never_reaches_engine(monkeypatch):
    calls = []
    c = _client(monkeypatch, calls)
    for path in ("v1/shutdown", "%2e%2e/secret", "..%2fsecret"):
        r = c.get(f"/api/ace/{path}")
        assert r.status_code in (400, 404), path
    r = c.post("/api/ace/health")
    assert r.status_code == 404
    assert calls == []


def test_allowed_request_is_forwarded_without_backend_credentials(monkeypatch):
    calls = []
    c = _client(monkeypatch, calls)
    r = c.post("/api/ace/release_task", json={"x": 1},
               headers={"Authorization": "Bearer secret-token", "X-L23-Token": "secret-token"})
    assert r.status_code == 200
    assert len(calls) == 1
    forwarded = calls[0]
    assert forwarded.url.path == "/release_task"
    assert "authorization" not in forwarded.headers
    assert "x-l23-token" not in forwarded.headers


def test_allowed_path_on_inactive_model_is_503_not_forwarded(monkeypatch):
    calls = []
    c = _client(monkeypatch, calls)
    state = routes_proxy.manager.state.models["ace_step"]
    monkeypatch.setattr(state, "status", ModelStatus.STOPPED, raising=False)
    r = c.get("/api/ace/health")
    assert r.status_code == 503
    assert calls == []


def test_every_proxied_prefix_has_rules_except_cover():
    prefixes = {d.proxy_prefix for d in MODELS.values()}
    for prefix in prefixes - {"cover"}:
        assert routes_proxy.UPSTREAM_ALLOWLIST.get(prefix), prefix


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
