"""API token and Origin tightening in app/security.py (LocalOnlyMiddleware).

Standalone: builds a tiny FastAPI app around the middleware, so it does not start the real backend or touch the
data directory. Run with `python tests/test_auth_token.py` or `pytest tests/test_auth_token.py`.
"""
from __future__ import annotations

import hmac
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import security  # noqa: E402
from app.security import LocalOnlyMiddleware  # noqa: E402

TOKEN = "t0k3n-for-tests-0123456789abcdefghijklmnop"


def _app(**kwargs) -> TestClient:
    app = FastAPI()

    @app.get("/api/x")
    async def get_x():
        return {"ok": True}

    @app.post("/api/x")
    async def post_x():
        return {"ok": True}

    @app.get("/api/health")
    async def health():
        return {"ok": True}

    @app.get("/index.html")
    async def index():
        return {"spa": True}

    kwargs.setdefault("use_env", False)
    app.add_middleware(LocalOnlyMiddleware, **kwargs)
    return TestClient(app, base_url="http://127.0.0.1:9000")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("L23_API_TOKEN", "L23_REQUIRE_TOKEN", "REMIQORA_REQUIRE_TOKEN", "REMIQORA_STRICT_ORIGIN",
                 "REMIQORA_DEV_PORTS", "REMIQORA_ALLOWED_HOSTS", "REMIQORA_HOST"):
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------- token

def test_token_off_by_default_keeps_old_behaviour():
    c = _app()
    assert c.get("/api/x").status_code == 200


def test_token_required_rejects_missing_and_wrong():
    c = _app(require_token=True, api_token=TOKEN)
    assert c.get("/api/x").status_code == 401
    assert c.get("/api/x", headers={"authorization": "Bearer nope"}).status_code == 401
    assert c.get("/api/x", headers={"x-l23-token": "nope"}).status_code == 401
    assert c.get("/api/x", headers={"authorization": f"Basic {TOKEN}"}).status_code == 401
    assert c.get("/api/x", headers={"authorization": "Bearer "}).status_code == 401
    assert c.post("/api/x", json={}).status_code == 401  # unsafe methods too


def test_token_accepted_in_either_header_and_scheme_case_insensitive():
    c = _app(require_token=True, api_token=TOKEN)
    assert c.get("/api/x", headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert c.get("/api/x", headers={"authorization": f"bearer {TOKEN}"}).status_code == 200
    assert c.get("/api/x", headers={"x-l23-token": TOKEN}).status_code == 200
    assert c.post("/api/x", headers={"X-L23-Token": TOKEN}, json={}).status_code == 200


def test_health_and_non_api_paths_are_exempt():
    c = _app(require_token=True, api_token=TOKEN)
    assert c.get("/api/health").status_code == 200
    assert c.get("/index.html").status_code == 200
    assert c.get("/api/healthz").status_code == 401  # exact match only


def test_token_compare_is_constant_time_helper(monkeypatch):
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(security.hmac, "compare_digest", spy)
    c = _app(require_token=True, api_token=TOKEN)
    assert c.get("/api/x", headers={"x-l23-token": "wrong"}).status_code == 401
    assert calls, "the token must be compared with hmac.compare_digest"


def test_token_from_env_and_alias(monkeypatch):
    monkeypatch.setenv("L23_API_TOKEN", TOKEN)
    monkeypatch.setenv("L23_REQUIRE_TOKEN", "1")
    c = TestClient(_env_app(), base_url="http://127.0.0.1:9000")
    assert c.get("/api/x").status_code == 401
    assert c.get("/api/x", headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200


def _env_app() -> FastAPI:
    app = FastAPI()

    @app.get("/api/x")
    async def get_x():
        return {"ok": True}

    app.add_middleware(LocalOnlyMiddleware)  # reads the environment at construction
    return app


def test_env_flag_off_values(monkeypatch):
    monkeypatch.setenv("L23_REQUIRE_TOKEN", "0")
    assert security.token_required_from_env() is False
    monkeypatch.setenv("REMIQORA_REQUIRE_TOKEN", "true")
    assert security.token_required_from_env() is True


def test_generated_process_token_is_random_and_stable(monkeypatch):
    monkeypatch.delenv("L23_API_TOKEN", raising=False)
    security._process_token = None
    first = security.api_token_from_env()
    assert len(first) >= 32
    assert security.api_token_from_env() == first  # stable within the process
    security._process_token = None
    assert security.api_token_from_env() != first  # a new process gets a new one


def test_env_token_wins_over_generated(monkeypatch):
    monkeypatch.setenv("L23_API_TOKEN", "  given  ")
    assert security.api_token_from_env() == "given"


# ---------------------------------------------------------------- origin

def test_origin_default_mode_is_legacy_any_loopback_port():
    c = _app()
    for origin in ("http://localhost:5174", "http://127.0.0.1:51234", "http://[::1]:9000"):
        assert c.post("/api/x", headers={"origin": origin}, json={}).status_code == 200, origin
    assert c.post("/api/x", headers={"origin": "http://evil.example"}, json={}).status_code == 403


def test_origin_strict_allows_own_origin_and_dev_ports_only():
    c = _app(strict_origin=True)
    ok = ("http://127.0.0.1:9000", "http://localhost:5173", "http://localhost:5174", "http://127.0.0.1:5174")
    for origin in ok:
        assert c.post("/api/x", headers={"origin": origin}, json={}).status_code == 200, origin
    refused = ("http://127.0.0.1:51234", "http://localhost:3000", "http://[::1]:9000", "http://localhost:9001",
               "http://evil.example", "null", "chrome-extension://abc")
    for origin in refused:
        assert c.post("/api/x", headers={"origin": origin}, json={}).status_code == 403, origin


def test_origin_strict_cross_origin_get_still_allowed():
    c = _app(strict_origin=True)
    assert c.get("/api/x", headers={"origin": "http://evil.example"}).status_code == 200


def test_origin_strict_dev_ports_from_env(monkeypatch):
    monkeypatch.setenv("REMIQORA_STRICT_ORIGIN", "1")
    monkeypatch.setenv("REMIQORA_DEV_PORTS", "3000")
    app = FastAPI()

    @app.post("/api/x")
    async def post_x():
        return {"ok": True}

    app.add_middleware(LocalOnlyMiddleware)
    c = TestClient(app, base_url="http://127.0.0.1:9000")
    assert c.post("/api/x", headers={"origin": "http://localhost:3000"}, json={}).status_code == 200
    assert c.post("/api/x", headers={"origin": "http://localhost:5174"}, json={}).status_code == 403


def test_origin_strict_named_lan_host_any_port():
    c = _app(strict_origin=True, allowed_hosts=["studio.lan"])
    assert c.post("/api/x", headers={"host": "studio.lan:9000", "origin": "http://studio.lan:8080"},
                  json={}).status_code == 200


def test_bad_origin_port_is_refused_not_crashing():
    c = _app(strict_origin=True)
    assert c.post("/api/x", headers={"origin": "http://localhost:99999999"}, json={}).status_code == 403


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
