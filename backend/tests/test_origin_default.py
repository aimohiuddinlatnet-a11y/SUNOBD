"""The Origin check follows REMIQORA_STRICT_ORIGIN (app/security.py, D-C6).

Unset (dev runs: run.bat, dev.sh, uvicorn by hand) keeps the legacy lenient check, so existing dev setups keep working.
Set to a true value (the packaged desktop app sets it, see desktop/src/server.js) only the app's own origin and the
dev-server ports pass.
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import security

HOST = "http://127.0.0.1:9000"


def make_client(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("REMIQORA_STRICT_ORIGIN", raising=False)
    else:
        monkeypatch.setenv("REMIQORA_STRICT_ORIGIN", value)
    monkeypatch.delenv("REMIQORA_DEV_PORTS", raising=False)
    monkeypatch.delenv("REMIQORA_HOST", raising=False)
    monkeypatch.delenv("REMIQORA_ALLOWED_HOSTS", raising=False)
    app = FastAPI()
    app.add_middleware(security.LocalOnlyMiddleware)

    @app.post("/api/echo")
    def echo():
        return {"ok": True}

    return TestClient(app, base_url=HOST)


def post(client, origin):
    return client.post("/api/echo", headers={"Origin": origin}).status_code


def test_unset_is_the_lenient_dev_default(monkeypatch):
    client = make_client(monkeypatch, None)
    assert post(client, "http://127.0.0.1:3000") == 200  # any loopback port, as before
    assert post(client, "http://example.com") == 403


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_true_values_make_the_check_strict(monkeypatch, value):
    client = make_client(monkeypatch, value)
    assert post(client, "http://127.0.0.1:9000") == 200, "the app's own origin passes"
    assert post(client, "http://localhost:9000") == 403, "a different name for the same port is another origin"
    assert post(client, "http://127.0.0.1:5173") == 200, "the Vite dev server still works"
    assert post(client, "http://127.0.0.1:5174") == 200
    assert post(client, "http://127.0.0.1:3000") == 403, "another loopback port is refused"
    assert post(client, "http://example.com") == 403
    assert post(client, "null") == 403


def test_strict_with_named_extra_host_allows_that_host_on_any_port(monkeypatch):
    client = make_client(monkeypatch, "1")
    monkeypatch.setenv("REMIQORA_ALLOWED_HOSTS", "devbox.local")  # read at the first request, after make_client cleared it
    assert post(client, "http://devbox.local:4000") == 200
    assert post(client, "http://other.local:4000") == 403


@pytest.mark.parametrize("value", ["0", "false", "off", ""])
def test_false_values_keep_the_lenient_check(monkeypatch, value):
    client = make_client(monkeypatch, value)
    assert post(client, "http://127.0.0.1:3000") == 200


def test_strict_flag_does_not_change_get_requests(monkeypatch):
    client = make_client(monkeypatch, "1")
    assert client.get("/api/echo", headers={"Origin": "http://example.com"}).status_code != 403
