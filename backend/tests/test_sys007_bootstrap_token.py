"""SYS-007: with a desktop-issued bootstrap token the UI-session secret needs more than a forged loopback Origin."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.l23 import register_l23, trust  # noqa: E402

LOOP = {"Origin": "http://127.0.0.1:8000"}


def _client():
    app = FastAPI()
    register_l23(app)
    return TestClient(app, client=("127.0.0.1", 5000))


def test_token_required_when_desktop_sets_it(monkeypatch):
    monkeypatch.setenv("L23_UI_BOOTSTRAP_TOKEN", "tok-private-123")
    cl = _client()
    assert cl.post("/api/l23/ui-session", headers=LOOP).status_code == 403  # forged Origin alone
    assert cl.post("/api/l23/ui-session", headers={**LOOP, trust.BOOTSTRAP_HEADER: "wrong"}).status_code == 403
    r = cl.post("/api/l23/ui-session", headers={**LOOP, trust.BOOTSTRAP_HEADER: "tok-private-123"})
    assert r.status_code == 200 and r.json()["secret"]
    assert cl.post("/api/l23/ui-session", headers={trust.BOOTSTRAP_HEADER: "tok-private-123"}).status_code == 403  # Origin still needed


def test_dev_run_without_token_unchanged(monkeypatch):
    monkeypatch.delenv("L23_UI_BOOTSTRAP_TOKEN", raising=False)
    assert _client().post("/api/l23/ui-session", headers=LOOP).status_code == 200
