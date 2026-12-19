"""D-R8-3: GET /api/system/about reports the build's label from the desktop app's environment (null on a source run)."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="about-dr83-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import routes_system  # noqa: E402


def test_about_reports_the_release_label(monkeypatch):
    monkeypatch.setenv("L23_APP_VERSION", "0.9.0")
    monkeypatch.setenv("L23_RELEASE_LABEL", "v0.9.0 Beta")
    assert asyncio.run(routes_system.about()) == {"app": "L23 Music Studio", "version": "0.9.0", "release_label": "v0.9.0 Beta"}


def test_about_is_null_without_the_desktop_app(monkeypatch):
    monkeypatch.delenv("L23_APP_VERSION", raising=False)
    monkeypatch.delenv("L23_RELEASE_LABEL", raising=False)
    got = asyncio.run(routes_system.about())
    assert got["version"] is None and got["release_label"] is None
