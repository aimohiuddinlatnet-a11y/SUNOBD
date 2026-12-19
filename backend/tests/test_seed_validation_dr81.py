"""D-R8-1: an out-of-range / non-integer seed is refused with a clear 400 by POST /api/jobs, never silently changed."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="seed-dr81-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import HTTPException  # noqa: E402

from app.api import routes_jobs  # noqa: E402


@pytest.fixture(autouse=True)
def _no_engine_state(monkeypatch):
    # the task/DiT check reads the engine settings of whatever test ran before; it is not what is tested here
    monkeypatch.setattr(routes_jobs.ace_checks, "require_task", lambda *a, **k: None)
    monkeypatch.setattr(routes_jobs.engine_settings, "get", lambda *a, **k: {"dit_model": "x"})


def _spec(engine: str, seed) -> str:
    request = {"prompt": "x"}
    if seed != "ABSENT":
        request["seed"] = seed
    return json.dumps({"engine": engine, "batch": [{"request": request, "takes": 1, "save": {"title": "t"}}]})


@pytest.mark.parametrize("engine", ["ace_step", "ace_music", "stable_audio", "yue2"])
@pytest.mark.parametrize("seed", ["ABSENT", None, 0, 42, 2147483647, -1])
def test_valid_seeds_pass(engine, seed):
    got_engine, entries = routes_jobs._parse_spec(_spec(engine, seed))
    assert got_engine == engine and len(entries) == 1
    if seed != "ABSENT":
        assert entries[0]["request"]["seed"] == seed  # never rewritten


@pytest.mark.parametrize("seed", [2147483648, 3302429781, 10**15, -2, -2147483649, 1.5, "12", True, [1], {"a": 1}])
def test_invalid_seeds_get_a_clear_400(seed):
    with pytest.raises(HTTPException) as exc:
        routes_jobs._parse_spec(_spec("ace_step", seed))
    assert exc.value.status_code == 400
    assert "request.seed" in exc.value.detail and "2147483647" in exc.value.detail


def test_seed_error_helper():
    assert routes_jobs.seed_error(5) is None
    assert routes_jobs.seed_error(2**31) and "2147483647" in routes_jobs.seed_error(2**31)
