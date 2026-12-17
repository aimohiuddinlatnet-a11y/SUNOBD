"""F1: the desktop app sets UV_OFFLINE/UV_FROZEN on the backend once setup is done; every `uv run` the backend
starts (engines, acestep-download, demucs) must inherit them, and a spec must not be able to lose them silently."""
from app.config import MODELS
from app.orchestrator.process import _build_env


def test_engine_spawn_env_inherits_uv_offline(monkeypatch):
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_FROZEN", "1")
    spec = MODELS["ace_step"].processes[0]
    assert spec.cmd[1:3] == ["run", "acestep-api"]
    env = _build_env(spec)
    assert env["UV_OFFLINE"] == "1" and env["UV_FROZEN"] == "1"


def test_engine_spawn_env_has_no_offline_flags_when_backend_has_none(monkeypatch):
    monkeypatch.delenv("UV_OFFLINE", raising=False)
    monkeypatch.delenv("UV_FROZEN", raising=False)
    env = _build_env(MODELS["ace_step"].processes[0])
    assert "UV_OFFLINE" not in env and "UV_FROZEN" not in env
