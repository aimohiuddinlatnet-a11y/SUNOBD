"""D1: voice weights (RVC, aux packs) resolve under the ai_models storage role, env first, dev workspace last."""
from pathlib import Path

from app import storage
from app.l23 import voice_runtime as vr


def _reset(monkeypatch, tmp_path):
    for k in ("L23_VOICE_MODELS_DIR", "L23_INSTALL_DIR", "L23_STORAGE_AI_MODELS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("L23_STORAGE_FILE", str(tmp_path / "storage.json"))
    storage.reset_active_for_tests()


def test_env_wins(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(tmp_path / "v"))
    monkeypatch.setenv("L23_STORAGE_AI_MODELS", str(tmp_path / "ai"))
    assert vr.models_dir() == tmp_path / "v"
    storage.reset_active_for_tests()


def test_storage_role_chosen(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    monkeypatch.setenv("L23_STORAGE_AI_MODELS", str(tmp_path / "ai"))
    storage.reset_active_for_tests()
    assert vr.models_dir() == tmp_path / "ai" / "voice"
    storage.reset_active_for_tests()


def test_installed_without_choice_uses_role_default(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    monkeypatch.setenv("L23_INSTALL_DIR", str(tmp_path / "install"))
    d = vr.models_dir()
    assert d.name == "voice" and d != vr.WORKSPACE_ROOT / "models" / "voice"
    storage.reset_active_for_tests()


def test_dev_checkout_keeps_workspace(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    assert vr.models_dir() == vr.WORKSPACE_ROOT / "models" / "voice"
    storage.reset_active_for_tests()


def test_state_exposes_voice_subpath(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    monkeypatch.setenv("L23_STORAGE_AI_MODELS", str(tmp_path / "ai"))
    storage.reset_active_for_tests()
    st = storage.get_state()
    ai = next(r for r in st["roles"] if r["role"] == "ai_models")
    assert ai["subpaths"]["voice_models"] == str(tmp_path / "ai" / "voice")
    storage.reset_active_for_tests()
