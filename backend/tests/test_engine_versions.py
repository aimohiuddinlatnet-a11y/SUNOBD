from pathlib import Path

from app.api import routes_system


def test_project_version(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.5.0"\n', encoding="utf-8")
    assert routes_system._project_version(tmp_path) == "1.5.0"
    assert routes_system._project_version(tmp_path / "missing") is None


def test_engine_versions_shape_and_no_paths():
    out = routes_system._engine_versions()
    assert set(out) == {"ace_step", "demucs"}
    for e in out.values():
        assert {"engine_version", "model", "model_revision"} <= set(e)
        assert "\\" not in str(e) and "/" not in str(e.get("engine_version") or "")
