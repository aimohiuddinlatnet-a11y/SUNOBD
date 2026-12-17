"""Storage locations (app/storage.py, app/api/routes_storage.py): validation, refusals, env/settings precedence,
migration (copy + verify, never delete), the API contract and the start-up environment."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import storage
from app.api import routes_storage

WIN = sys.platform == "win32"


@pytest.fixture
def ctx(tmp_path):
    data = tmp_path / "root" / "data"
    data.mkdir(parents=True)
    (tmp_path / "install").mkdir()
    (tmp_path / "home").mkdir()
    return storage.Context(data_dir=data, settings_file=tmp_path / "cfg" / "storage.json", env={},
                           install_dirs=(tmp_path / "install",), home=tmp_path / "home")


def test_default_locations_hang_off_the_data_dir(ctx):
    state = storage.get_state(ctx)
    roles = {r["role"]: r for r in state["roles"]}
    assert set(roles) == set(storage.ROLES) and len(storage.ROLES) == 8
    assert Path(roles["music_projects"]["path"]) == ctx.data_dir
    assert Path(roles["generated_music"]["path"]) == ctx.data_dir / "files"
    assert Path(roles["voice_profiles"]["path"]) == ctx.data_dir / "l23_voice"
    assert Path(roles["ai_models"]["path"]) == ctx.data_dir.parent / "models"
    assert all(r["source"] == "default" for r in roles.values())
    assert all(isinstance(r["free_bytes"], int) for r in roles.values())
    assert roles["music_projects"]["managed_items"] == ["aicollector.db"]


def test_default_paths_have_no_machine_specific_drive():
    import app.config as cfg
    text = Path(cfg.__file__).read_text(encoding="utf-8")
    assert "E:\\AI" not in text and "E:/AI" not in text


def test_set_and_read_back_persists_outside_the_data_folder(ctx, tmp_path):
    target = tmp_path / "bigdrive" / "models"
    result = storage.apply_change({"ai_models": str(target)}, ctx)
    assert result["changes"][0]["changed"] and target.is_dir()
    assert json.loads(ctx.settings_file.read_text())["locations"]["ai_models"] == str(target.resolve())
    state = storage.get_state(ctx)
    ai = next(r for r in state["roles"] if r["role"] == "ai_models")
    assert ai["source"] == "settings" and Path(ai["path"]) == target.resolve()
    assert ctx.audit_file.is_file()


def test_env_beats_settings_and_cannot_be_changed_through_the_api(ctx, tmp_path):
    ctx.env["L23_STORAGE_TEMP"] = str(tmp_path / "envtmp")
    path, source, var = storage.resolve("temp", ctx)
    assert source == "env" and var == "L23_STORAGE_TEMP"
    with pytest.raises(storage.StorageError) as e:
        storage.apply_change({"temp": str(tmp_path / "other")}, ctx)
    assert e.value.code == "env_locked" and e.value.status == 409


def test_legacy_vs_data_dir_env_is_an_alias_for_video_score_projects(ctx, tmp_path):
    ctx.env["VS_DATA_DIR"] = str(tmp_path / "vs")
    assert storage.resolve("video_score_projects", ctx)[1] == "env"


@pytest.mark.parametrize("raw, code", [
    ("", "empty"), ("   ", "empty"), (None, "empty"), (5, "empty"),
    ("relative\\folder", "not_absolute"), ("models", "not_absolute"), ("~/models", "not_absolute"),
    ("%APPDATA%\\x", "not_absolute"),
    ("C:\\a\\..\\b", "traversal"), ("C:/a/../../b", "traversal"),
    ("C:\\a\x00b", "invalid"),
    ("\\\\server\\share\\models", "network"), ("//server/share/models", "network"),
])
def test_refuses_bad_paths(ctx, raw, code):
    if not WIN and code in ("network",) and raw.startswith("\\\\"):
        pytest.skip("UNC form is Windows-specific")
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("ai_models", raw, ctx)
    assert e.value.code == code


@pytest.mark.skipif(not WIN, reason="Windows system folders")
@pytest.mark.parametrize("raw", ["C:\\", "C:\\Windows", "C:\\Windows\\System32\\x", "C:\\Program Files\\L23", "C:\\Program Files (x86)\\x"])
def test_refuses_drive_root_and_system_dirs(ctx, raw):
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("ai_models", raw, ctx)
    assert e.value.code in ("drive_root", "system_dir")


def test_refuses_install_dir_and_user_profile(ctx, tmp_path):
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("temp", str(tmp_path / "install" / "sub"), ctx)
    assert e.value.code == "install_dir"
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("temp", str(ctx.home), ctx)
    assert e.value.code == "system_dir"
    # ... but a folder inside the profile is fine
    assert storage.validate_location("temp", str(ctx.home / "L23tmp"), ctx)[0].name == "L23tmp"


def test_refuses_a_file_and_a_duplicate_role_path(ctx, tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("temp", str(f), ctx)
    assert e.value.code == "not_directory"
    storage.apply_change({"temp": str(tmp_path / "shared")}, ctx)
    with pytest.raises(storage.StorageError) as e:
        storage.apply_change({"ai_models": str(tmp_path / "shared")}, ctx)
    assert e.value.code == "duplicate"


def test_refuses_missing_drive_and_validate_creates_nothing(ctx):
    missing = "Q:\\nope\\models" if WIN else "/nonexistent-root-xyz/models"
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("ai_models", missing, ctx)
    assert e.value.code in ("not_creatable", "system_dir")


def test_dry_run_and_validation_failure_write_nothing(ctx, tmp_path):
    target = tmp_path / "newplace"
    out = storage.apply_change({"temp": str(target)}, ctx, dry_run=True)
    assert out["dry_run"] and not target.exists() and not ctx.settings_file.exists()
    with pytest.raises(storage.StorageError):
        storage.apply_change({"temp": str(target), "ai_models": "relative"}, ctx)
    assert not ctx.settings_file.exists() and not target.exists()  # all-or-nothing


def test_low_free_space_is_a_warning_not_a_refusal(ctx, tmp_path, monkeypatch):
    monkeypatch.setitem(storage.MIN_FREE_BYTES, "ai_models", 1 << 62)
    path, warnings = storage.validate_location("ai_models", str(tmp_path / "m"), ctx)
    assert warnings and "low free space" in warnings[0]
    monkeypatch.setattr(storage, "HARD_MIN_FREE_BYTES", 1 << 62)
    with pytest.raises(storage.StorageError) as e:
        storage.validate_location("ai_models", str(tmp_path / "m"), ctx)
    assert e.value.code == "no_space"


def test_changing_a_location_never_moves_or_deletes_data(ctx, tmp_path):
    old = ctx.data_dir / "l23_voice" / "p1"
    old.mkdir(parents=True)
    (old / "a.wav").write_bytes(b"voice")
    out = storage.apply_change({"voice_profiles": str(tmp_path / "newvoice")}, ctx)
    ch = out["changes"][0]
    assert ch["existing_at_old"]["files"] == 1 and ch["migrate_available"]
    assert (old / "a.wav").read_bytes() == b"voice"
    assert not any((tmp_path / "newvoice").iterdir())
    state = storage.get_state(ctx)
    row = next(r for r in state["roles"] if r["role"] == "voice_profiles")
    assert row["pending_migration"]["from"] == str(old.parent)


def _setup_voice(ctx, tmp_path):
    old = ctx.data_dir / "l23_voice"
    (old / "p1").mkdir(parents=True)
    (old / "p1" / "a.wav").write_bytes(b"A" * 5000)
    (old / "p2.json").write_text("{}")
    new = tmp_path / "newvoice"
    storage.apply_change({"voice_profiles": str(new)}, ctx)
    return old, new.resolve()


def test_migrate_copies_verifies_and_keeps_the_source(ctx, tmp_path):
    old, new = _setup_voice(ctx, tmp_path)
    plan = storage.migrate("voice_profiles", ctx, dry_run=True)
    assert plan["files_total"] == 2 and not (new / "p2.json").exists()
    seen = []
    res = storage.migrate("voice_profiles", ctx, progress=seen.append)
    assert res["complete"] and res["copied"] == 2 and res["verified"] == 2 and res["source_retained"]
    assert (new / "p1" / "a.wav").read_bytes() == b"A" * 5000
    assert (old / "p1" / "a.wav").exists() and (old / "p2.json").exists()  # never deleted
    assert seen and seen[-1]["files_done"] == 2
    assert "voice_profiles" not in storage.load_settings(ctx)["previous"]
    events = [e["event"] for e in storage.read_audit(ctx)]
    assert events.count("migrate_start") == 1 and events.count("migrate_end") == 1
    # repeating is safe: identical files are skipped
    storage.apply_change({"voice_profiles": str(new)}, ctx)  # same value: no-op
    res2 = storage.migrate("voice_profiles", ctx, source=str(old))
    assert res2["copied"] == 0 and res2["skipped_identical"] == 2


def test_migrate_never_overwrites_a_different_file(ctx, tmp_path):
    old, new = _setup_voice(ctx, tmp_path)
    (new / "p1").mkdir(parents=True)
    (new / "p1" / "a.wav").write_bytes(b"DIFFERENT")
    res = storage.migrate("voice_profiles", ctx)
    assert not res["complete"] and len(res["conflicts"]) == 1
    assert (new / "p1" / "a.wav").read_bytes() == b"DIFFERENT"
    assert (old / "p1" / "a.wav").read_bytes() == b"A" * 5000
    # the pending hint stays until it is complete
    assert storage.load_settings(ctx)["previous"].get("voice_profiles")


def test_migrate_refuses_an_arbitrary_source(ctx, tmp_path):
    _setup_voice(ctx, tmp_path)
    secret = tmp_path / "secrets"
    secret.mkdir()
    (secret / "x").write_text("x")
    with pytest.raises(storage.StorageError) as e:
        storage.migrate("voice_profiles", ctx, source=str(secret))
    assert e.value.code == "source_not_allowed" and e.value.status == 403


def test_migrate_without_a_previous_location_is_404(ctx):
    with pytest.raises(storage.StorageError) as e:
        storage.migrate("temp", ctx)
    assert e.value.code == "no_source"


def test_migrate_music_projects_copies_only_the_database_consistently(ctx, tmp_path):
    db = ctx.data_dir / "aicollector.db"
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("create table t(x)")
    con.execute("insert into t values (42)")
    con.commit()  # left open on purpose: a running backend holds it
    (ctx.data_dir / "files").mkdir()
    (ctx.data_dir / "files" / "song.wav").write_bytes(b"x")
    new = tmp_path / "projects"
    storage.apply_change({"music_projects": str(new)}, ctx)
    res = storage.migrate("music_projects", ctx)
    con.close()
    assert res["complete"] and res["files_total"] == 1
    assert sqlite3.connect(new.resolve() / "aicollector.db").execute("select x from t").fetchone() == (42,)
    assert not (new / "files").exists()  # the shared folder's other roles were not touched
    assert db.exists()


def test_resetting_to_default_clears_the_override(ctx, tmp_path):
    storage.apply_change({"temp": str(tmp_path / "t1")}, ctx)
    storage.apply_change({"temp": None}, ctx)
    assert storage.resolve("temp", ctx)[1] == "default"


def test_apply_environment_sets_engine_variables(ctx, tmp_path, monkeypatch):
    for k in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR", "ACESTEP_TMPDIR", "L23_MODELS_DIR"):
        monkeypatch.setenv(k, "untouched")
    monkeypatch.setenv("VS_VLM_MODEL_DIR", "")  # empty: unset for the app, restored by the fixture
    storage.apply_change({"model_cache": str(tmp_path / "cache"), "ai_models": str(tmp_path / "models"),
                          "temp": str(tmp_path / "scratch")}, ctx)
    out = storage.apply_environment(ctx)
    cache = (tmp_path / "cache").resolve()
    assert Path(out["HF_HOME"]) == cache / "huggingface" and Path(os.environ["TORCH_HOME"]) == cache / "torch"
    assert Path(os.environ["HF_HUB_CACHE"]) == cache / "huggingface" / "hub"
    assert Path(os.environ["L23_MODELS_DIR"]) == (tmp_path / "models").resolve()
    assert Path(os.environ["TEMP"]) == (tmp_path / "scratch").resolve()
    # F19: the ACE-Step engine's own temp (api_audio) follows the temp role through its ACESTEP_TMPDIR
    assert Path(os.environ["ACESTEP_TMPDIR"]) == (tmp_path / "scratch").resolve() / "acestep"
    assert Path(os.environ["VS_VLM_MODEL_DIR"]) == (tmp_path / "models").resolve() / "video-score" / "Qwen3-VL-4B-Instruct"


def test_apply_environment_leaves_unchosen_roles_alone(ctx, monkeypatch):
    monkeypatch.setenv("HF_HOME", "keep-me")
    assert storage.apply_environment(ctx) == {} and os.environ["HF_HOME"] == "keep-me"


# ----------------------------------------------------------------------------------------------------------- API
@pytest.fixture
def client(ctx, monkeypatch):
    monkeypatch.setattr(storage, "default_context", lambda: ctx)
    storage.reset_active_for_tests()
    app = FastAPI()
    app.include_router(routes_storage.router)
    yield TestClient(app)
    storage.reset_active_for_tests()


def test_api_get_put_validate_contract(client, ctx, tmp_path):
    r = client.get("/api/settings/storage")
    assert r.status_code == 200
    body = r.json()
    assert [x["role"] for x in body["roles"]] == list(storage.ROLES)
    for key in ("path", "default_path", "source", "free_bytes", "writable", "exists", "warnings", "applies", "restart_required"):
        assert key in body["roles"][0]
    target = tmp_path / "apimodels"
    v = client.post("/api/settings/storage/validate", json={"locations": {"ai_models": str(target)}})
    assert v.status_code == 200 and v.json()["dry_run"] and not target.exists()
    p = client.put("/api/settings/storage", json={"locations": {"ai_models": str(target)}})
    assert p.status_code == 200 and p.json()["state"]["restart_required"] is True
    assert target.is_dir()


def test_api_refusals_carry_code_and_status(client, tmp_path):
    r = client.put("/api/settings/storage", json={"locations": {"ai_models": "relative/x"}})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "not_absolute"
    r = client.put("/api/settings/storage", json={"locations": {"nope": str(tmp_path / "z")}})
    assert r.status_code == 404
    r = client.put("/api/settings/storage", json={"locations": {"temp": "C:\\a\\..\\b" if WIN else "/a/../b"}})
    assert r.json()["detail"]["code"] == "traversal"
    r = client.post("/api/settings/storage/migrate", json={"role": "temp"})
    assert r.status_code == 404


def test_api_migrate_job_runs_to_completion(client, ctx, tmp_path):
    old, new = _setup_voice(ctx, tmp_path)
    dry = client.post("/api/settings/storage/migrate", json={"role": "voice_profiles", "dry_run": True}).json()
    assert dry["files_total"] == 2
    job = client.post("/api/settings/storage/migrate", json={"role": "voice_profiles"}).json()
    import time
    for _ in range(100):
        st = client.get(f"/api/settings/storage/migrate/{job['job_id']}").json()
        if st["state"] != "running":
            break
        time.sleep(0.05)
    assert st["state"] == "done" and st["result"]["copied"] == 2
    assert (old / "p2.json").exists()
    assert client.get("/api/settings/storage/migrate/unknown").status_code == 404
    assert any(e["event"] == "migrate_end" for e in client.get("/api/settings/storage/audit").json()["entries"])


def test_writable_probe_makes_one_attempt_and_leaves_nothing(tmp_path, monkeypatch):
    assert storage._writable(tmp_path) is True
    assert list(tmp_path.iterdir()) == []
    assert storage._writable(tmp_path / "missing") is False
    # a refused create (a folder the user may not write to) must answer at once, not retry thousands of times
    calls = []

    def refuse(*a, **k):
        calls.append(a)
        raise PermissionError("denied")

    monkeypatch.setattr(storage.os, "open", refuse)
    monkeypatch.setattr(storage.tempfile, "mkstemp", lambda *a, **k: pytest.fail("mkstemp retries a refused create 10 000 times"))
    assert storage._writable(tmp_path) is False
    assert len(calls) == 1


def test_settings_file_with_a_utf8_bom_is_read(ctx, tmp_path):
    """F12: PowerShell's `Set-Content -Encoding utf8` writes a BOM; the backend must not ignore such a file."""
    target = tmp_path / "bom-models"
    ctx.settings_file.parent.mkdir(parents=True, exist_ok=True)
    ctx.settings_file.write_text(json.dumps({"version": 1, "locations": {"ai_models": str(target)}}), encoding="utf-8-sig")
    assert ctx.settings_file.read_bytes()[:3] == b"\xef\xbb\xbf"
    assert storage.load_settings(ctx)["locations"]["ai_models"] == str(target)
