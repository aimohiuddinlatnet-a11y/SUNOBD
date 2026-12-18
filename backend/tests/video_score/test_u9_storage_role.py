"""U9: video_score_projects storage role end to end - data moved to a new root keeps assets/takes/artifacts reachable."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.video_score import jobs, store  # noqa: E402
from .test_wp08_api import B, CLIP, done, env, upload  # noqa: E402,F401


def test_moved_data_root_keeps_asset_proxy_reachable(env, tmp_path, monkeypatch):
    c = env.client
    r = upload(c, CLIP.read_bytes(), key="u9-reloc-1")
    assert r.status_code == 201, r.text
    aid = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    old_root = jobs.data_root()
    old_path = store.get_video_asset(aid, include_path=True)["path"]
    assert Path(old_path).is_file() and Path(old_path).is_relative_to(old_root)
    assert c.get(f"{B}/assets/{aid}/proxy").status_code == 200
    new_root = tmp_path / "moved_video_score"
    shutil.copytree(old_root, new_root)
    shutil.rmtree(old_root / "assets" / aid)           # simulate the old location being gone (migrate with cleanup)
    monkeypatch.setenv("VS_DATA_DIR", str(new_root))
    assert jobs.data_root() == new_root.resolve()
    a = store.get_video_asset(aid, include_path=True)
    assert Path(a["path"]).is_relative_to(new_root.resolve()) and Path(a["path"]).is_file()
    assert a["proxy_path"] is None or Path(a["proxy_path"]).is_relative_to(new_root.resolve())
    assert c.get(f"{B}/assets/{aid}/proxy").status_code == 200
    # an existing path is never rewritten, and an external (from-root) path is left alone
    assert store.relocate_path(str(CLIP)) == str(CLIP)
    ext = str(tmp_path / "gone" / "x.mp4")
    assert store.relocate_path(ext) == ext
    assert store.relocate_path(None) is None
    # unknown layout is not guessed
    assert store.relocate_path(str(tmp_path / "nowhere" / "assets" / "notahexid" / "p.mp4")).endswith("p.mp4")
    monkeypatch.delenv("VS_DATA_DIR")
    shutil.copytree(new_root / "assets" / aid, old_root / "assets" / aid)  # restore for later module tests


def test_storage_migrate_of_video_score_role_then_relocate(tmp_path, monkeypatch):
    """Real storage.migrate (copy + sha256 verify, source kept) of a populated video_score_projects folder, then the old
    absolute paths still resolve to the migrated copy."""
    from app import storage
    data = tmp_path / "data"; data.mkdir()
    (tmp_path / "install").mkdir(); (tmp_path / "home").mkdir()
    old = tmp_path / "old_vs"
    aid = "ab" * 16
    (old / "assets" / aid).mkdir(parents=True)
    (old / "assets" / aid / "source.mp4").write_bytes(CLIP.read_bytes()[:4096])
    (old / "takes" / aid).mkdir(parents=True)
    (old / "takes" / aid / "arr_x_cue-001_y.wav").write_bytes(b"RIFF" + b"\0" * 64)
    new = tmp_path / "new_vs"
    ctx = storage.Context(data_dir=data, settings_file=tmp_path / "cfg" / "storage.json", env={},
                          install_dirs=(tmp_path / "install",), home=tmp_path / "home")
    storage.apply_change({"video_score_projects": str(old)}, ctx)    # the role's recorded location
    storage.apply_change({"video_score_projects": str(new)}, ctx)    # the owner moves it
    res = storage.migrate("video_score_projects", ctx)               # copy + verify; the previous location is the source
    monkeypatch.setenv("VS_DATA_DIR", str(new))                      # the running backend resolves to the new root
    assert res["source_retained"] is True and res["files_total"] == 2
    assert (new / "assets" / aid / "source.mp4").is_file()
    shutil.rmtree(old)                                               # the owner later removes the old copy
    assert jobs.data_root() == new.resolve()
    for sub, name in (("assets", "source.mp4"), ("takes", "arr_x_cue-001_y.wav")):
        moved = store.relocate_path(str(old / sub / aid / name))
        assert Path(moved) == new.resolve() / sub / aid / name and Path(moved).is_file()
