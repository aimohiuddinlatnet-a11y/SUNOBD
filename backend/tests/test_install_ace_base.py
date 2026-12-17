"""scripts/install_ace_base.py with a tiny fake manifest. Installer logic only: fake bytes, not a model, not counted as AI."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "install_ace_base.py"
spec = importlib.util.spec_from_file_location("install_ace_base", SCRIPT)
iab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iab)

W, C = b"w" * 5000, b'{"a": 1}'
MAN = {"repo": "x/y", "revision": "r" * 40, "licence": "MIT", "model_dir_name": "m",
       "files": [{"path": "model.safetensors", "size": len(W), "sha256": hashlib.sha256(W).hexdigest(), "kind": "weights-safetensors"},
                 {"path": "config.json", "size": len(C), "git_sha1": hashlib.sha1(b"blob %d\0" % len(C) + C).hexdigest(), "kind": "config"}]}
DATA = {"model.safetensors": W, "config.json": C}


def fake_fetch(url, dest):
    assert url.startswith("https://huggingface.co/x/y/resolve/" + "r" * 40 + "/")
    dest.write_bytes(DATA[url.rsplit("/", 1)[1]])


def test_refuses_without_owner_approval_and_downloads_nothing(tmp_path, capsys):
    calls = []
    rc = iab.main(["--target-dir", str(tmp_path / "t")], MAN, lambda u, d: calls.append(u))
    assert rc == iab.EXIT_REFUSED and calls == [] and not (tmp_path / "t").exists()
    assert "REFUSED" in capsys.readouterr().err
    assert iab.main(["--target-dir", str(tmp_path / "t"), "--approved-by-owner", "  "], MAN, lambda u, d: calls.append(u)) == iab.EXIT_REFUSED


def test_verify_only_detects_missing_wrong_and_ok(tmp_path):
    t = tmp_path / "t"
    assert iab.main(["--target-dir", str(t), "--verify-only"], MAN) == iab.EXIT_BAD            # nothing there
    t.mkdir()
    (t / "model.safetensors").write_bytes(W)
    (t / "config.json").write_bytes(b'{"a": 2}')                                                # same size, wrong hash
    assert iab.verify(t, MAN) == {"config.json": "git_sha1 mismatch"}
    (t / "config.json").write_bytes(C)
    assert iab.main(["--target-dir", str(t), "--verify-only"], MAN) == 0
    (t / "x.incomplete").write_bytes(b"")
    assert "*.incomplete" in iab.verify(t, MAN)


def test_approved_install_verifies_before_moving_and_skips_correct_files(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"
    assert iab.main(["--target-dir", str(t), "--temp-dir", str(tmp), "--approved-by-owner", "Owner"], MAN, fake_fetch) == 0
    assert iab.verify(t, MAN) == {} and not list(tmp.glob("*"))                                 # temp cleaned
    calls = []
    assert iab.main(["--target-dir", str(t), "--temp-dir", str(tmp), "--approved-by-owner", "Owner"], MAN,
                    lambda u, d: calls.append(u)) == 0 and calls == []                         # no second download


def test_corrupt_download_never_reaches_target(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"
    bad = lambda u, d: d.write_bytes(b"z" * (len(W) if u.endswith(".safetensors") else len(C)))  # noqa: E731
    rc = iab.main(["--target-dir", str(t), "--temp-dir", str(tmp), "--approved-by-owner", "Owner"], MAN, bad)
    assert rc == iab.EXIT_BAD and not (t / "model.safetensors").exists() and not (t / "config.json").exists()


def test_wrong_existing_file_is_kept_as_rollback_copy(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"
    t.mkdir()
    (t / "config.json").write_bytes(b'{"a": 2}')
    assert iab.install(t, tmp, MAN, fake_fetch) == {}
    assert (t / "config.json").read_bytes() == C and list(t.glob("config.json.prev-*"))


def test_download_host_is_restricted():
    with pytest.raises(ValueError):
        iab.fetch("https://evil.example/x/y/resolve/r/model.safetensors", Path("never"))


def test_real_manifest_is_pinned_and_safetensors_only():
    m = iab.MANIFEST
    assert len(m["revision"]) == 40 and m["licence"] == "MIT"
    assert all(len(e.get("sha256", e.get("git_sha1"))) in (64, 40) for e in m["files"])
    assert not any(e["path"].endswith(".py") for e in m["files"]) and "model.safetensors" in {e["path"] for e in m["files"]}
    assert iab.main(["--target-dir", "nonexistent-dir-xyz"], m, lambda *a: pytest.fail("downloaded")) == iab.EXIT_REFUSED
