"""scripts/install_rvc_weights.py with a tiny fake manifest, plus pin/gate consistency checks against voice_runtime.
Installer logic only: fake bytes, not a model, not a voice conversion, not counted as AI evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "install_rvc_weights.py"
spec = importlib.util.spec_from_file_location("install_rvc_weights", SCRIPT)
irw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(irw)

sys.path.insert(0, str(ROOT / "source" / "backend"))
from app.l23 import voice_runtime  # noqa: E402

W, P, O = b"w" * 5000, b"p" * 3000, b"o" * 700   # fake bytes; O is an optional file
DATA = {"hubert_base.pt": W, "pretrained_v2/f0G40k.pth": P, "pretrained_v2/f0G48k.pth": O}
MAN = {"repo": "x/y", "revision": "r" * 40, "licence": "MIT", "runtime_dir_name": "rvc",
       "files": [
           {"path": "hubert_base.pt", "size": len(W), "sha256": hashlib.sha256(W).hexdigest(), "kind": "pickle-hash-only", "needed_for": "t"},
           {"path": "pretrained_v2/f0G40k.pth", "size": len(P), "sha256": hashlib.sha256(P).hexdigest(), "kind": "pickle-hash-only", "needed_for": "t"},
           {"path": "pretrained_v2/f0G48k.pth", "size": len(O), "sha256": hashlib.sha256(O).hexdigest(), "kind": "pickle-hash-only",
            "needed_for": "t", "optional": True},
       ]}


def fake_fetch(url, dest):
    assert url.startswith("https://huggingface.co/x/y/resolve/" + "r" * 40 + "/")
    dest.write_bytes(DATA[url.split("/resolve/" + "r" * 40 + "/", 1)[1]])


def test_refuses_without_owner_approval_and_downloads_nothing(tmp_path, capsys):
    calls = []
    rc = irw.main(["--target", str(tmp_path / "t")], MAN, lambda u, d: calls.append(u))
    assert rc == irw.EXIT_REFUSED and calls == [] and not (tmp_path / "t").exists()
    assert "REFUSED" in capsys.readouterr().err
    assert irw.main(["--target", str(tmp_path / "t"), "--approved-by-owner", "  "], MAN, lambda u, d: calls.append(u)) == irw.EXIT_REFUSED
    assert calls == []


def test_verify_only_detects_missing_wrong_and_ok(tmp_path):
    t = tmp_path / "t"
    assert irw.main(["--target", str(t), "--verify-only"], MAN) == irw.EXIT_BAD          # nothing there
    t.mkdir()
    (t / "hubert_base.pt").write_bytes(W)
    (t / "pretrained_v2").mkdir()
    (t / "pretrained_v2" / "f0G40k.pth").write_bytes(b"x" * len(P))                     # right size, wrong bytes
    assert irw.main(["--target", str(t), "--verify-only"], MAN) == irw.EXIT_BAD
    assert set(irw.verify(t, MAN)) == {"pretrained_v2/f0G40k.pth"}
    (t / "pretrained_v2" / "f0G40k.pth").write_bytes(P)
    assert irw.verify(t, MAN) == {}
    assert irw.main(["--target", str(t), "--verify-only"], MAN) == 0


def test_optional_48k_is_ignored_unless_requested_or_present(tmp_path):
    t = tmp_path / "t"
    t.mkdir()
    (t / "hubert_base.pt").write_bytes(W)
    (t / "pretrained_v2").mkdir()
    (t / "pretrained_v2" / "f0G40k.pth").write_bytes(P)
    assert irw.verify(t, MAN) == {}                                   # optional absent: fine
    assert set(irw.verify(t, MAN, with_48k=True)) == {"pretrained_v2/f0G48k.pth"}   # requested but missing
    (t / "pretrained_v2" / "f0G48k.pth").write_bytes(b"bad" * 100)
    assert set(irw.verify(t, MAN)) == {"pretrained_v2/f0G48k.pth"}   # present but wrong is always reported


def test_approved_install_moves_only_verified_files_and_skips_correct_ones(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"
    failures = irw.install(t, tmp, MAN, fetcher=fake_fetch)
    assert failures == {}
    assert irw.verify(t, MAN) == {}
    assert not (t / "pretrained_v2" / "f0G48k.pth").exists()          # optional not fetched by default
    calls = []
    assert irw.install(t, tmp, MAN, fetcher=lambda u, d: calls.append(u)) == {}
    assert calls == []                                                 # already correct: no second download


def test_bad_download_is_never_moved_into_target(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"

    def corrupt(url, dest):
        dest.write_bytes(b"z" * len(W) if url.endswith("hubert_base.pt") else DATA[url.split("/resolve/" + "r" * 40 + "/", 1)[1]])

    failures = irw.install(t, tmp, MAN, fetcher=corrupt)
    assert set(failures) == {"hubert_base.pt"} and "verification failed" in failures["hubert_base.pt"]
    assert not (t / "hubert_base.pt").exists()                          # never reached the model folder
    assert (t / "pretrained_v2" / "f0G40k.pth").exists()                # the good file still installed
    assert not any(tmp.rglob("*.part"))                                 # staging cleaned


def test_wrong_older_file_is_kept_as_rollback_copy(tmp_path):
    t, tmp = tmp_path / "t", tmp_path / "tmp"
    t.mkdir()
    (t / "hubert_base.pt").write_bytes(b"old-wrong-file-" * 10)
    assert irw.install(t, tmp, MAN, fetcher=fake_fetch) == {}
    assert (t / "hubert_base.pt").read_bytes() == W
    prev = list(t.glob("hubert_base.pt.prev-*"))
    assert len(prev) == 1 and prev[0].read_bytes().startswith(b"old-wrong-file-")


def test_download_host_is_restricted_to_huggingface(tmp_path):
    with pytest.raises(ValueError):
        irw.fetch("https://example.com/x/resolve/abc/hubert_base.pt", tmp_path / "f")


def test_target_default_follows_runtime_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("L23_VOICE_MODELS_DIR", raising=False)
    monkeypatch.delenv("L23_STORAGE_AI_MODELS", raising=False)
    assert irw.default_target() == ROOT / "models" / "voice" / "rvc"
    monkeypatch.setenv("L23_STORAGE_AI_MODELS", str(tmp_path / "ai"))
    assert irw.default_target() == tmp_path / "ai" / "voice" / "rvc"
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(tmp_path / "vm"))
    assert irw.default_target() == tmp_path / "vm" / "rvc"            # runtime's own override wins


def test_plan_lists_files_licence_and_warns_about_pickles(capsys, tmp_path):
    assert irw.main(["--target", str(tmp_path / "t")], MAN) == irw.EXIT_REFUSED
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert plan["licence"] == "MIT" and plan["total_bytes"] == len(W) + len(P) and "pickle" in plan["warning"]


def test_installer_manifest_matches_runtime_pins():
    """The installer and voice_runtime must pin the same revision, sizes and sha256 values (docs/VOICE_MODEL_APPROVAL_REQUEST.md)."""
    rt = voice_runtime.RUNTIMES["rvc"]
    assert irw.MANIFEST["repo"] == "lj1995/VoiceConversionWebUI"
    assert irw.MANIFEST["revision"] in voice_runtime._LJ
    by_path = {e["path"]: e for e in irw.MANIFEST["files"]}
    for w in rt.weights:
        e = by_path[w.relpath]
        assert (e["size"], e["sha256"]) == (w.size, w.sha256), w.name
    assert len(irw.active_entries(irw.MANIFEST)) == 4                  # 586.7 MB required set
    assert sum(e["size"] for e in irw.active_entries(irw.MANIFEST)) == 586_674_157   # 586.7 MB required set


def test_installer_never_loads_pickles_or_imports_torch():
    import ast
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"torch", "pickle", "cloudpickle", "dill"}, imported
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    attrs = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"exec", "eval", "compile", "__import__"}
    assert "load" not in attrs and "loads" not in attrs


def test_rvc_needs_owner_approval_file_and_engine_stays_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("L23_VOICE_APPROVALS", str(tmp_path / "none.json"))
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(tmp_path / "none"))
    a = voice_runtime.availability("rvc")
    assert a["available"] is False
    assert any(m.startswith("owner approval") for m in a["missing"])
    assert any("weight hubert_base" in m for m in a["missing"])
    # the approval alone is not enough: weights and venv are still required
    (tmp_path / "ok.json").write_text(json.dumps({"rvc": {"approved": True, "approved_by": "owner", "date": "2026-12-18"}}), encoding="utf-8")
    monkeypatch.setenv("L23_VOICE_APPROVALS", str(tmp_path / "ok.json"))
    b = voice_runtime.availability("rvc")
    assert b["available"] is False and not any(m.startswith("owner approval") for m in b["missing"])
    assert b["state"] == "weights_not_installed"


def test_seed_vc_gate_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("L23_VOICE_APPROVALS", str(tmp_path / "none.json"))
    a = voice_runtime.availability("seed_vc")
    assert a["gpl"] is True and any(m.startswith("owner approval") for m in a["missing"])
