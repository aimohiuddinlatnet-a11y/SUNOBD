"""STU-030: the pinned `demucs_ft` pack (htdemucs_ft bag of 4) and the advanced-separation refusal/success switch.
No model is loaded here; real separation evidence: qa/evidence/5090/audit/batchY_stems."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from app import features, model_manager as mm, stems  # noqa: E402
from app.api import routes_models  # noqa: E402

SIGS = ["f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d"]


def test_demucs_ft_pack_pinned():
    p = mm.PACKS["demucs_ft"]
    assert p["repo"] == "adefossez/HTDemucs-ft" and len(p["revision"]) == 40 and p["licence"].startswith("Code: MIT") and "no licence published" in p["licence"] and "not clear" in p["licence_note"] and p["hf_cache"]
    paths = [e["path"] for e in p["files"]]
    assert paths[-1] == "htdemucs_ft.yaml"  # the yaml is installed last
    assert {f"{s}.safetensors" for s in SIGS} <= set(paths)
    for e in p["files"]:
        assert e["size"] > 0 and (len(e.get("sha256", "")) == 64 or len(e.get("git_sha1", "")) == 40)
        assert not e["path"].endswith((".bin", ".pt", ".pth", ".ckpt", ".pkl", ".th"))
    assert sum(e["size"] for e in p["files"]) < 400 * 1024 ** 2


def test_demucs_ft_pack_dir_is_hf_cache_snapshot(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert routes_models._pack_dir("demucs_ft") == tmp_path / "models--adefossez--HTDemucs-ft" / "snapshots" / mm.PACKS["demucs_ft"]["revision"]


def _snapshot(tmp_path, with_weights: bool):
    snap = tmp_path / "models--adefossez--HTDemucs-ft" / "snapshots" / "d"
    snap.mkdir(parents=True)
    (snap / "htdemucs_ft.yaml").write_text("models: [" + ", ".join(f"'{s}'" for s in SIGS) + "]\nweights: [\n  [1., 0., 0., 0.],\n]\n")
    if with_weights:
        for s in SIGS:
            (snap / f"{s}.safetensors").write_bytes(b"x")
    return snap


def test_advanced_refused_then_succeeds_when_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(stems.StemError, match="htdemucs_ft"):  # nothing installed: honest refusal
        stems.model_for("advanced")
    _snapshot(tmp_path, with_weights=False)  # yaml alone (half install) must not count
    assert not features.demucs_weights_installed("htdemucs_ft")
    with pytest.raises(stems.StemError, match="htdemucs_ft"):
        stems.model_for("advanced")
    for s in SIGS:
        (next(tmp_path.glob("models--*/snapshots/*")) / f"{s}.safetensors").write_bytes(b"x")
    assert features.demucs_weights_installed("htdemucs_ft")
    assert stems.model_for("advanced") == "htdemucs_ft"


def test_done_quick_job_is_not_returned_for_advanced(monkeypatch):
    """Asking for another quality after a finished run must start a new run, not hand back the old (quick) result."""
    spawned = []
    monkeypatch.setattr(stems.bg, "spawn", lambda coro, name=None: (spawned.append(name), coro.close()))
    monkeypatch.setattr(features, "demucs_weights_installed", lambda m: True)
    monkeypatch.setitem(stems._jobs, 991, stems.StemJob(status="done", quality="quick", model="htdemucs"))
    import asyncio

    def run(c):  # private loop: leave the global event-loop state untouched for other tests
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(c)
        finally:
            loop.close()

    same = run(stems.start(991, quality="quick"))
    assert same.model == "htdemucs" and not spawned
    adv = run(stems.start(991, quality="advanced"))
    assert adv.model == "htdemucs_ft" and adv.status == "queued" and spawned
    stems._jobs.pop(991, None)
