"""Real-RVC wiring tests that do not need the GPU: launcher allow-list, GPL stub, derived-file pins, adapter hash gate.
The GPU end-to-end evidence is qa/evidence/5090/audit/batchV_voice (run_rvc_e2e.py); it is NOT re-run here."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from app.l23 import voice_runtime
from app.l23.errors import ErrorCode, L23Error

SCRIPTS = Path(voice_runtime.SOURCE_ROOT) / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = _load("voice_rvc_launch")
W = _load("voice_worker_rvc")


def test_derived_pins_match_between_runtime_and_worker():
    d = {w.relpath: (w.size, w.sha256) for w in voice_runtime.RUNTIMES["rvc"].derived}
    assert d == W.DERIVED and len(d) == 3


def test_launcher_runs_only_allow_listed_scripts():
    assert L.ALLOWED == {"train/preprocess.py", "train/dataset/extract_f0.py", "train/dataset/extract_hubert_feature.py",
                         "train/train.py", "train/train_index.py"}
    for bad in ("webui.py", "../evil.py", "tools/pymss_webui.py", "infer/cli.py", ""):
        p = subprocess.run([sys.executable, "-I", str(SCRIPTS / "voice_rvc_launch.py"), bad], capture_output=True, text=True, timeout=30)
        assert p.returncode == 2 and "not allowed" in p.stderr


def test_gpl_praat_module_is_stubbed_and_raises():
    saved = sys.modules.pop("parselmouth", None)
    try:
        L.install_stub()
        import parselmouth
        with pytest.raises(RuntimeError, match="GPL-3.0"):
            parselmouth.Sound([0.0], 16000)
    finally:
        sys.modules.pop("parselmouth", None)
        if saved is not None:
            sys.modules["parselmouth"] = saved


def test_voice_infer_refuses_model_whose_hash_differs_from_record(tmp_path, monkeypatch):
    model = tmp_path / "model_deadbeef.pth"
    model.write_bytes(b"not the recorded bytes")
    index = tmp_path / "model_cafe.index"
    index.write_bytes(b"x")
    src = tmp_path / "s.wav"
    src.write_bytes(b"RIFF")

    class NoSpawn:
        def __init__(self, work):
            pass

        def call(self, req, cancel, t):
            return {"ok": True}

        def close(self):
            pass
    monkeypatch.setattr(voice_runtime, "_WorkerProc", NoSpawn)
    with pytest.raises(L23Error) as e:
        voice_runtime._run_rvc({"kind": "voice_infer", "params": {"pitch_shift": 0}},
                               {"model": model, "index": index, "source_asset_id": src}, tmp_path, lambda: False)
    assert e.value.code == ErrorCode.MODEL_MISSING


def test_seed_vc_adapter_is_not_wired_even_if_everything_else_were_present(monkeypatch):
    monkeypatch.setattr(voice_runtime, "availability", lambda r, verify_hashes=True: {"available": True, "missing": []})
    with pytest.raises(L23Error) as e:
        voice_runtime.SubprocessAdapter("seed_vc").run({"kind": "voice_convert", "params": {}}, {}, Path("."), lambda: False)
    assert e.value.code == ErrorCode.NOT_AVAILABLE


def test_worker_refuses_to_start_engine_when_derived_hubert_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(tmp_path))
    with pytest.raises(W.WorkerError) as e:
        W.RvcBackend()._prepare()
    assert e.value.code == "WEIGHTS_UNVERIFIED"
