"""RVC worker protocol/safety tests. The stub backend is a PROTOCOL stub (labelled sine, not AI, not a singer)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.l23 import voice_runtime

SCRIPT = Path(voice_runtime.SOURCE_ROOT) / "scripts" / "voice_worker_rvc.py"
spec = importlib.util.spec_from_file_location("voice_worker_rvc", SCRIPT)
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)


def run_worker(lines, env_extra=None, args=("--stub",), work=None):
    env = {**os.environ, "L23_RVC_WORKER_TEST_STUB": "1", **(env_extra or {})}
    a = list(args) + (["--work-dir", str(work)] if work else [])
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), *a], input="\n".join(lines) + "\n", capture_output=True,
                       text=True, env=env, timeout=60)
    return p, [json.loads(x) for x in p.stdout.splitlines() if x.strip()]


def test_manifest_matches_runtime_spec():
    spec_w = {w.relpath: (w.size, w.sha256) for w in voice_runtime.RUNTIMES["rvc"].weights}
    assert W.WEIGHTS == spec_w and W.PINNED_SHA == voice_runtime.RUNTIMES["rvc"].pinned_sha


def test_stub_protocol_roundtrip_and_label(tmp_path):
    p, r = run_worker([json.dumps({"id": 1, "op": "hello"}),
                       json.dumps({"id": 2, "op": "infer", "input": "in.wav", "output": "out.wav"}),
                       json.dumps({"id": 3, "op": "shutdown"})], work=tmp_path)
    assert p.returncode == 0
    assert r[0]["stub"] is True and r[0]["weights_only_enforced"] is True and r[0]["backend"] == "stub"
    assert r[1]["ok"] and r[1]["counts_as_ai"] is False and r[1]["label"] == "STUB_NOT_AI_NOT_A_SINGER"
    assert (tmp_path / "out.wav").is_file() and r[2]["bye"]


def test_stub_refused_without_test_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "L23_RVC_WORKER_TEST_STUB"}
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), "--stub"], input="", capture_output=True, text=True, env=env)
    assert p.returncode == 2


@pytest.mark.parametrize("bad", ["../x.wav", "a/b.wav", "C:\\x.wav", "/etc/passwd", "a b.wav", "..", "", "x" * 80])
def test_path_and_shell_input_refused(tmp_path, bad):
    _, r = run_worker([json.dumps({"id": 1, "op": "infer", "input": "in.wav", "output": bad})], work=tmp_path)
    assert r[0]["ok"] is False and r[0]["code"] == "INVALID_INPUT"


def test_unknown_op_and_garbage(tmp_path):
    _, r = run_worker(["not json", json.dumps({"id": 5, "op": "rm -rf"}), json.dumps([1])], work=tmp_path)
    assert [x["code"] for x in r] == ["INVALID_INPUT"] * 3 and not any(x["ok"] for x in r)


def test_production_worker_disabled_until_approved_and_verified(tmp_path):
    env = {"L23_VOICE_APPROVALS": str(tmp_path / "none.json"), "L23_VOICE_MODELS_DIR": str(tmp_path / "m")}
    # no stub: production gate order is approval, then weights, then (still) not wired
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), "--work-dir", str(tmp_path)],
                       input=json.dumps({"id": 1, "op": "infer", "input": "a.wav", "output": "b.wav"}) + "\n",
                       capture_output=True, text=True, env={**os.environ, **env})
    r = json.loads(p.stdout)
    assert r["ok"] is False and r["code"] == "NOT_APPROVED"


def test_gate_weights_hash_reverified_each_job(tmp_path, monkeypatch):
    models = tmp_path / "m"
    (models / "rvc").mkdir(parents=True)
    f = models / "rvc" / "hubert_base.pt"
    f.write_bytes(b"abc")
    monkeypatch.setattr(W, "WEIGHTS", {"hubert_base.pt": (3, hashlib.sha256(b"abc").hexdigest())})
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(models))
    ap = tmp_path / "ap.json"
    ap.write_text(json.dumps({"rvc": {"approved": True, "approved_by": "t", "date": "2026-01-01"}}))
    monkeypatch.setenv("L23_VOICE_APPROVALS", str(ap))
    w = W.Worker(tmp_path)
    req = {"id": 1, "op": "infer", "input": "a.wav", "output": "b.wav"}
    with pytest.raises(W.WorkerError) as e:
        w.handle(req)
    assert e.value.code == "INFERENCE_NOT_WIRED"  # all gates passed; real inference still disabled
    f.write_bytes(b"abd")  # tampered after start: caught on the next job
    with pytest.raises(W.WorkerError) as e:
        w.handle(req)
    assert e.value.code == "WEIGHTS_UNVERIFIED"
    ap.write_text("{}")
    with pytest.raises(W.WorkerError) as e:
        w.handle(req)
    assert e.value.code == "NOT_APPROVED"


def test_load_checkpoint_forces_weights_only_and_never_falls_back(tmp_path):
    calls = []

    def loader(path, **kw):
        calls.append(kw)
        if kw.get("weights_only") is not True:
            raise AssertionError("must be weights_only")
        raise RuntimeError("Unsupported global")  # what a restricted unpickler raises for a code-carrying pickle

    with pytest.raises(W.WorkerError) as e:
        W.load_checkpoint(tmp_path / "x.pt", loader)
    assert e.value.code == "UNSAFE_CHECKPOINT" and len(calls) == 1 and calls[0]["weights_only"] is True


def test_real_torch_refuses_malicious_pickle_and_loads_tensor_dict(tmp_path):
    vp = voice_runtime.venv_python()
    if not vp.is_file():
        pytest.skip("voice venv not present")
    code = r"""
import sys, pickle, json, importlib.util
spec = importlib.util.spec_from_file_location('w', sys.argv[1]); W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
import torch, pathlib
d = pathlib.Path(sys.argv[2])
torch.save({'weight': torch.zeros(2, 2)}, d / 'ok.pt')
class Evil:
    def __reduce__(self):
        import os
        return (os.system, ('echo pwned > ' + str(d / 'pwned.txt'),))
pickle.dump(Evil(), open(d / 'evil.pt', 'wb'))
out = {}
out['ok'] = sorted(W.load_checkpoint(d / 'ok.pt').keys())
try:
    W.load_checkpoint(d / 'evil.pt'); out['evil'] = 'LOADED'
except W.WorkerError as e:
    out['evil'] = e.code
out['pwned'] = (d / 'pwned.txt').exists()
print(json.dumps(out))
"""
    p = subprocess.run([str(vp), "-I", "-c", code, str(SCRIPT), str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-500:]
    assert json.loads(p.stdout.splitlines()[-1]) == {"ok": ["weight"], "evil": "UNSAFE_CHECKPOINT", "pwned": False}


def test_network_is_blocked_in_worker():
    code = ("import sys,importlib.util;s=importlib.util.spec_from_file_location('w',sys.argv[1]);W=importlib.util.module_from_spec(s);"
            "s.loader.exec_module(W);W.block_network();import socket\n"
            "try:\n socket.create_connection(('127.0.0.1',9),timeout=1);print('OPEN')\nexcept OSError as e:\n print('BLOCKED')")
    p = subprocess.run([sys.executable, "-I", "-c", code, str(SCRIPT)], capture_output=True, text=True, timeout=30)
    assert p.stdout.strip() == "BLOCKED"
