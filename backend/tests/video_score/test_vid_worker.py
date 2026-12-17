"""Persistent ACE-Step worker (scripts/l23_worker.py) + generate.WorkerAdapter: protocol, GPU lock, failure policy.

Every audio file here comes from the worker's STUB engine (FIXTURE-STUB-NOT-AI): no torch, no GPU, no model; it is
never counted as AI output. Real-GPU acceptance is separate (scripts/vid_worker_validate.py, qa/evidence/5090/vid/
worker_validation/)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from app.l23 import ErrorCode, L23Error  # noqa: E402
from app.video_score import generate as gen, gpu  # noqa: E402

WORKER = Path(gen.WORKER)
PY = sys.executable          # backend venv: numpy + soundfile, no torch needed by the stub engine


def stub_adapter(tmp: Path, **kw) -> gen.WorkerAdapter:
    return gen.WorkerAdapter(python_exe=PY, engine="stub", lock_path=tmp / "gpu.lock", evidence_root=tmp / "ev",
                             log_dir=tmp / "logs", start_timeout_s=60, **{"timeout_s": 60, **kw})


def req(tmp: Path, name: str, **kw) -> gen.AdapterRequest:
    base = dict(name=name, task="text2music", dit="acestep-v15-turbo", caption="test", lyrics="[Instrumental]",
                instrumental=True, bpm=120, keyscale="", duration=2.0, seed=7, steps=8, guidance=1.0,
                out_dir=tmp / "takes")
    base.update(kw)
    return gen.AdapterRequest(**base)


def spawn_raw(tmp: Path, *extra: str) -> subprocess.Popen:
    return subprocess.Popen([PY, str(WORKER), "--engine=stub", f"--lock={tmp / 'gpu.lock'}",
                             f"--evidence-root={tmp / 'ev'}", "--bench=", *extra],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            encoding="utf-8")


def rpc(p: subprocess.Popen, obj: dict) -> None:
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()


def line(p: subprocess.Popen) -> dict:
    return json.loads(p.stdout.readline())


@pytest.fixture(autouse=True)
def _no_residents():
    yield
    for pid in list(gpu.resident_engines()):
        gpu.unregister_resident(pid)


# --- protocol --------------------------------------------------------------------------------------------------------
def test_protocol_ready_generate_shutdown_writes_harness_style_run_json(tmp_path):
    p = spawn_raw(tmp_path)
    ready = line(p)
    assert ready["event"] == "ready" and ready["fixture"] is True and ready["ai_output"] is False
    wpid = ready["pid"]          # the worker interpreter (a venv python.exe may be a launcher with another pid)
    assert ready["engine"] == "stub" and gpu.pid_alive(wpid)
    assert (tmp_path / "gpu.lock").read_text().split(" ")[0] == str(wpid)      # "<pid> <name>" like the harness
    rpc(p, {"id": "1", "op": "generate", "params": {"name": "w1", "caption": "c", "duration": 2.5, "bpm": 100,
                                                    "seed": 11, "task": "text2music"}})
    r = line(p)
    assert r["id"] == "1" and r["ok"] is True
    rec = r["result"]
    for k in ("name", "utc", "args", "generate_s", "success", "files", "qc", "sha256", "time_costs", "import_s",
              "post_s", "warm", "worker_pid", "model_revision", "sm_probe", "request_index", "dit_load_s"):
        assert k in rec, k
    assert rec["fixture"] is True and rec["ai_output"] is False and rec["effective_model"] == "FIXTURE-STUB-NOT-AI"
    assert rec["warm"] is False and rec["request_index"] == 0
    on_disk = json.loads((tmp_path / "ev" / "w1" / "run.json").read_text())
    assert on_disk["args"]["seed"] == 11 and on_disk["worker_pid"] == wpid
    q = next(iter(rec["qc"].values()))
    assert q["frames"] == int(round(2.5 * q["sample_rate"])) and q["finite"]
    rpc(p, {"id": "2", "op": "generate", "params": {"name": "w2", "caption": "c", "duration": 2.0, "seed": 12}})
    r2 = line(p)
    assert r2["ok"] and r2["result"]["warm"] is True and r2["result"]["request_index"] == 1
    rpc(p, {"id": "3", "op": "shutdown"})
    assert line(p) == {"id": "3", "ok": True, "shutdown": True}
    assert line(p)["event"] == "exit"
    assert p.wait(timeout=30) == 0
    assert not (tmp_path / "gpu.lock").exists()
    assert not (tmp_path / "GPU_BENCHMARKS.csv").exists()      # the stub never writes a benchmark row


def test_one_request_at_a_time_second_is_refused_not_queued(tmp_path):
    p = spawn_raw(tmp_path)
    assert line(p)["event"] == "ready"
    rpc(p, {"id": "a", "op": "generate", "params": {"name": "slow", "caption": "c", "duration": 1.0,
                                                    "_stub": {"sleep_s": 1.5}}})
    time.sleep(0.3)
    rpc(p, {"id": "b", "op": "generate", "params": {"name": "second", "caption": "c", "duration": 1.0}})
    first = line(p)
    assert first["id"] == "b" and first["ok"] is False and first["code"] == "GPU_BUSY"
    assert line(p)["id"] == "a"
    assert not (tmp_path / "ev" / "second").exists()           # refused, never run later
    rpc(p, {"id": "z", "op": "shutdown"})
    p.wait(timeout=30)


@pytest.mark.parametrize("params,needle", [
    ({"name": "x", "caption": "c", "task": "bogus"}, "task"),
    ({"name": "x", "caption": "c", "duration": -3}, "duration"),
    ({"name": "x", "caption": "c", "duration": float("nan")}, "duration"),
    ({"name": "x", "caption": "c", "unknown_key": 1}, "unknown"),
    ({"name": "x", "caption": "c", "task": "repaint"}, "src"),
    ({"name": "x", "caption": "c", "repaint_mode": "wild"}, "repaint_mode"),
    ({"name": "x", "caption": "c", "repaint_strength": 2.0}, "repaint_strength"),
    ({"name": "../evil", "caption": "c"}, "name"),
    ({"name": "x", "caption": "c", "task": "cover", "src": "relative.wav"}, "src"),
    ({"name": "x", "caption": "c", "seed": "12"}, "seed"),
    ({"name": "x", "caption": "c", "timesignature": "5"}, "timesignature"),
])
def test_invalid_params_are_typed_and_worker_survives(tmp_path, params, needle):
    p = spawn_raw(tmp_path)
    assert line(p)["event"] == "ready"
    rpc(p, {"id": "bad", "op": "generate", "params": params})
    r = line(p)
    assert r["ok"] is False and r["code"] == "INVALID_INPUT" and needle in r["message"] and not r["worker_exiting"]
    rpc(p, {"id": "ok", "op": "generate", "params": {"name": "fine", "caption": "c", "duration": 1.0}})
    assert line(p)["ok"] is True
    rpc(p, {"id": "z", "op": "shutdown"})
    p.wait(timeout=30)


def test_real_engine_rejects_fixture_fault_injection_key():
    sys.path.insert(0, str(WORKER.parent))
    import importlib
    w = importlib.import_module("l23_worker")
    with pytest.raises(w.WorkerError) as ei:
        w.validate({"name": "x", "caption": "c", "_stub": {"crash": "exit"}}, "acestep-v15-turbo", "", stub=False)
    assert ei.value.code == "INVALID_INPUT"
    with pytest.raises(w.WorkerError) as ei:
        w.validate({"name": "x", "caption": "c", "dit": "acestep-v15-xl-turbo"}, "acestep-v15-turbo", "", stub=False)
    assert ei.value.code == "MODEL_SWITCH_REQUIRED"
    full = w.validate({"name": "x", "caption": "c"}, "acestep-v15-turbo", "", stub=False)
    assert set(full) == set(w.DEFAULTS) and full["seed"] == 12345 and full["repaint_mode"] == "balanced"


# --- lock --------------------------------------------------------------------------------------------------------------
def test_worker_refuses_when_lock_is_held(tmp_path):
    (tmp_path / "gpu.lock").write_text(f"{os.getpid()} other_job")
    p = spawn_raw(tmp_path)
    m = line(p)
    assert m["event"] == "fatal" and m["code"] == "GPU_BUSY"
    assert p.wait(timeout=30) == 3
    assert (tmp_path / "gpu.lock").read_text() == f"{os.getpid()} other_job"   # never steals or removes it


def test_adapter_gpu_busy_before_spawning_when_lock_held(tmp_path):
    (tmp_path / "gpu.lock").write_text(f"{os.getpid()} other_job")
    ad = stub_adapter(tmp_path)
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "r1"))
    assert ei.value.code == ErrorCode.GPU_BUSY and ad.starts == 0 and ad.failed is None


def test_lock_held_for_worker_lifetime_blocks_gate_and_harness(tmp_path):
    lock = tmp_path / "gpu.lock"
    with stub_adapter(tmp_path) as ad:
        ad.generate(req(tmp_path, "r1"))
        pid = ad.pid
        assert gpu.read_lock(lock)[0] == pid and pid in gpu.resident_engines()
        time.sleep(0.2)
        assert gpu.read_lock(lock)[0] == pid                    # still held between requests (worker lifetime)
        with pytest.raises(L23Error) as ei:
            gpu.GpuGate(lock).acquire("vid_vlm")
        assert ei.value.code == ErrorCode.GPU_BUSY
        with pytest.raises(L23Error) as ei:
            gen.HarnessAdapter(lock_path=lock)._busy_check()
        assert ei.value.code == ErrorCode.GPU_BUSY
        p2 = spawn_raw(tmp_path)                                 # a second worker cannot start
        assert line(p2)["code"] == "GPU_BUSY"
        p2.wait(timeout=30)
        ad.generate(req(tmp_path, "r2"))
        assert ad.pid == pid                                     # same resident worker served both
    assert not lock.exists() and pid not in gpu.resident_engines()
    gpu.GpuGate(lock).acquire("vid_vlm")                        # free again after the job
    gpu.GpuGate(lock).release()


# --- failures: no silent fallback --------------------------------------------------------------------------------------
def test_crash_mid_request_is_typed_releases_lock_and_never_falls_back(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(gen.HarnessAdapter, "generate", lambda self, r: called.append(r))
    ad = stub_adapter(tmp_path)
    ad.generate(req(tmp_path, "ok1"))
    pid = ad.pid
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "boom"), _fixture_fault={"_stub": {"crash": "exit"}})
    assert ei.value.code == ErrorCode.ENGINE_CRASH
    assert not (tmp_path / "gpu.lock").exists()                 # the dead worker's lock was removed
    assert not gpu.pid_alive(pid) and pid not in gpu.resident_engines()
    with pytest.raises(L23Error) as ei:                         # FAILED until an explicit restart
        ad.generate(req(tmp_path, "after"))
    assert ei.value.code == ErrorCode.ENGINE_CRASH and "explicit restart" in ei.value.message
    assert ad.starts == 1 and called == []                      # no new worker, no harness subprocess
    ad.restart("test: operator restart")
    res = ad.generate(req(tmp_path, "after2"))
    assert res.audio_path.exists() and ad.starts == 2
    kinds = [e["event"] for e in ad.events]
    assert "abort" in kinds and "explicit_restart" in kinds
    ad.close()


def test_engine_exception_is_fatal_crash_and_lock_released(tmp_path):
    ad = stub_adapter(tmp_path)
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "raise"), _fixture_fault={"_stub": {"crash": "raise"}})
    assert ei.value.code == ErrorCode.ENGINE_CRASH and ad.failed == "ENGINE_CRASH"
    assert not (tmp_path / "gpu.lock").exists() and not ad.alive()
    rec = json.loads((tmp_path / "ev" / "raise" / "run.json").read_text())
    assert rec["success"] is False and "RuntimeError" in rec["error"]


def test_explicit_retry_is_logged_and_visible(tmp_path):
    ad = stub_adapter(tmp_path, restart_on_crash=1)
    res = ad.generate(req(tmp_path, "retry"), _fixture_fault={"_stub": {"crash": "exit"}})
    assert res.engine_info["worker_retry"] == {"after": ["ENGINE_CRASH"], "count": 1}
    assert res.engine_info["worker_restart_reason"] == "retry_after_crash"
    assert any(e["event"] == "explicit_retry" for e in ad.events) and ad.starts == 2
    ad.close()


def test_timeout_kills_the_process_tree_and_releases_lock(tmp_path):
    ad = stub_adapter(tmp_path, timeout_s=2.0)
    pidfile = tmp_path / "child.pid"
    t0 = time.monotonic()
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "hang"), _fixture_fault={"_stub": {"sleep_s": 60, "child_sleep_s": 60,
                                                                     "child_pid_file": str(pidfile)}})
    assert ei.value.code == ErrorCode.ENGINE_TIMEOUT and time.monotonic() - t0 < 40
    child = int(pidfile.read_text())
    for _ in range(50):
        if not gpu.pid_alive(child):
            break
        time.sleep(0.1)
    assert not gpu.pid_alive(child)                              # grandchild killed with the tree
    assert not (tmp_path / "gpu.lock").exists() and ad.failed == "ENGINE_TIMEOUT"


def test_concurrent_generate_on_one_adapter_is_gpu_busy(tmp_path):
    ad = stub_adapter(tmp_path)
    out = {}

    def slow():
        out["a"] = ad.generate(req(tmp_path, "slow"), _fixture_fault={"_stub": {"sleep_s": 2.0}})
    t = threading.Thread(target=slow)
    t.start()
    time.sleep(1.0)
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "second"))
    assert ei.value.code == ErrorCode.GPU_BUSY
    t.join(30)
    assert out["a"].audio_path.exists()
    ad.close()


# --- params / model switch / lifetime -----------------------------------------------------------------------------------
def test_per_request_params_and_seed_fully_reset(tmp_path):
    with stub_adapter(tmp_path) as ad:
        a = ad.generate(req(tmp_path, "sa", seed=101))
        b = ad.generate(req(tmp_path, "sb", seed=202, bpm=90, duration=3.0))
        c = ad.generate(req(tmp_path, "sc", seed=101))
        src = a.audio_path
        r = ad.generate(req(tmp_path, "rp", task="repaint", src_audio=src, repaint_start=0.5, repaint_end=1.5,
                            repaint_mode="conservative", repaint_strength=0.3, chunk_mask_mode="explicit"))
        d = ad.generate(req(tmp_path, "sd", seed=303))
    ra = json.loads((tmp_path / "ev" / "rp" / "run.json").read_text())["args"]
    assert ra["repaint_mode"] == "conservative" and ra["repaint_strength"] == 0.3 and ra["chunk_mask_mode"] == "explicit"
    rd = json.loads((tmp_path / "ev" / "sd" / "run.json").read_text())["args"]
    assert rd["task"] == "text2music" and rd["src"] == "" and rd["repaint_mode"] == "balanced"   # reset to defaults
    assert rd["repaint_strength"] == 0.5 and rd["seed"] == 303
    assert json.loads((tmp_path / "ev" / "sb" / "run.json").read_text())["args"]["bpm"] == 90
    assert json.loads((tmp_path / "ev" / "sc" / "run.json").read_text())["args"]["bpm"] == 120
    sha = [next(iter(x.engine_info["sha256"].values())) for x in (a, b, c)]
    assert sha[0] == sha[2] != sha[1]           # stub output depends only on this request's params
    assert sf.info(str(b.audio_path)).duration == pytest.approx(3.0, abs=1e-3)
    assert a.effective_model == "FIXTURE-STUB-NOT-AI" and a.engine_info["fixture"] is True
    assert [x.engine_info["warm"] for x in (a, b, c, r, d)] == [False, True, True, True, True]


def test_model_switch_is_a_logged_worker_restart(tmp_path):
    with stub_adapter(tmp_path) as ad:
        ad.generate(req(tmp_path, "t1"))
        p1 = ad.pid
        res = ad.generate(req(tmp_path, "x1", dit="acestep-v15-xl-turbo"))
        assert ad.pid != p1 and not gpu.pid_alive(p1)
        assert res.engine_info["worker_restart_reason"] == "model_switch"
        assert any(e["event"] == "model_switch" and e["to_dit"] == "acestep-v15-xl-turbo" for e in ad.events)
        assert json.loads((tmp_path / "ev" / "x1" / "run.json").read_text())["args"]["dit"] == "acestep-v15-xl-turbo"


def test_adapter_job_scope_ends_worker_and_idle_exit(tmp_path):
    ad = stub_adapter(tmp_path)
    with gen.adapter_job(ad):
        ad.generate(req(tmp_path, "j1"))
        pid = ad.pid
    assert not gpu.pid_alive(pid) and not (tmp_path / "gpu.lock").exists() and ad.pid is None
    ad2 = stub_adapter(tmp_path, idle_exit_s=1.0)
    ad2.generate(req(tmp_path, "j2"))
    pid2 = ad2.pid
    for _ in range(100):
        if not gpu.pid_alive(pid2):
            break
        time.sleep(0.1)
    assert not gpu.pid_alive(pid2) and not (tmp_path / "gpu.lock").exists()   # idle exit releases the lock itself
    res = ad2.generate(req(tmp_path, "j3"))                                    # a new worker, logged
    assert res.engine_info["worker_restart_reason"] in ("worker_exited", "worker_exited_race")
    ad2.close()


def test_default_adapter_is_explicit(monkeypatch):
    monkeypatch.delenv("L23_ENGINE_ADAPTER", raising=False)
    assert isinstance(gen.default_adapter(), gen.HarnessAdapter)
    monkeypatch.setenv("L23_ENGINE_ADAPTER", "worker")
    assert isinstance(gen.default_adapter(), gen.WorkerAdapter)
    monkeypatch.setenv("L23_ENGINE_ADAPTER", "fastest")
    with pytest.raises(L23Error) as ei:
        gen.default_adapter()
    assert ei.value.code == ErrorCode.INVALID_INPUT


def test_stub_worker_is_never_real_and_invalid_request_maps_to_invalid_input(tmp_path):
    ad = stub_adapter(tmp_path)
    assert ad.is_real is False and "not AI" in ad.label
    assert gen.WorkerAdapter(engine="ace").is_real is True
    with pytest.raises(L23Error) as ei:
        ad.generate(req(tmp_path, "bad", task="lego"))      # lego needs src audio
    assert ei.value.code == ErrorCode.INVALID_INPUT and ad.failed is None and ad.alive()
    ad.close()
    with pytest.raises(L23Error):
        gen.WorkerAdapter(engine="gpu2")
