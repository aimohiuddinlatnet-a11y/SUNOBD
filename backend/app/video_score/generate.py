"""Generation job for the Cinematic Score Studio (docs/VID_ARCHITECTURE.md sections 4, 6, 8, 12).

`run_generation` / `regenerate_cue` turn a project's current cue sheet into takes through an injectable adapter:

  HarnessAdapter  the real path: shells to scripts/l23_generate.py with the ACE-Step venv python (arg array, no shell,
                  timeout, process tree killed on timeout). The harness takes the one-GPU-job lock file
                  (qa/evidence/5090/gpu.lock) itself, atomically, so this adapter does NOT hold the same file: it
                  pre-checks the lock and the residency probe (GPU_BUSY before spawning) and maps a lock collision
                  reported by the harness to GPU_BUSY. Output evidence stays under qa/evidence/5090/audio/<name>/.
  WorkerAdapter   opt-in real path (L23_ENGINE_ADAPTER=worker or an explicit instance): ONE persistent
                  scripts/l23_worker.py process per job keeps the DiT loaded (JSON lines over stdin/stdout), holds
                  gpu.lock for its life, exits at job end (`adapter_job`). Crash/timeout -> typed error, no fallback
                  to the harness. docs/VID_WORKER.md.
  StubAdapter     tests only. Writes a synthetic click track, sets ace_model "FIXTURE-STUB-NOT-AI", flags the take
                  params {"fixture": True, "ai_output": False}. A stub take is NEVER counted as AI output: the report
                  counts `ai_output_takes` only for adapters with is_real = True.

Gates (re-checked at use time, right before every engine call): the video's rights attestation for purpose
"generation" (RIGHTS_REQUIRED, no engine call and no take on failure). The only audio ever passed to the engine as
source is a take generated in THIS project (cover tail / repaint source); there is no code path that sends the
video's own audio to a generator. A process-wide lock serialises generation jobs (max one at a time).

Failures of the engine (ENGINE_CRASH, ENGINE_TIMEOUT, QC_FAILED, ...) mark the cue gen_status "failed" in a new
revision and stop the job with a typed code; the project stays editable. GPU_BUSY, MODEL_MISSING, RIGHTS_REQUIRED and
CANCELED are raised/returned without touching cue status.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from ..l23.errors import ErrorCode, L23Error
from . import gpu, revisions, rights, store
from .cuesheet import validate_cuesheet
from .models import Cue, CueSheet, ProjectSettings, Take
from .planner import (DEFAULT_MODEL, DEFAULT_MAX_SEGMENT_S, Capabilities, ScorePlan, SegmentPlan, plan_regeneration,
                      plan_score)

ROOT = Path(__file__).resolve().parents[4]
HARNESS = ROOT / "scripts" / "l23_generate.py"
ACE_DIR = ROOT / "source" / "external" / "ACE-Step-1.5"
ACE_PYTHON = ACE_DIR / ".venv" / "Scripts" / "python.exe"
STUB_MODEL = "FIXTURE-STUB-NOT-AI"
DURATION_WARN_S = 0.5
# These errors are about the environment or the request, not a failed engine run: the cue status is left alone.
_PASS_THROUGH = {ErrorCode.GPU_BUSY, ErrorCode.MODEL_MISSING, ErrorCode.RIGHTS_REQUIRED,
                 ErrorCode.MODEL_LICENSE_BLOCKED, ErrorCode.INVALID_INPUT, ErrorCode.UNSUPPORTED_TASK}

_JOB_LOCK = threading.Lock()
_stats_lock = threading.Lock()
_running = 0
_peak = 0


def concurrency_stats(reset: bool = False) -> dict:
    """Peak number of simultaneously running generation jobs in this process (must stay 1)."""
    global _peak
    with _stats_lock:
        out = {"running": _running, "peak": _peak}
        if reset:
            _peak = 0
        return out


# --- adapters --------------------------------------------------------------------------------------------------
@dataclass
class AdapterRequest:
    name: str                       # safe job name, also the harness evidence folder name
    task: str
    dit: str
    caption: str
    lyrics: str
    instrumental: bool
    bpm: Optional[int]
    keyscale: str
    duration: float
    seed: int
    steps: int
    guidance: float
    out_dir: Path
    src_audio: Optional[Path] = None
    cover_strength: float = 1.0
    repaint_start: float = 0.0
    repaint_end: float = -1.0
    timesignature: str = ""         # WP-19: "" = engine auto (harness flag omitted, behaviour unchanged)
    chunk_mask_mode: str = ""       # WP-19 repaint: "explicit" = hard mask from the window ("" = harness default)
    repaint_mode: str = ""          # WP-25B repaint: conservative|balanced|aggressive ("" = harness default, flag omitted)
    repaint_strength: Optional[float] = None   # WP-25B repaint: 0..1 (None = harness default, flag omitted)


@dataclass
class AdapterResult:
    audio_path: Path
    effective_model: str
    effective_task: str
    seed: int
    engine_info: dict = field(default_factory=dict)


class GenerationAdapter(Protocol):
    is_real: bool
    label: str

    def generate(self, req: AdapterRequest) -> AdapterResult: ...


def safe_name(*parts: str) -> str:
    s = "_".join("".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(p)) for p in parts)
    return s[:80] or "job"


class HarnessAdapter:
    """Real ACE-Step run through scripts/l23_generate.py (separate process; process exit frees VRAM)."""
    is_real = True
    label = "ace-step-harness"

    def __init__(self, python_exe: Optional[Path | str] = None, harness: Optional[Path | str] = None,
                 timeout_s: float = 1800.0, lock_path: Optional[Path | str] = None):
        self.python_exe = Path(python_exe) if python_exe else ACE_PYTHON
        self.harness = Path(harness) if harness else HARNESS
        self.timeout_s = timeout_s
        self.lock_path = Path(lock_path) if lock_path else gpu.DEFAULT_LOCK

    def _busy_check(self) -> None:
        pid, holder = gpu.read_lock(self.lock_path) if self.lock_path.exists() else (0, "")
        if pid and gpu.pid_alive(pid):
            raise L23Error(ErrorCode.GPU_BUSY, f"GPU lock held by pid {pid} ({holder or 'unknown'})")
        if gpu.gpu_resident():
            raise L23Error(ErrorCode.GPU_BUSY, "an engine is resident on the GPU; unload it first")

    def build_command(self, req: AdapterRequest) -> list[str]:
        cmd = [str(self.python_exe), str(self.harness), f"--name={req.name}", f"--caption={req.caption}",
               f"--duration={req.duration}", f"--dit={req.dit}", f"--steps={req.steps}",
               f"--guidance={req.guidance}", f"--seed={req.seed}", f"--task={req.task}", "--format=wav"]
        if req.instrumental:
            cmd.append("--instrumental")
        else:
            cmd.append(f"--lyrics={req.lyrics}")
        if req.bpm:
            cmd.append(f"--bpm={int(req.bpm)}")
        if req.keyscale:
            cmd.append(f"--keyscale={req.keyscale}")
        if req.src_audio is not None:
            cmd += [f"--src={req.src_audio}"]
        if req.task == "cover":
            cmd.append(f"--cover-strength={req.cover_strength}")
        if req.task == "repaint":
            cmd += [f"--repaint-start={req.repaint_start}", f"--repaint-end={req.repaint_end}"]
            if req.chunk_mask_mode in ("auto", "explicit"):
                cmd.append(f"--chunk-mask-mode={req.chunk_mask_mode}")
            if req.repaint_mode in ("conservative", "balanced", "aggressive"):
                cmd.append(f"--repaint-mode={req.repaint_mode}")
            if req.repaint_strength is not None and 0.0 <= float(req.repaint_strength) <= 1.0:
                cmd.append(f"--repaint-strength={float(req.repaint_strength):g}")
        if req.timesignature in ("2", "3", "4", "6"):
            cmd.append(f"--timesignature={req.timesignature}")
        return cmd

    def generate(self, req: AdapterRequest) -> AdapterResult:
        if not self.python_exe.exists() or not self.harness.exists():
            raise L23Error(ErrorCode.MODEL_MISSING, "ACE-Step environment or harness script not found")
        if not (ACE_DIR / "checkpoints" / req.dit).is_dir():
            raise L23Error(ErrorCode.MODEL_MISSING, f"DiT checkpoint {req.dit} is not installed")
        self._busy_check()
        proc = subprocess.Popen(self.build_command(req), cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        try:
            out, err = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.communicate()
            raise L23Error(ErrorCode.ENGINE_TIMEOUT, "ACE-Step run timed out") from None
        if proc.returncode != 0:
            if "GPU lock held" in (err or "") + (out or ""):
                raise L23Error(ErrorCode.GPU_BUSY, "GPU lock is held by another job")
            raise L23Error(ErrorCode.ENGINE_CRASH, f"ACE-Step harness exited with code {proc.returncode}")
        run_json = ROOT / "qa" / "evidence" / "5090" / "audio" / req.name / "run.json"
        try:
            rec = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise L23Error(ErrorCode.ENGINE_CRASH, "harness wrote no readable run.json") from None
        files = [Path(f) for f in rec.get("files", []) if f]
        if not rec.get("success") or not files or not files[0].exists():
            raise L23Error(ErrorCode.ENGINE_CRASH, "ACE-Step reported no audio")
        req.out_dir.mkdir(parents=True, exist_ok=True)
        dest = req.out_dir / f"{req.name}{files[0].suffix or '.wav'}"
        shutil.copy2(files[0], dest)
        info = {k: rec.get(k) for k in ("torch", "cuda", "device", "generate_s", "dit_load_s", "nvsmi_peak_vram_mib",
                                        "torch_peak_alloc_mib", "peak_host_rss_mib", "sha256", "utc")}
        info["evidence"] = f"qa/evidence/5090/audio/{req.name}/run.json"
        return AdapterResult(dest, str((rec.get("args") or {}).get("dit", req.dit)), req.task,
                             int((rec.get("args") or {}).get("seed", req.seed)), info)


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        else:
            proc.kill()
    except Exception:  # noqa: BLE001
        proc.kill()


WORKER = ROOT / "scripts" / "l23_worker.py"
WORKER_LOG_DIR = ROOT / "qa" / "evidence" / "5090" / "vid" / "worker_logs"
_WORKER_CODES = {c.value: c for c in (ErrorCode.GPU_BUSY, ErrorCode.INVALID_INPUT, ErrorCode.MODEL_MISSING,
                                      ErrorCode.ENGINE_CRASH, ErrorCode.ENGINE_TIMEOUT)}


class WorkerAdapter:
    """Real ACE-Step through ONE persistent worker process (scripts/l23_worker.py, docs/VID_WORKER.md).

    The worker loads the DiT once and serves requests over stdin/stdout JSON lines (no socket), one at a time. It holds
    qa/evidence/5090/gpu.lock for its whole life, so no other heavy GPU job can start meanwhile; the worker pid is also
    registered as resident in the GPU gate from spawn on. Lifetime = one job: call close() (or use `adapter_job`) at
    the end of the job; the worker then exits and frees VRAM. It also exits on its own after `idle_exit_s`.

    Failure policy (NO silent fallback): a crash / EOF / timeout raises ENGINE_CRASH / ENGINE_TIMEOUT after killing the
    process tree and removing the dead worker's lock; the adapter is then FAILED and every further generate() raises
    ENGINE_CRASH until restart() is called explicitly. `restart_on_crash=N` (default 0) allows N explicit retries of a
    crashed request in a NEW worker; each one is a logged event and is reported in engine_info["worker_retry"]. There is
    no code path to the subprocess HarnessAdapter. A model switch (turbo <-> XL) is a worker restart, logged in
    `events` and reported in engine_info["worker_restart_reason"].

    engine="stub" runs the worker's FIXTURE engine (FIXTURE-STUB-NOT-AI): is_real False, never counted as AI."""

    def __init__(self, python_exe: Optional[Path | str] = None, worker: Optional[Path | str] = None,
                 timeout_s: float = 1800.0, start_timeout_s: float = 600.0, lock_path: Optional[Path | str] = None,
                 evidence_root: Optional[Path | str] = None, log_dir: Optional[Path | str] = None,
                 engine: str = "ace", lm: str = "", idle_exit_s: float = 900.0, restart_on_crash: int = 0,
                 bench: Optional[str] = None, hash_weights: bool = False, session: str = "vid_worker"):
        if engine not in ("ace", "stub"):
            raise L23Error(ErrorCode.INVALID_INPUT, "worker engine must be ace or stub")
        self.engine = engine
        self.is_real = engine == "ace"
        self.label = "ace-step-worker" if self.is_real else "FIXTURE-STUB worker (not AI)"
        self.python_exe = Path(python_exe) if python_exe else ACE_PYTHON
        self.worker = Path(worker) if worker else WORKER
        self.timeout_s, self.start_timeout_s = float(timeout_s), float(start_timeout_s)
        self.lock_path = Path(lock_path) if lock_path else gpu.DEFAULT_LOCK
        self.evidence_root = Path(evidence_root) if evidence_root else ROOT / "qa" / "evidence" / "5090" / "audio"
        self.log_dir = Path(log_dir) if log_dir else WORKER_LOG_DIR
        self.lm, self.idle_exit_s, self.restart_on_crash = lm, float(idle_exit_s), int(restart_on_crash)
        self.bench, self.hash_weights = bench, hash_weights
        self.session = "".join(c for c in session if c.isalnum() or c in "-_")[:40] or "vid_worker"
        self.events: list[dict] = []          # start / ready / model_switch / crash / timeout / retry / exit (user-visible)
        self.starts = 0
        self.ready: Optional[dict] = None
        self.failed: Optional[str] = None     # error code that left the adapter unusable until restart()
        self._proc: Optional[subprocess.Popen] = None
        self._wpid: Optional[int] = None      # the worker's own pid (a venv python.exe launcher spawns a child)
        self._lines: Optional[Any] = None
        self._dit: Optional[str] = None
        self._log = None
        self._call = threading.Lock()
        self._seq = 0
        self._pending_restart_reason: Optional[str] = None

    # -- lifecycle ------------------------------------------------------------------------------------------------
    def _event(self, kind: str, **kw) -> None:
        ev = {"event": kind, "utc": store.now_iso(), **kw}
        self.events.append(ev)
        if self._log is not None:
            try:
                self._log.write(("[adapter] " + json.dumps(ev, default=str) + "\n").encode("utf-8"))
                self._log.flush()
            except (OSError, ValueError):
                pass

    @property
    def pid(self) -> Optional[int]:
        """pid of the worker interpreter (holder of gpu.lock); the spawned launcher pid until it reports ready."""
        if self._proc is None:
            return None
        return self._wpid or self._proc.pid

    def alive(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            return False
        return not self._wpid or self._wpid == self._proc.pid or gpu.pid_alive(self._wpid)

    def _busy_check(self) -> None:
        pid, holder = gpu.read_lock(self.lock_path) if self.lock_path.exists() else (0, "")
        if pid and gpu.pid_alive(pid):
            raise L23Error(ErrorCode.GPU_BUSY, f"GPU lock held by pid {pid} ({holder or 'unknown'})")
        if gpu.gpu_resident():
            raise L23Error(ErrorCode.GPU_BUSY, "an engine is resident on the GPU; unload it first")

    def _start(self, dit: str) -> None:
        if not self.python_exe.exists() or not self.worker.exists():
            raise L23Error(ErrorCode.MODEL_MISSING, "ACE-Step environment or worker script not found")
        if self.is_real and not (ACE_DIR / "checkpoints" / dit).is_dir():
            raise L23Error(ErrorCode.MODEL_MISSING, f"DiT checkpoint {dit} is not installed")
        self._busy_check()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_root.mkdir(parents=True, exist_ok=True)
        self.starts += 1
        log_path = self.log_dir / f"{self.session}_{time.strftime('%Y%m%dT%H%M%S')}_{self.starts}.log"
        self._log = open(log_path, "ab")
        cmd = [str(self.python_exe), str(self.worker), f"--dit={dit}", f"--engine={self.engine}",
               f"--lock={self.lock_path}", f"--evidence-root={self.evidence_root}", f"--name={self.session}",
               f"--idle-exit-s={self.idle_exit_s:g}"]
        if self.lm:
            cmd.append(f"--lm={self.lm}")
        if self.bench is not None or not self.is_real:
            cmd.append(f"--bench={self.bench or ''}")
        if self.hash_weights:
            cmd.append("--hash-weights")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._log, creationflags=flags)
        gpu.register_resident(self._proc.pid, f"ace-worker {dit}")
        self._lines = _LineReader(self._proc.stdout)
        self._event("start", pid=self._proc.pid, dit=dit, lm=self.lm or None, log=str(log_path),
                    reason=self._pending_restart_reason or "first_request")
        msg = self._lines.get(self.start_timeout_s)
        if msg is _TIMEOUT:
            self._abort("ENGINE_TIMEOUT", "worker did not become ready in time")
            raise L23Error(ErrorCode.ENGINE_TIMEOUT, "ACE-Step worker did not become ready in time")
        if msg is None or not isinstance(msg, dict) or msg.get("event") != "ready":
            code = (msg or {}).get("code") if isinstance(msg, dict) else None
            text = (msg or {}).get("message", "worker exited during start-up") if isinstance(msg, dict) else \
                "worker exited during start-up"
            self._abort(code or "ENGINE_CRASH", text, mark_failed=code not in ("GPU_BUSY", "MODEL_MISSING"))
            raise L23Error(_WORKER_CODES.get(code or "", ErrorCode.ENGINE_CRASH), f"ACE-Step worker: {text}")
        self.ready, self._dit = msg, dit
        try:
            self._wpid = int(msg.get("pid") or 0) or None
        except (TypeError, ValueError):
            self._wpid = None
        if self._wpid and self._wpid != self._proc.pid:
            gpu.register_resident(self._wpid, f"ace-worker {dit}")
        self._event("ready", pid=msg.get("pid"), import_s=msg.get("import_s"), dit_load_s=msg.get("dit_load_s"),
                    sm_probe=msg.get("sm_probe"))

    def _cleanup_lock(self, pids: tuple) -> None:
        """Remove the lock if a dead worker left it (hard kill / crash skips the worker's own release)."""
        lp, _ = gpu.read_lock(self.lock_path) if self.lock_path.exists() else (0, "")
        if lp and lp in pids:
            for _ in range(50):              # the interpreter may outlive its launcher by a moment
                if not gpu.pid_alive(lp):
                    break
                time.sleep(0.1)
        if lp and lp in pids and not gpu.pid_alive(lp):
            pid = lp
            try:
                self.lock_path.unlink()
                self._event("stale_lock_removed", pid=pid)
            except OSError:
                pass

    def _reap(self, kill: bool) -> None:
        proc, self._proc = self._proc, None
        wpid, self._wpid = self._wpid, None
        if proc is None:
            return
        if kill and proc.poll() is None:
            _kill_tree(proc)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait(timeout=30)
        for s in (proc.stdin, proc.stdout):
            try:
                if s:
                    s.close()
            except OSError:
                pass
        pids = tuple(p for p in (proc.pid, wpid) if p)
        if wpid and wpid != proc.pid and gpu.pid_alive(wpid):    # launcher gone but interpreter alive: kill it too
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(wpid)], capture_output=True, timeout=15) \
                    if os.name == "nt" else os.kill(wpid, 9)
            except Exception:  # noqa: BLE001
                pass
        for p in pids:
            gpu.unregister_resident(p)
        self._cleanup_lock(pids)
        self._event("exit", pid=wpid or proc.pid, launcher_pid=proc.pid, returncode=proc.returncode, killed=kill)
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        self._dit = None

    def _abort(self, code: str, message: str, mark_failed: bool = True) -> None:
        self._event("abort", code=code, message=message[:300], pid=self.pid)
        self._reap(kill=True)
        if mark_failed:
            self.failed = code

    def close(self) -> None:
        """End of job: ask the worker to shut down (frees VRAM, releases the lock); kill the tree if it does not."""
        with self._call:
            if self._proc is None:
                return
            if self.alive():
                try:
                    self._send({"id": "shutdown", "op": "shutdown"})
                    deadline = time.monotonic() + 60
                    while self.alive() and time.monotonic() < deadline:
                        m = self._lines.get(max(0.1, deadline - time.monotonic())) if self._lines else None
                        if m is None or m is _TIMEOUT:
                            break
                    self._proc.wait(timeout=max(0.1, deadline - time.monotonic()))
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            self._reap(kill=self.alive())

    def restart(self, reason: str) -> None:
        """Explicit, logged restart (the only way out of the FAILED state)."""
        with self._call:
            self._event("explicit_restart", reason=str(reason)[:200], previous_failure=self.failed)
            self._reap(kill=True)
            self.failed = None

    def __enter__(self) -> "WorkerAdapter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- requests ---------------------------------------------------------------------------------------------------
    def _send(self, obj: dict) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    @staticmethod
    def params_of(req: AdapterRequest) -> dict:
        """AdapterRequest -> worker params; omitted repaint options keep the harness defaults (like build_command)."""
        p: dict = {"name": req.name, "caption": req.caption, "duration": float(req.duration), "dit": req.dit,
                   "steps": int(req.steps), "guidance": float(req.guidance), "seed": int(req.seed), "task": req.task,
                   "format": "wav", "instrumental": bool(req.instrumental)}
        if not req.instrumental:
            p["lyrics"] = req.lyrics
        if req.bpm:
            p["bpm"] = int(req.bpm)
        if req.keyscale:
            p["keyscale"] = req.keyscale
        if req.src_audio is not None:
            p["src"] = str(Path(req.src_audio).resolve())
        if req.task == "cover":
            p["cover_strength"] = float(req.cover_strength)
        if req.task == "repaint":
            p["repaint_start"], p["repaint_end"] = float(req.repaint_start), float(req.repaint_end)
            if req.chunk_mask_mode in ("auto", "explicit"):
                p["chunk_mask_mode"] = req.chunk_mask_mode
            if req.repaint_mode in ("conservative", "balanced", "aggressive"):
                p["repaint_mode"] = req.repaint_mode
            if req.repaint_strength is not None and 0.0 <= float(req.repaint_strength) <= 1.0:
                p["repaint_strength"] = float(req.repaint_strength)
        if req.timesignature in ("2", "3", "4", "6"):
            p["timesignature"] = req.timesignature
        return p

    def _roundtrip(self, req: AdapterRequest, extra: Optional[dict]) -> dict:
        """One request on the live worker. Returns the worker's run.json record or raises typed L23Error."""
        self._seq += 1
        rid = f"r{self._seq}"
        params = self.params_of(req)
        if extra:
            params.update(extra)
        try:
            self._send({"id": rid, "op": "generate", "params": params})
        except (OSError, ValueError):
            self._abort("ENGINE_CRASH", "worker stdin closed")
            raise L23Error(ErrorCode.ENGINE_CRASH, "ACE-Step worker is gone (stdin closed)") from None
        deadline = time.monotonic() + self.timeout_s
        idle_exit = False
        while True:
            msg = self._lines.get(max(0.0, deadline - time.monotonic()))
            if isinstance(msg, dict) and msg.get("event") == "exit" and msg.get("reason") == "idle":
                idle_exit = True      # the worker idled out before taking this request: it never ran
                continue
            if msg is None and idle_exit:
                self._event("idle_exit_race", request=req.name)
                self._reap(kill=False)
                raise _IdleExitRace()
            if msg is _TIMEOUT:
                self._abort("ENGINE_TIMEOUT", f"request {rid} exceeded {self.timeout_s:g} s")
                raise L23Error(ErrorCode.ENGINE_TIMEOUT, "ACE-Step worker run timed out")
            if msg is None:
                rc = self._proc.poll() if self._proc else None
                self._abort("ENGINE_CRASH", f"worker exited during request {rid} (code {rc})")
                raise L23Error(ErrorCode.ENGINE_CRASH, f"ACE-Step worker exited during the request (code {rc})")
            if not isinstance(msg, dict) or msg.get("id") != rid:
                continue        # events / stale answers
            break
        if msg.get("ok"):
            return msg["result"]
        code = str(msg.get("code") or "ENGINE_CRASH")
        text = str(msg.get("message") or "")[:300]
        if msg.get("worker_exiting"):
            self._abort(code, text)
        if code == "MODEL_SWITCH_REQUIRED":    # the adapter restarts before sending; reaching this is a bug
            raise L23Error(ErrorCode.ENGINE_CRASH, f"worker model mismatch: {text}")
        raise L23Error(_WORKER_CODES.get(code, ErrorCode.ENGINE_CRASH), f"ACE-Step worker: {text}")

    def generate(self, req: AdapterRequest, _fixture_fault: Optional[dict] = None) -> AdapterResult:
        if not self._call.acquire(blocking=False):
            raise L23Error(ErrorCode.GPU_BUSY, "the engine worker is running another request; one GPU job at a time")
        try:
            if self.failed:
                raise L23Error(ErrorCode.ENGINE_CRASH, f"the engine worker failed earlier ({self.failed}); an "
                                                       "explicit restart is required (no silent fallback)")
            restart_reason = None
            if self.alive() and self._dit != req.dit:
                restart_reason = "model_switch"
                self._event("model_switch", from_dit=self._dit, to_dit=req.dit)
                self._reap(kill=not self._shutdown_quiet())
            elif self._proc is not None and not self.alive():
                restart_reason = "worker_exited"      # idle exit: a new worker, logged
                self._event("worker_gone", returncode=self._proc.returncode)
                self._reap(kill=False)
            retried: list[str] = []
            while True:
                if not self.alive():
                    self._pending_restart_reason = restart_reason
                    try:
                        self._start(req.dit)
                    finally:
                        self._pending_restart_reason = None
                try:
                    rec = self._roundtrip(req, _fixture_fault if self.engine == "stub" and not retried else None)
                    break
                except _IdleExitRace:
                    if restart_reason == "worker_exited_race":
                        raise L23Error(ErrorCode.ENGINE_CRASH, "the engine worker exited twice before a request")
                    restart_reason = "worker_exited_race"
                    continue
                except L23Error as e:
                    if e.code == ErrorCode.ENGINE_CRASH and self.failed and len(retried) < self.restart_on_crash:
                        retried.append(e.code.value)
                        self._event("explicit_retry", code=e.code.value, attempt=len(retried), request=req.name)
                        self.failed = None
                        restart_reason = "retry_after_crash"
                        continue
                    raise
            return self._result(req, rec, restart_reason, retried)
        finally:
            self._call.release()

    def _shutdown_quiet(self) -> bool:
        try:
            self._send({"id": "switch", "op": "shutdown"})
            self._proc.wait(timeout=60)
            return True
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return False

    def _result(self, req: AdapterRequest, rec: dict, restart_reason: Optional[str], retried: list) -> AdapterResult:
        files = [Path(f) for f in rec.get("files", []) if f]
        if not rec.get("success") or not files or not files[0].exists():
            raise L23Error(ErrorCode.ENGINE_CRASH, "ACE-Step worker reported no audio")
        req.out_dir.mkdir(parents=True, exist_ok=True)
        dest = req.out_dir / f"{req.name}{files[0].suffix or '.wav'}"
        shutil.copy2(files[0], dest)
        info = {k: rec.get(k) for k in ("torch", "cuda", "device", "generate_s", "dit_load_s", "nvsmi_peak_vram_mib",
                                        "torch_peak_alloc_mib", "peak_host_rss_mib", "sha256", "utc", "time_costs",
                                        "import_s", "post_s", "warm", "worker_pid", "request_index", "model_revision")}
        info["runner"] = "l23_worker"
        try:
            info["evidence"] = str(Path(rec["run_json"]).resolve().relative_to(ROOT)).replace("\\", "/")
        except (KeyError, ValueError):
            info["evidence"] = rec.get("run_json")
        if restart_reason:
            info["worker_restart_reason"] = restart_reason
        if retried:
            info["worker_retry"] = {"after": retried, "count": len(retried)}
        if not self.is_real:
            info["fixture"] = True
        args = rec.get("args") or {}
        model = STUB_MODEL if not self.is_real else str(args.get("dit", req.dit))
        return AdapterResult(dest, model, req.task, int(args.get("seed", req.seed)), info)


_TIMEOUT = object()


class _IdleExitRace(Exception):
    """The worker idled out while the request was in the pipe; it never ran (logged restart, not a crash)."""


class _LineReader:
    """Background reader of the worker's stdout JSON lines (a blocked read never stalls the adapter)."""

    def __init__(self, stream):
        import queue
        self._q: "queue.Queue" = queue.Queue()
        self._t = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self._t.start()

    def _run(self, stream) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    self._q.put(json.loads(line))
                except ValueError:
                    self._q.put({"event": "garbage", "text": line[:200]})
        except (OSError, ValueError):
            pass
        self._q.put(None)

    def get(self, timeout: float):
        import queue
        try:
            m = self._q.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return _TIMEOUT
        if m is None:
            self._q.put(None)        # keep EOF sticky for later readers
        return m


def default_adapter():
    """Adapter for real jobs, chosen EXPLICITLY: env L23_ENGINE_ADAPTER = "harness" (default; one subprocess per call)
    or "worker" (persistent worker, one per job). Any other value is refused: never a silent substitute."""
    choice = (os.environ.get("L23_ENGINE_ADAPTER") or "harness").strip().lower()
    if choice == "harness":
        return HarnessAdapter()
    if choice == "worker":
        return WorkerAdapter()
    raise L23Error(ErrorCode.INVALID_INPUT, "L23_ENGINE_ADAPTER must be harness or worker")


@contextmanager
def adapter_job(adapter):
    """Scope an adapter to ONE job: a WorkerAdapter's worker exits (VRAM freed, gpu.lock released) when the job ends,
    also on error or cancel. Adapters without close() (harness, stub) are unaffected."""
    try:
        yield adapter
    finally:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()


class StubAdapter:
    """FIXTURE adapter for tests: NOT an AI model. Output is a deterministic click track at the requested bpm.

    `fail_tasks`: tasks that raise UNSUPPORTED_TASK; `fail_with`: ErrorCode raised on every call; `sleep_s`: delay
    to exercise the one-job rule; `duration_error_s`: added to the produced length (simulates model drift)."""
    is_real = False
    label = "FIXTURE-STUB (not AI)"

    def __init__(self, sr: int = 24000, fail_tasks: tuple[str, ...] = (), fail_with: Optional[ErrorCode] = None,
                 fail_after: int = 0, sleep_s: float = 0.0, duration_error_s: float = 0.0):
        self.sr, self.fail_tasks, self.fail_with = sr, tuple(fail_tasks), fail_with
        self.fail_after, self.sleep_s, self.duration_error_s = fail_after, sleep_s, duration_error_s
        self.calls: list[dict] = []

    def generate(self, req: AdapterRequest) -> AdapterResult:
        import numpy as np
        import soundfile as sf
        self.calls.append({"name": req.name, "task": req.task, "bpm": req.bpm, "keyscale": req.keyscale,
                           "duration": req.duration, "seed": req.seed, "src_audio": req.src_audio,
                           "dit": req.dit, "timesignature": req.timesignature, "caption": req.caption,
                           "repaint_start": req.repaint_start, "repaint_end": req.repaint_end,
                           "chunk_mask_mode": req.chunk_mask_mode, "repaint_mode": req.repaint_mode,
                           "repaint_strength": req.repaint_strength})
        if self.sleep_s:
            time.sleep(self.sleep_s)
        if req.task in self.fail_tasks:
            raise L23Error(ErrorCode.UNSUPPORTED_TASK, f"stub does not support {req.task}")
        if self.fail_with is not None and len(self.calls) > self.fail_after:
            raise L23Error(self.fail_with, "stub failure injected by the test")
        n = max(1, int(round((req.duration + self.duration_error_s) * self.sr)))
        t = np.arange(n) / self.sr
        bpm = float(req.bpm or 100)
        period = 60.0 / bpm
        y = 0.05 * np.sin(2 * np.pi * (110 + (req.seed % 7) * 11) * t)
        ph = np.mod(t, period)
        click = (ph < 0.03) * np.sin(2 * np.pi * 1000 * ph) * np.exp(-ph * 120)
        y = (y + 0.8 * click).astype(np.float32)
        req.out_dir.mkdir(parents=True, exist_ok=True)
        path = req.out_dir / f"{req.name}.wav"
        sf.write(str(path), np.stack([y, y], axis=1), self.sr, subtype="PCM_24")
        return AdapterResult(path, STUB_MODEL, req.task, req.seed, {"fixture": True})


# --- audio helpers ---------------------------------------------------------------------------------------------
def _read(path: Path):
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y, sr


def _write(path: Path, y, sr: int) -> None:
    import numpy as np
    import soundfile as sf
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_24")


def crop_tail(src: Path, dest: Path, tail_s: float, upto_s: Optional[float] = None) -> Path:
    """Write the last `tail_s` seconds of `src` (before `upto_s` when given) to `dest`."""
    y, sr = _read(src)
    end = len(y) if upto_s is None else min(len(y), int(upto_s * sr))
    y = y[max(0, end - int(tail_s * sr)):end]
    _write(dest, y, sr)
    return dest


REF_ANCHOR_DB = 1.0       # D4: a joined part head stays within this of the cue reference level


def join_parts(parts: list[tuple], dest: Path, overlap_s: float, report: Optional[list] = None,
               match_levels: bool = True, trend_levels: bool = True) -> Path:
    """Join part audio files at their planned lengths with an equal-power crossfade.

    parts: [(path, planned_length_s)] or [(path, planned_length_s, lead_s)]. `lead_s` = seconds at the start of that
    part's audio that only re-render the previous part's tail (a continuation/repaint part): they are dropped.
    Part i is kept up to its planned length; the next part starts at that join point (planned lengths are bar-aligned
    by the planner) and the first `overlap_s` of it is crossfaded over the tail pad of the previous part, so the
    downbeats stay on the bar grid.

    D1a: before every crossfade the level of the last window of the earlier audio and the first window of the next
    part are measured and the next part is gain-matched (bounded, sync/joinlevel.py); each decision is appended to
    `report` (None = not recorded). match_levels=False restores the old unmatched behaviour (reversible).

    D4: continuation parts (repaint of the previous tail) decay (-14.8, -26, -36 dBFS tails in the real 120 s run) and
    the 15 dB-bounded join match compounded that drift. Every later part is first pulled back to the cue's reference
    level (median of the first part) by a slow bounded trend gain, so the drift cannot accumulate; the decision is
    recorded in the join report entry (`trend`). trend_levels=False restores the previous behaviour."""
    import numpy as np
    from .sync.joinlevel import apply_gain, apply_trend_gain, level_trend_gain, match_join, reference_level_db
    out, sr0 = _read(parts[0][0])
    ref_db = reference_level_db(out.T, sr0) if (match_levels and trend_levels and len(parts) > 1) else float("-inf")
    first_trend = None
    if np.isfinite(ref_db):          # the first part decays too: bring its own trend to the reference
        gain0, first_trend = level_trend_gain(out.T, sr0, ref_db)
        if first_trend["applied"]:
            out = apply_trend_gain(out, gain0)
    out = out[: int(parts[0][1] * sr0) + int(overlap_s * sr0)] if len(parts) > 1 else out
    pos = int(parts[0][1] * sr0)
    for idx, part in enumerate(parts[1:], 1):
        p, length_s = part[0], part[1]
        lead_s = float(part[2]) if len(part) > 2 else 0.0
        y, sr = _read(p)
        if sr != sr0:
            raise L23Error(ErrorCode.QC_FAILED, "parts have different sample rates")
        if lead_s > 0:
            y = y[min(len(y), int(round(lead_s * sr))):]
        trend = None
        if match_levels and trend_levels and np.isfinite(ref_db) and len(y):
            gain, trend = level_trend_gain(y.T, sr, ref_db)
            if trend["applied"]:
                y = apply_trend_gain(y, gain)
        if match_levels:
            m = match_join(out.T, y.T, sr, pos)
            m["trend"] = trend
            if np.isfinite(ref_db) and m.get("head_db") is not None and m.get("tail_db") is not None:
                # D4 anchor: matching to the previous tail alone would carry that tail's residual drift into the next
                # part; the matched head may not leave ref +- REF_ANCHOR_DB.
                new_head = m["head_db"] + m["gain_db"]
                delta = float(np.clip(new_head, ref_db - REF_ANCHOR_DB, ref_db + REF_ANCHOR_DB)) - new_head
                if abs(delta) >= 0.1:
                    m["gain_db"] = round(m["gain_db"] + delta, 3)
                    m["residual_db"] = round(m["head_db"] + m["gain_db"] - m["tail_db"], 3)
                    m["applied"] = True
                    m["reason"] = (m["reason"] + "; " if m["reason"] else "") + "anchored to the cue reference level"
            if idx == 1:
                m["first_part_trend"] = first_trend
            m["join"] = idx
            m["join_s"] = round(pos / sr, 3)
            if m["applied"]:
                y = apply_gain(y, m["gain_db"]).astype(np.float32)
            if report is not None:
                report.append(m)
        ov = min(int(overlap_s * sr), len(y), max(0, len(out) - pos))
        if ov > 0:
            fade = np.linspace(0.0, np.pi / 2, ov, dtype=np.float32)[:, None]
            out[pos:pos + ov] = out[pos:pos + ov] * np.cos(fade) + y[:ov] * np.sin(fade)
        out = np.concatenate([out[:pos + ov], y[ov:]], axis=0)
        last = idx == len(parts) - 1
        if not last:
            keep = pos + int(length_s * sr) + int(overlap_s * sr)
            out = out[:keep]
            pos += int(length_s * sr)
    _write(dest, out, sr0)
    return dest


def analyze_take(path: Path | str, bpm_hint: Optional[float] = None) -> dict:
    """Measure a generated file right after generation: exact samples, duration, beats and onsets (seconds)."""
    import soundfile as sf
    from .sync.onsets import analyze_music
    info = sf.info(str(path))
    y, sr = _read(Path(path))
    a = analyze_music(y, sr, start_bpm=bpm_hint)
    return {"sample_rate": int(sr), "duration_samples": int(info.frames), "duration_s": info.frames / sr,
            "bpm_measured": round(float(a.bpm), 3), "beat_confidence": round(float(a.beat_confidence), 4),
            "beats": [round(float(x), 6) for x in a.beats_s], "onsets": [round(float(x), 6) for x in a.onsets_s],
            "notes": list(a.notes)}


# --- job ---------------------------------------------------------------------------------------------------------
def _sheet_of(project_id: str) -> tuple[dict, CueSheet]:
    cur = revisions.current(project_id)
    return cur, CueSheet.model_validate(cur["cuesheet"])


def _commit_cue(project_id: str, cue_id: str, op: str, payload: dict, update: dict, actor: str) -> dict:
    """Append a revision that changes only fields of one cue. Retries when another edit moved the pointer."""
    last: Optional[L23Error] = None
    for _ in range(3):
        cur, sheet = _sheet_of(project_id)
        cues = []
        for c in sheet.cues:
            if c.id == cue_id:
                data = c.model_dump()
                for k, v in update.items():
                    data[k] = v(data[k]) if callable(v) else v
                c = Cue.model_validate(data)
            cues.append(c)
        sheet2 = CueSheet.model_validate({**sheet.model_dump(by_alias=True), "cues": [c.model_dump() for c in cues]})
        try:
            return revisions.commit(project_id, cur["revision_id"], op, payload, sheet2,  # type: ignore[arg-type]
                                    author="system", actor=actor)
        except L23Error as e:
            if e.status != 409:
                raise
            last = e
    raise last  # type: ignore[misc]


def _caption_fp(caption: str) -> dict:
    return {"caption_sha256": hashlib.sha256(caption.encode("utf-8")).hexdigest(), "caption_chars": len(caption)}


def _audit(project_id: str, cue_id: str, take_id: str, task: str, ai: bool, actor: str) -> None:
    with store.transaction() as c:
        store.audit(c, actor, "vs.generate", take_id, {"project_id": project_id, "cue_id": cue_id, "task": task,
                                                       "ai_output": ai})


@dataclass
class _Ctx:
    project_id: str
    project: dict
    asset_id: str
    adapter: Any
    takes_dir: Path
    work_dir: Path
    actor: str
    plan: ScorePlan
    cancel: Optional[threading.Event]
    last_take: dict[str, str] = field(default_factory=dict)   # cue_id -> take id generated in this job
    part_files: dict[str, Path] = field(default_factory=dict)  # segment_id -> generated part audio (current cue/variant)


def build_continuation_src(prev: Path, dest: Path, tail_s: float, upto_s: float, total_s: float,
                           ref_db: Optional[float] = None) -> Path:
    """Source for a continuation part (D1c): the last `tail_s` seconds of the previous generated part (before its
    planned end `upto_s`) followed by silence up to `total_s`. The engine repaints everything after the tail.
    D4: with `ref_db` (the cue's first-part level) the tail is brought to that level (bounded, never boosting silence)
    so the engine does not continue from an already decayed source."""
    import numpy as np
    from .sync.joinlevel import ENV_FLOOR_DB, ENV_MAX_GAIN_DB, rms_db
    y, sr = _read(prev)
    end = min(len(y), int(round(upto_s * sr)))
    y = y[max(0, end - int(round(tail_s * sr))):end]
    if ref_db is not None and np.isfinite(ref_db) and len(y):
        lv = rms_db(y.T, sr, 0, len(y))
        if np.isfinite(lv) and lv > ENV_FLOOR_DB:
            g = float(np.clip(ref_db - lv, -ENV_MAX_GAIN_DB, ENV_MAX_GAIN_DB))
            pk = float(np.max(np.abs(y)))
            if pk > 0:
                g = min(g, float(20 * np.log10(0.98 / pk)))
            y = (y * 10.0 ** (g / 20.0)).astype(y.dtype)
    pad = max(0, int(round(total_s * sr)) - len(y))
    _write(dest, np.concatenate([y, np.zeros((pad, y.shape[1]), dtype=y.dtype)], axis=0), sr)
    return dest


def _resolve_src(ctx: _Ctx, seg: SegmentPlan, sheet: CueSheet) -> tuple[Optional[Path], Optional[str]]:
    """Source audio for cover/repaint: a take of THIS project only. Returns (path, problem)."""
    if seg.src is None:
        return None, None
    if seg.src.get("part_of"):          # continuation of the previous part of the same cue, generated in THIS job
        prev = ctx.part_files.get(seg.src["part_of"])
        if prev is None or not Path(prev).exists():
            return None, "the previous part of this cue is not available"
        dest = ctx.work_dir / f"{safe_name(seg.segment_id, 'contsrc')}.wav"
        ref_db = None
        first_part = ctx.part_files.get(f"{seg.cue_id}#p1")      # D4: the cue's reference level = its first part
        if first_part is not None and Path(first_part).exists():
            from .sync.joinlevel import reference_level_db
            y0, sr0 = _read(Path(first_part))
            ref_db = reference_level_db(y0.T, sr0)
        return build_continuation_src(Path(prev), dest, float(seg.src["tail_s"]), float(seg.src["upto_s"]),
                                      float(seg.requested_duration_s), ref_db=ref_db), None
    cue_id = seg.src["cue_id"]
    tid = ctx.last_take.get(cue_id)
    if tid is None:
        cue = next((c for c in sheet.cues if c.id == cue_id), None)
        tid = cue.take_id if cue else None
    if not tid:
        return None, "the source cue has no take yet"
    t = store.get_take(tid, include_path=True)
    if t is None or t["project_id"] != ctx.project_id:
        return None, "the source take does not belong to this project"
    path = Path(t["audio_path"])
    if not path.exists():
        return None, "the source take file is missing"
    if seg.src.get("current_take"):
        return path, None
    dest = ctx.work_dir / f"{safe_name(seg.segment_id, 'srctail')}.wav"
    return crop_tail(path, dest, float(seg.src.get("tail_s", 12.0))), None


def _call_adapter(ctx: _Ctx, seg: SegmentPlan, req: AdapterRequest) -> tuple[AdapterResult, dict]:
    """One engine call with the explicit cover->text2music fallback. Returns (result, continuity_info)."""
    cont = dict(seg.continuity)
    try:
        return ctx.adapter.generate(req), cont
    except L23Error as e:
        is_cont = req.task == "repaint" and cont.get("strategy") == "continue_tail"
        if (req.task != "cover" and not is_cont) or e.code in (ErrorCode.GPU_BUSY, ErrorCode.RIGHTS_REQUIRED,
                                                               ErrorCode.MODEL_MISSING, ErrorCode.CANCELED):
            raise
        cont["continuity_fallback"] = {"from": req.task, "to": "text2music", "reason": e.code.value}
        cont.pop("lead_s", None)
        req2 = AdapterRequest(**{**req.__dict__, "task": "text2music", "src_audio": None, "name": req.name + "-fb"})
        return ctx.adapter.generate(req2), cont


def _gen_segment(ctx: _Ctx, seg: SegmentPlan, sheet: CueSheet, variant: int) -> tuple[Path, dict]:
    rights.check_video_attestation(ctx.asset_id, "generation", ctx.actor)   # re-check right before the engine call
    task_seg = seg
    src, problem = _resolve_src(ctx, seg, sheet)
    cont = dict(seg.continuity)
    if seg.task in ("cover", "repaint") and src is None:
        if seg.task == "repaint" and cont.get("strategy") != "continue_tail":
            raise L23Error(ErrorCode.INVALID_INPUT, f"repaint is not possible: {problem}")
        cont["continuity_fallback"] = {"from": seg.task, "to": "text2music", "reason": problem or "no source"}
        cont.pop("lead_s", None)
        task_seg = SegmentPlan(**{**seg.__dict__, "task": "text2music", "src": None, "cover_strength": None})
    req = AdapterRequest(
        name=safe_name("vid", ctx.project_id[:8], seg.segment_id, f"s{seg.seed}", f"v{variant}", uuid.uuid4().hex[:6]),
        task=task_seg.task, dit=seg.model, caption=seg.caption, lyrics=seg.lyrics, instrumental=seg.instrumental,
        bpm=seg.bpm, keyscale=seg.keyscale, duration=seg.requested_duration_s, seed=seg.seed, steps=seg.steps,
        guidance=seg.guidance, out_dir=ctx.takes_dir, src_audio=src if task_seg.task != "text2music" else None,
        cover_strength=seg.cover_strength or 1.0,
        repaint_start=float((seg.src or {}).get("repaint_start", 0.0)),
        repaint_end=float((seg.src or {}).get("repaint_end", -1.0)),
        timesignature=getattr(seg, "timesignature", "") or "",
        chunk_mask_mode="explicit" if (task_seg.task == "repaint" and cont.get("strategy") == "continue_tail") else "")
    res, cont2 = _call_adapter(ctx, task_seg, req)
    if "continuity_fallback" in cont and "continuity_fallback" not in cont2:
        cont2["continuity_fallback"] = cont["continuity_fallback"]
    if "continuity_fallback" in cont2:
        cont2.pop("lead_s", None)
    ctx.part_files[seg.segment_id] = Path(res.audio_path)
    cont2["effective_task"] = res.effective_task
    cont2["effective_model"] = res.effective_model
    cont2["effective_seed"] = res.seed
    cont2["engine"] = res.engine_info
    return res.audio_path, cont2


def _make_take(ctx: _Ctx, cue: Cue, segs: list[SegmentPlan], files: list[tuple[Path, dict]], variant: int) -> dict:
    first = segs[0]
    if len(files) == 1:
        audio = files[0][0]
    else:
        audio = ctx.takes_dir / (safe_name("vid", ctx.project_id[:8], cue.id, f"v{variant}", uuid.uuid4().hex[:6])
                                 + ".wav")
        beat = 60.0 / (first.bpm or 100)
        join_report: list = []
        join_parts([(f, (s.end_us - s.start_us) / 1e6, float(m.get("lead_s") or 0.0))
                    for (f, m), s in zip(files, segs)], audio, overlap_s=min(2 * beat, 3.0), report=join_report)
    ana = analyze_take(audio, first.bpm)
    meta = files[0][1]
    is_real = bool(ctx.adapter.is_real)
    planned_s = (segs[-1].end_us - segs[0].start_us) / 1e6
    requested_s = sum(s.requested_duration_s for s in segs) if len(segs) == 1 else planned_s
    err = ana["duration_s"] - requested_s if len(segs) == 1 else ana["duration_s"] - (planned_s + 0.0)
    eff_task = meta.get("effective_task", first.task)
    params = {"segment_ids": [s.segment_id for s in segs], "parts": len(segs), "adapter": ctx.adapter.label,
              "ai_output": is_real, "fixture": not is_real, "requested_task": first.task,
              "requested_duration_s": round(requested_s, 3), "achieved_duration_s": round(ana["duration_s"], 3),
              "duration_error_s": round(err, 3), "duration_warning": abs(err) > DURATION_WARN_S and len(segs) == 1,
              "target_samples": sum(s.target_samples for s in segs), "bpm_requested": first.bpm,
              "bpm_measured": ana["bpm_measured"], "beat_confidence": ana["beat_confidence"],
              "keyscale": first.keyscale, "steps": first.steps, "guidance": first.guidance,
              "timesignature": getattr(first, "timesignature", ""), "grid": getattr(first, "grid", None),
              "continuity": {k: v for k, v in meta.items() if k not in ("engine", "effective_model", "effective_task", "effective_seed")},
              "engine": meta.get("engine", {}), "variant": variant, **_caption_fp(first.caption)}
    if len(files) > 1:
        params["part_continuity"] = [{"segment": s.segment_id, "strategy": m.get("strategy"),
                                      "effective_task": m.get("effective_task"),
                                      "fallback": m.get("continuity_fallback")} for (_, m), s in zip(files, segs)]
        params["join_levels"] = join_report
        params["join_snap"] = [s.continuity.get("join_snap") for s in segs[:-1]]
    take = Take(id=store.new_id(), cue_id=cue.id, project_id=ctx.project_id, audio_path=str(audio),
                sample_rate=ana["sample_rate"], duration_samples=ana["duration_samples"],
                ace_task=eff_task if eff_task in ("text2music", "repaint", "cover") else "text2music",
                ace_model=meta.get("effective_model", ""), params=params, seed=meta.get("effective_seed", first.seed), onsets=ana["onsets"],
                beats=ana["beats"], created_at=store.now_iso())
    return store.insert_take(take)


def _run(project_id: str, plan_fn, *, adapter, takes_dir, variants: int, actor: str, wait_s: float,
         cancel: Optional[threading.Event], select_new: bool = True) -> dict:
    global _running, _peak
    got = _JOB_LOCK.acquire(timeout=wait_s) if wait_s > 0 else _JOB_LOCK.acquire(blocking=False)
    if not got:
        raise L23Error(ErrorCode.GPU_BUSY, "another generation job is running; one GPU job at a time")
    with _stats_lock:
        _running += 1
        _peak = max(_peak, _running)
    work = Path(takes_dir) / "_work"
    try:
        project = store.get_project(project_id)
        if project is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
        rights.check_video_attestation(project["video_id"], "generation", actor)
        cur, sheet = _sheet_of(project_id)
        validate_cuesheet(sheet, project["mode"])
        settings = ProjectSettings.model_validate(project["settings"]) \
            if not isinstance(project["settings"], ProjectSettings) else project["settings"]
        plan = plan_fn(sheet, settings, project["mode"])
        Path(takes_dir).mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        ctx = _Ctx(project_id, project, project["video_id"], adapter, Path(takes_dir), work, actor, plan, cancel)
        items: list[dict] = []
        status, err_code = "done", None
        by_cue: dict[str, list[SegmentPlan]] = {}
        for s in plan.segments:
            by_cue.setdefault(s.cue_id, []).append(s)
        t0 = time.time()
        for cue_id, segs in by_cue.items():
            for variant in range(variants):
                if cancel is not None and cancel.is_set():
                    status = "cancelled"
                    break
                _, sheet_now = _sheet_of(project_id)
                cue = next(c for c in sheet_now.cues if c.id == cue_id)
                ctx.part_files.clear()
                try:
                    files = []
                    for seg in segs:
                        s2 = seg if variant == 0 else _variant(seg, plan, variant)
                        files.append(_gen_segment(ctx, s2, sheet_now, variant))
                    take = _make_take(ctx, cue, segs, [(p, m) for p, m in files], variant)
                except L23Error as e:
                    if e.code in _PASS_THROUGH:
                        raise
                    _commit_cue(project_id, cue_id, "cue.update", {"cue_id": cue_id, "gen_status": "failed"},
                                {"gen_status": "failed"}, actor)
                    items.append({"cue_id": cue_id, "variant": variant, "status": "failed", "error_code": e.code.value})
                    status, err_code = "failed", e.code.value
                    break
                except Exception:  # noqa: BLE001 - an unexpected engine-side error is a typed ENGINE_CRASH
                    _commit_cue(project_id, cue_id, "cue.update", {"cue_id": cue_id, "gen_status": "failed"},
                                {"gen_status": "failed"}, actor)
                    items.append({"cue_id": cue_id, "variant": variant, "status": "failed",
                                  "error_code": ErrorCode.ENGINE_CRASH.value})
                    status, err_code = "failed", ErrorCode.ENGINE_CRASH.value
                    break
                tid = take["id"]
                ctx.last_take.setdefault(cue_id, tid)
                sel = select_new and variant == 0
                _commit_cue(project_id, cue_id, "take.select" if sel else "cue.update",
                            {"cue_id": cue_id, "take_id": tid},
                            {"gen_status": "done", "take_ids": (lambda ids, t=tid: [*ids, t]),
                             **({"take_id": tid} if sel else {})}, actor)
                _audit(project_id, cue_id, tid, take["ace_task"], bool(adapter.is_real), actor)
                items.append({"cue_id": cue_id, "variant": variant, "status": "done", "take_id": tid,
                              "task": take["ace_task"], "effective_model": take["ace_model"],
                              "ai_output": bool(adapter.is_real), "fixture": not adapter.is_real,
                              "duration_samples": take["duration_samples"],
                              "duration_error_s": take["params"]["duration_error_s"]})
            if status != "done":
                break
        return {"status": status, "error_code": err_code, "items": items, "segments": len(plan.segments), "adapter": adapter.label, "elapsed_s": round(time.time() - t0, 3),
                "ai_output_takes": sum(1 for i in items if i.get("ai_output")),
                "fixture_takes": sum(1 for i in items if i.get("fixture")), "notes": plan.notes}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        with _stats_lock:
            _running -= 1
        _JOB_LOCK.release()


def scene_cuts_for_planning(sheet: CueSheet, mode: str) -> list[int]:
    """VID-117 (owner decision 2026-12-19): in Scene Sync the scene boundaries are passed to the planner so a part
    join of a long cue is placed on a scene cut and then snapped to the nearest bar/beat within a beat
    (`planner.split_cue_ex`).  Other modes pass none (equal division snapped to the bar).  Reversible: return []."""
    if mode != "scene_sync":
        return []
    try:
        return sorted({int(s["start_us"]) for s in store.list_scenes(sheet.video_id)
                       if 0 < int(s["start_us"]) < int(sheet.duration_us or 0) or not sheet.duration_us})
    except Exception:       # a project without stored scenes plans exactly as before
        return []


def _variant(seg: SegmentPlan, plan: ScorePlan, variant: int) -> SegmentPlan:
    from .planner import stable_seed
    return SegmentPlan(**{**seg.__dict__, "seed": stable_seed(seg.seed, variant, variant, seg.part)})


def run_generation(project_id: str, *, adapter: GenerationAdapter, takes_dir: Path | str, scope: str = "all",
                   cue_ids: Optional[list[str]] = None, variants: int = 1, model: str = DEFAULT_MODEL,
                   capabilities: Optional[Capabilities] = None, base_seed: int = 12345, single_pass: bool = False,
                   max_segment_s: float = DEFAULT_MAX_SEGMENT_S, actor: str = "system", wait_s: float = 0.0,
                   cancel: Optional[threading.Event] = None, grid_plans: Optional[dict] = None) -> dict:
    """Generate takes for scope "all" (every unlocked cue), "stale" (gen_status none/stale/failed) or "cues"
    (cue_ids). `variants` 1..4 takes per cue; variant 0 becomes the selected take and the others are stored.
    Locked cues are skipped. Returns a report; raises GPU_BUSY/RIGHTS_REQUIRED/INVALID_INPUT/MODEL_MISSING.
    grid_plans (WP-19): {cue_id: GridPlan dict}; planned cues are requested at gen_bpm / meter / pulse caption."""
    if scope not in ("all", "stale", "cues") or not 1 <= variants <= 4:
        raise L23Error(ErrorCode.INVALID_INPUT, "scope must be all|stale|cues and variants 1..4")
    if scope == "cues" and not cue_ids:
        raise L23Error(ErrorCode.INVALID_INPUT, "scope cues needs cue_ids")

    def plan_fn(sheet: CueSheet, settings: ProjectSettings, mode: str) -> ScorePlan:
        if scope == "cues":
            unknown = set(cue_ids or []) - {c.id for c in sheet.cues}
            if unknown:
                raise L23Error(ErrorCode.INVALID_INPUT, "unknown cue id")
        chosen = {c.id for c in sheet.cues if not c.locked and (
            scope == "all" or (scope == "stale" and c.gen_status in ("none", "stale", "failed"))
            or (scope == "cues" and c.id in set(cue_ids or [])))}
        if not chosen:
            raise L23Error(ErrorCode.INVALID_INPUT, "no cue to generate (all locked or none selected)")
        return plan_score(sheet, settings, mode, model=model, capabilities=capabilities, base_seed=base_seed,
                          max_segment_s=max_segment_s, single_pass=single_pass, cue_ids=chosen,
                          grid_plans=grid_plans, scene_cuts_us=scene_cuts_for_planning(sheet, mode))

    rep = _run(project_id, plan_fn, adapter=adapter, takes_dir=takes_dir, variants=variants, actor=actor,
               wait_s=wait_s, cancel=cancel)
    rep["base_seed"] = int(base_seed)      # B040 provenance: which seed family produced these takes
    return rep


def regenerate_cue(project_id: str, cue_id: str, *, adapter: GenerationAdapter, takes_dir: Path | str,
                   task: str = "text2music", prompt_override: Optional[str] = None, seed: Optional[int] = None,
                   model: str = DEFAULT_MODEL, capabilities: Optional[Capabilities] = None, base_seed: int = 12345,
                   force: bool = False, actor: str = "system", wait_s: float = 0.0,
                   cancel: Optional[threading.Event] = None, repaint_window_s: Optional[tuple[float, float]] = None,
                   grid_plans: Optional[dict] = None) -> dict:
    """Regenerate ONE cue: a new take and a new revision; other cues' take ids are untouched; old takes stay stored.
    A locked cue is refused unless force=True."""
    def plan_fn(sheet: CueSheet, settings: ProjectSettings, mode: str) -> ScorePlan:
        cue = next((c for c in sheet.cues if c.id == cue_id), None)
        if cue is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown cue id")
        if cue.locked and not force:
            raise L23Error(ErrorCode.INVALID_INPUT, "the cue is locked", hint="Unlock the cue or pass force.")
        attempt = len(store.list_takes(project_id, cue_id)) + 1
        return plan_regeneration(sheet, settings, mode, cue_id, model=model, capabilities=capabilities, task=task,
                                 prompt_override=prompt_override, seed=seed, attempt=attempt, base_seed=base_seed,
                                 repaint_window_s=repaint_window_s, grid_plans=grid_plans,
                                 scene_cuts_us=scene_cuts_for_planning(sheet, mode))

    return _run(project_id, plan_fn, adapter=adapter, takes_dir=takes_dir, variants=1, actor=actor, wait_s=wait_s,
                cancel=cancel)


def engine_call(project_id: str, req: dict, *, adapter: GenerationAdapter, out_dir: Path | str, sr_out: int,
                src_audio=None, src_sr: Optional[int] = None, actor: str = "arranger", wait_s: float = 0.0,
                tag: str = "region"):
    """ONE engine call for the arranger (WP-19): a context-conditioned repaint of a window of THIS project's arranged
    cue audio (`src_audio`, an array derived from a take of this project; never a client path, never the video's own
    audio), or a text2music accent stem. Rights are re-checked right before the call; the process-wide generation
    lock is held only for the duration of the call (one heavy GPU job at a time; GPU_BUSY instead of waiting).

    Returns (audio (channels, n) float64 at sr_out, info dict with effective model/task/seed, adapter label,
    ai_output flag, wall_s). Raises the adapter's typed L23Error unchanged."""
    import numpy as np
    proj = store.get_project(project_id)
    if proj is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    if req.get("task") not in ("repaint", "text2music"):
        raise L23Error(ErrorCode.INVALID_INPUT, "engine_call supports repaint and text2music only")
    if req["task"] == "repaint" and src_audio is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "repaint needs the arranged cue audio as source")
    got = _JOB_LOCK.acquire(timeout=wait_s) if wait_s > 0 else _JOB_LOCK.acquire(blocking=False)
    if not got:
        raise L23Error(ErrorCode.GPU_BUSY, "another generation job is running; one GPU job at a time")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_path = None
    try:
        rights.check_video_attestation(proj["video_id"], "generation", actor)   # at use time, before the engine
        name = safe_name("vid", project_id[:8], tag, f"s{int(req.get('seed', 0))}", uuid.uuid4().hex[:6])
        if src_audio is not None:
            a = np.asarray(src_audio, dtype=np.float64)
            a = a if a.shape[0] <= 8 else a.T                   # (channels, n)
            src_path = out / f"{name}_src.wav"
            _write(src_path, a.T, int(src_sr or sr_out))
        areq = AdapterRequest(
            name=name, task=req["task"], dit=req.get("dit") or DEFAULT_MODEL, caption=req.get("caption", ""),
            lyrics=req.get("lyrics", "[Instrumental]"), instrumental=bool(req.get("instrumental", True)),
            bpm=req.get("bpm"), keyscale=req.get("keyscale", ""), duration=float(req["duration"]),
            seed=int(req.get("seed", 0)), steps=int(req.get("steps", 8)), guidance=float(req.get("guidance", 1.0)),
            out_dir=out, src_audio=src_path, repaint_start=float(req.get("repaint_start", 0.0)),
            repaint_end=float(req.get("repaint_end", -1.0)), timesignature=str(req.get("timesignature") or ""),
            chunk_mask_mode=str(req.get("chunk_mask_mode") or ""),
            repaint_mode=str(req.get("repaint_mode") or ""),
            repaint_strength=None if req.get("repaint_strength") is None else float(req["repaint_strength"]))
        t0 = time.monotonic()
        res = adapter.generate(areq)
        wall = time.monotonic() - t0
        y, sr = _read(Path(res.audio_path))
        y = y.T.astype(np.float64)
        if sr != sr_out:
            import librosa
            y = np.stack([librosa.resample(c.astype(np.float32), orig_sr=sr, target_sr=sr_out) for c in y]
                         ).astype(np.float64)
        with store.transaction() as c:
            store.audit(c, actor, "vs.arrange.engine_call", project_id,
                        {"project_id": project_id, "task": req["task"], "ai_output": bool(adapter.is_real),
                         "purpose": str(req.get("purpose", tag))[:40]})
        info = {"effective_model": res.effective_model, "effective_task": res.effective_task, "seed": res.seed,
                "adapter": adapter.label, "ai_output": bool(adapter.is_real), "fixture": not adapter.is_real,
                "wall_s": round(wall, 3), "engine": {k: v for k, v in (res.engine_info or {}).items()
                                                    if k in ("generate_s", "evidence", "sha256", "fixture")}}
        return y, info
    finally:
        if src_path is not None:
            try:
                src_path.unlink()
            except OSError:
                pass
        _JOB_LOCK.release()


def select_take(project_id: str, cue_id: str, take_id: str, actor: str = "ui") -> dict:
    """Make `take_id` the cue's current take (new revision, op take.select). Unselected takes stay stored."""
    t = store.get_take(take_id)
    if t is None or t["project_id"] != project_id or t["cue_id"] != cue_id:
        raise L23Error(ErrorCode.INVALID_INPUT, "take does not belong to this cue")
    return _commit_cue(project_id, cue_id, "take.select", {"cue_id": cue_id, "take_id": take_id},
                       {"take_id": take_id, "gen_status": "done"}, actor)
