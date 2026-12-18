"""Voice runtime adapters: a stable interface the real RVC / Seed-VC runtimes plug into later.

Nothing here produces audio. An adapter is `available` only when every piece is on disk and verified:
  - its isolated venv python (source/external/voice-venv, not the backend venv),
  - its upstream checkout at the pinned commit (read from .git/HEAD, git is not run),
  - its worker script (scripts/voice_worker_<runtime>.py, runs in that venv as a subprocess),
  - every required weight file, with the sha256 recorded from the official hub metadata,
  - for GPL runtimes and owner-gated runtimes (RVC), a written owner approval in config/voice_runtime_approvals.json.
Anything missing -> L23Error(NOT_AVAILABLE) listing what is missing. There is no fallback and no fake output.
Licences and hashes: docs/VOICE_RUNTIME_DECISION.md, docs/VOICE_MODEL_APPROVAL_REQUEST.md.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol

from .errors import ErrorCode, L23Error

SOURCE_ROOT = Path(__file__).resolve().parents[3]          # .../source
WORKSPACE_ROOT = SOURCE_ROOT.parent                          # .../SUNOMUSIC (models and config live here, outside Git)


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


def venv_python() -> Path:
    return _env_path("L23_VOICE_VENV", SOURCE_ROOT / "external" / "voice-venv") / "Scripts" / "python.exe"


def models_dir() -> Path:
    """Voice weights (RVC, aux packs). Order: env L23_VOICE_MODELS_DIR, then <ai_models storage role>/voice when the user
    (env/settings) chose that role or the app is installed (L23_INSTALL_DIR), then the dev checkout's workspace models/voice."""
    v = os.environ.get("L23_VOICE_MODELS_DIR")
    if v:
        return Path(v)
    from .. import storage
    chosen = storage.active_override("ai_models")
    if chosen is not None:
        return chosen / "voice"
    if os.environ.get("L23_INSTALL_DIR"):
        return storage.active()["ai_models"] / "voice"
    return WORKSPACE_ROOT / "models" / "voice"


def approvals_file() -> Path:
    return _env_path("L23_VOICE_APPROVALS", WORKSPACE_ROOT / "config" / "voice_runtime_approvals.json")


@dataclass(frozen=True)
class WeightSpec:
    name: str
    relpath: str          # under models_dir()/<runtime>/
    sha256: str
    size: int
    licence: str
    source: str           # official hub repo @ revision


@dataclass(frozen=True)
class RuntimeSpec:
    name: str
    repo: str
    pinned_sha: str
    licence: str
    gpl: bool
    tasks: tuple[str, ...]
    weights: tuple[WeightSpec, ...] = field(default_factory=tuple)
    owner_approval: bool = False   # RVC: also needs config/voice_runtime_approvals.json (installer gate, see docs/RVC_INSTALL_PLAN.md)
    # files generated locally from the pinned weights by an offline conversion step (not downloaded); hash-pinned too
    derived: tuple[WeightSpec, ...] = field(default_factory=tuple)

    @property
    def checkout(self) -> Path:
        return SOURCE_ROOT / "external" / f"voice-{self.name.replace('_', '-')}"

    @property
    def worker(self) -> Path:
        return SOURCE_ROOT / "scripts" / f"voice_worker_{self.name}.py"


_LJ = "lj1995/VoiceConversionWebUI@e6d0c1a17da07c33557852f9dfa2bd44cc75737d"
_SVC = "Plachta/Seed-VC@257283f9f41585055e8f858fba4fd044e5caed6e"

RUNTIMES: dict[str, RuntimeSpec] = {
    "rvc": RuntimeSpec(
        name="rvc", repo="https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
        pinned_sha="81eed5e8f68b6bed1789f682fe78cdd324495afc", licence="MIT", gpl=False,
        tasks=("voice_train", "voice_infer"), owner_approval=True,
        weights=(
            WeightSpec("hubert_base", "hubert_base.pt", "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96", 189507909, "MIT", _LJ),
            WeightSpec("rmvpe", "rmvpe.pt", "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193", 181184272, "MIT", _LJ),
            WeightSpec("f0G40k_v2", "pretrained_v2/f0G40k.pth", "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb", 73106273, "MIT", _LJ),
            WeightSpec("f0D40k_v2", "pretrained_v2/f0D40k.pth", "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09", 142875703, "MIT", _LJ),
        ),
        # The pinned RVC code loads a Transformers-format HuBERT, so hubert_base.pt is converted once, offline, to
        # safetensors by scripts/convert_rvc_hubert.py (weights_only load, fairseq never imported).
        derived=(
            WeightSpec("hubert_hf_safetensors", "hubert_base_hf/model.safetensors", "c6001424ebec530e5a66afcb848b28443aec068a7acb93884fa1b4f69f24e483", 378298232, "MIT (derived from hubert_base.pt)", "scripts/convert_rvc_hubert.py"),
            WeightSpec("hubert_hf_config", "hubert_base_hf/config.json", "6171d90cf525801c3a3b10e1969b41af367a18caa201518fa09c9edeb5828cc0", 1505, "MIT (derived)", "scripts/convert_rvc_hubert.py"),
            WeightSpec("hubert_hf_preprocessor", "hubert_base_hf/preprocessor_config.json", "65fc599b4a29909738d23458e9456fbc2dff300888ed7d5e3db944ac77bda86f", 216, "MIT (derived)", "scripts/convert_rvc_hubert.py"),
        )),
    "seed_vc": RuntimeSpec(
        name="seed_vc", repo="https://github.com/Plachtaa/seed-vc",
        pinned_sha="51383efd921027683c89e5348211d93ff12ac2a8", licence="GPL-3.0", gpl=True,
        tasks=("voice_convert",),
        weights=(
            WeightSpec("dit_svc_44k_f0", "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                       "42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684", 820865494, "GPL-3.0", _SVC),
            WeightSpec("whisper_small", "whisper-small/model.safetensors",
                       "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b", 966995080, "Apache-2.0",
                       "openai/whisper-small@973afd24965f72e36ca33b3055d56a652f456b4d"),
            WeightSpec("campplus", "campplus_cn_common.bin",
                       "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8", 28036335, "Apache-2.0",
                       "funasr/campplus@e4b6ede7ce16997aff4ae69fbca1f0175e2afede"),
            WeightSpec("bigvgan_44k", "bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt",
                       "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357", 489041291, "MIT",
                       "nvidia/bigvgan_v2_44khz_128band_512x@95a9d1dcb12906c03edd938d77b9333d6ded7dfb"),
            WeightSpec("rmvpe", "rmvpe.pt", "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193", 181184272, "MIT", _LJ),
        )),
}

# task -> runtime (one runtime per task; no silent substitution)
TASK_RUNTIME = {"voice_convert": "seed_vc", "voice_train": "rvc", "voice_infer": "rvc"}

_hash_cache: dict[tuple[str, int, int], str] = {}


def sha256_file(p: Path) -> str:
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _hash_cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _hash_cache[key] = h.hexdigest()
    return _hash_cache[key]


def _checkout_sha(d: Path) -> Optional[str]:
    head = d / ".git" / "HEAD"
    try:
        ref = head.read_text(encoding="ascii").strip()
    except OSError:
        return None
    if ref.startswith("ref: "):
        try:
            return (d / ".git" / ref[5:]).read_text(encoding="ascii").strip()
        except OSError:
            return None
    return ref


def _owner_approved(runtime: str) -> bool:
    try:
        data = json.loads(approvals_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    rec = data.get(runtime) if isinstance(data, dict) else None
    return bool(isinstance(rec, dict) and rec.get("approved") is True and rec.get("approved_by") and rec.get("date"))


def availability(runtime: str, verify_hashes: bool = True) -> dict:
    """{runtime, licence, available, missing:[...]} from what is actually on disk. Never raises."""
    spec = RUNTIMES.get(runtime)
    if spec is None:
        return {"runtime": runtime, "available": False, "missing": ["unknown runtime"]}
    missing: list[str] = []
    if (spec.gpl or spec.owner_approval) and not _owner_approved(runtime):
        missing.append(f"owner approval for the {spec.licence} runtime (config/voice_runtime_approvals.json)")
    if not venv_python().is_file():
        missing.append("voice venv (source/external/voice-venv)")
    sha = _checkout_sha(spec.checkout)
    if sha is None:
        missing.append(f"upstream checkout {spec.checkout.name} @ {spec.pinned_sha[:12]}")
    elif sha != spec.pinned_sha:
        missing.append(f"upstream checkout is at {sha[:12]}, pinned {spec.pinned_sha[:12]}")
    if not spec.worker.is_file():
        missing.append(f"worker script scripts/{spec.worker.name}")
    for w in spec.weights:
        p = models_dir() / runtime / w.relpath
        if not p.is_file():
            missing.append(f"weight {w.name} ({w.licence}, {w.size} bytes, not approved/downloaded)")
        elif p.stat().st_size != w.size or (verify_hashes and sha256_file(p) != w.sha256):
            missing.append(f"weight {w.name} hash mismatch")
    for w in spec.derived:
        p = models_dir() / runtime / w.relpath
        if not p.is_file():
            missing.append(f"derived file {w.name} (run scripts/convert_rvc_hubert.py)")
        elif p.stat().st_size != w.size or (verify_hashes and sha256_file(p) != w.sha256):
            missing.append(f"derived file {w.name} hash mismatch (re-run scripts/convert_rvc_hubert.py)")
    wmissing = [m for m in missing if m.startswith("weight ") and "hash mismatch" not in m]
    wbad = [m for m in missing if m.startswith("weight ") and "hash mismatch" in m]
    if not missing:
        state, label = "ready", "ready"
    elif wbad:
        state, label = "weights_hash_mismatch", "Voice weights failed verification (hash mismatch); engine disabled."
    elif wmissing:
        state, label = "weights_not_installed", "Voice weights not installed/approved; the voice engine is disabled."
    else:
        state, label = "runtime_incomplete", "Voice runtime incomplete; the voice engine is disabled."
    return {"runtime": runtime, "licence": spec.licence, "gpl": spec.gpl, "repo": spec.repo,
            "pinned_sha": spec.pinned_sha, "tasks": list(spec.tasks), "available": not missing, "missing": missing,
            "state": state, "state_label": label}


class VoiceAdapter(Protocol):
    """What a runtime must provide. `run` gets only private, already rights-checked inputs and an output dir, and
    returns {"audio": Path, "pitch_trace": Path | None, "model": Path | None, "index": Path | None, "meta": dict}."""
    name: str

    def check(self) -> dict: ...

    def run(self, job: dict, inputs: dict, out_dir: Path, should_cancel: Callable[[], bool]) -> dict: ...


class SubprocessAdapter:
    """The production adapter: runs scripts/voice_worker_<runtime>.py in the voice venv. Refuses while not available."""

    def __init__(self, runtime: str):
        self.name = runtime

    def check(self) -> dict:
        return availability(self.name)

    def run(self, job: dict, inputs: dict, out_dir: Path, should_cancel: Callable[[], bool]) -> dict:
        a = self.check()
        if not a["available"]:
            raise L23Error(ErrorCode.NOT_AVAILABLE, f"{self.name} runtime not available: " + "; ".join(a["missing"]))
        if self.name != "rvc":
            # Seed-VC (GPL) is excluded from the standard installer; no adapter is wired for it.
            raise L23Error(ErrorCode.NOT_AVAILABLE, f"{self.name} is not wired (excluded from the standard build)")
        return _run_rvc(job, inputs, out_dir, should_cancel)


class _WorkerProc:
    """One isolated RVC worker process (JSON lines). The reply is read on a thread so cancellation can kill the process."""

    def __init__(self, work: Path):
        import subprocess
        import threading
        self.work = work
        self.stderr = open(work / "worker_stderr.log", "wb")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "L23_VOICE_MODELS_DIR": str(models_dir()),
               "L23_VOICE_APPROVALS": str(approvals_file())}
        self.p = subprocess.Popen([str(venv_python()), "-I", str(RUNTIMES["rvc"].worker), "--work-dir", str(work)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1,
                                  env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._threading = threading

    def call(self, req: dict, should_cancel: Callable[[], bool], timeout_s: float) -> dict:
        import queue
        import time
        q: "queue.Queue[str]" = queue.Queue()
        req = {**req, "id": 1}
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        self._threading.Thread(target=lambda: q.put(self.p.stdout.readline()), daemon=True).start()
        t0 = time.time()
        while True:
            try:
                line = q.get(timeout=0.5)
                break
            except queue.Empty:
                if should_cancel():
                    self.kill()
                    raise L23Error(ErrorCode.CANCELED, "voice job canceled")
                if time.time() - t0 > timeout_s:
                    self.kill()
                    raise L23Error(ErrorCode.ENGINE_TIMEOUT, "voice worker timed out")
        if not line:
            raise L23Error(ErrorCode.ENGINE_CRASH, "voice worker exited without a reply")
        r = json.loads(line)
        if not r.get("ok"):
            code = r.get("code") or "ENGINE_CRASH"
            try:
                ec = ErrorCode(code)
            except ValueError:
                ec = ErrorCode.ENGINE_CRASH
            raise L23Error(ec, str(r.get("message") or code)[:300])
        return r

    def kill(self) -> None:
        """Kill the worker AND its training children (taskkill /T), then remove the experiment folder it left."""
        import subprocess
        try:
            subprocess.run(["taskkill", "/PID", str(self.p.pid), "/T", "/F"], capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            try:
                self.p.kill()
            except OSError:
                pass
        _cleanup_rvc_checkout(self.work)

    def close(self) -> None:
        try:
            if self.p.poll() is None:
                self.p.stdin.write(json.dumps({"id": 0, "op": "shutdown"}) + "\n")
                self.p.stdin.flush()
                self.p.wait(timeout=10)
        except Exception:
            self.kill()
        finally:
            self.stderr.close()


def _cleanup_rvc_checkout(work: Path) -> None:
    """Remove this job's experiment folder and weights from the (Git-ignored) checkout. Same name rule as the worker."""
    import shutil
    exp = "l23_" + hashlib.sha256(str(Path(work).resolve()).encode()).hexdigest()[:10]
    co = RUNTIMES["rvc"].checkout
    import time
    for _ in range(10):  # a just-killed child may still hold a log file open for a moment (Windows)
        shutil.rmtree(co / "logs" / exp, ignore_errors=True)
        if not (co / "logs" / exp).exists():
            break
        time.sleep(0.5)
    for q in (co / "assets" / "weights").glob(f"{exp}*.pth"):
        try:
            q.unlink()
        except OSError:
            pass


def _copy_in(src: Path, dst: Path) -> None:
    import shutil
    shutil.copyfile(src, dst)


def _run_rvc(job: dict, inputs: dict, out_dir: Path, should_cancel: Callable[[], bool]) -> dict:
    """Real RVC (MIT, pinned) through the isolated worker. Inputs were rights-checked by voice.run_job; the model and
    index are re-hashed here against the hash in their file name (the recorded hash) before the worker sees them."""
    kind, params = job["kind"], job["params"]
    w = _WorkerProc(out_dir)
    try:
        w.call({"op": "hello"}, should_cancel, 120)
        if kind == "voice_infer":
            mp, ip = Path(inputs["model"]), Path(inputs["index"])
            msha = sha256_file(mp)
            if mp.name != f"model_{msha}.pth" or ip.name != f"model_{sha256_file(ip)}.index":
                raise L23Error(ErrorCode.MODEL_MISSING, "model or index hash differs from its record")
            _copy_in(inputs["source_asset_id"], out_dir / "source.wav")
            _copy_in(mp, out_dir / "model.pth")
            _copy_in(ip, out_dir / "model.index")
            req = {"op": "infer", "input": "source.wav", "model": "model.pth", "model_sha256": msha, "index": "model.index",
                   "output": "converted.wav", "pitch": int(params.get("pitch_shift", 0)),
                   "index_rate": float(params.get("index_rate", 0.5))}
            if params.get("preview_seconds"):
                req["preview_seconds"] = float(params["preview_seconds"])
            r = w.call(req, should_cancel, 1800)
            return {"audio": out_dir / r["output"], "pitch_trace": out_dir / r["pitch_trace"],
                    "meta": {k: r[k] for k in ("sample_rate", "f0_tracking", "timings_s", "peak_vram_mib", "engine", "device", "half")
                             if k in r} | {"engine_label": "rvc-real"}}
        if kind == "voice_train":
            names = []
            for i, f in enumerate(inputs["train_asset_ids"]):
                _copy_in(f, out_dir / f"train_{i}.wav")
                names.append(f"train_{i}.wav")
            r = w.call({"op": "train", "train_files": names, "epochs": int(params.get("epochs", 200)),
                        "sample_rate": int(params.get("sample_rate", 40000)), "batch_size": 8},
                       should_cancel, 6 * 3600)
            validation = dict(r.get("validation") or {}, timings_s=r.get("timings_s"), engine=r.get("engine"),
                              identity_validated=False,
                              note="mechanics only: no singer identity or musical-quality acceptance without human listening")
            # held-out check: convert the first held-out clip with the new model and record the F0 tracking
            ho = inputs.get("holdout_asset_ids") or []
            if ho:
                msha = sha256_file(out_dir / "model.pth")
                _copy_in(ho[0], out_dir / "holdout.wav")
                hr = w.call({"op": "infer", "input": "holdout.wav", "model": "model.pth", "model_sha256": msha,
                             "index": "model.index", "output": "holdout_converted.wav", "pitch": 0, "index_rate": 0.5,
                             "preview_seconds": 15}, should_cancel, 1800)
                validation["holdout_f0_tracking"] = hr.get("f0_tracking")
                validation["holdout_evaluated"] = True  # a real RVC conversion of a held-out clip was made and measured
            return {"model": out_dir / r["model"], "index": out_dir / r["index"], "validation": validation,
                    "meta": {"engine": r.get("engine"), "timings_s": r.get("timings_s")}}
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, f"rvc does not run {kind}")
    finally:
        w.close()
        _cleanup_rvc_checkout(out_dir)


_registry: dict[str, VoiceAdapter] = {}


def get_adapter(runtime: str) -> VoiceAdapter:
    return _registry.get(runtime) or SubprocessAdapter(runtime)


def register(adapter: VoiceAdapter) -> None:
    """Tests only (synthetic, clearly labelled non-voice adapters). Production never calls this."""
    _registry[adapter.name] = adapter


def unregister(runtime: str) -> None:
    _registry.pop(runtime, None)


def require(task: str) -> VoiceAdapter:
    runtime = TASK_RUNTIME.get(task)
    if runtime is None:
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, f"unknown voice task '{task}'")
    adapter = get_adapter(runtime)
    a = adapter.check()
    if not a.get("available"):
        raise L23Error(ErrorCode.NOT_AVAILABLE, f"{runtime} runtime not available for {task}: " + "; ".join(a.get("missing") or []))
    return adapter
