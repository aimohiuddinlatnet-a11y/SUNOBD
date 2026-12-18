"""Isolated RVC voice worker (JSON-lines over stdio). Runs in the voice venv, started by the backend only.

Safety design (docs/RVC_INSTALL_PLAN.md, docs/VOICE_RUNTIME_DECISION.md):
  * no network: socket creation is disabled at start; HF/transformers offline env is forced;
  * no arbitrary path or shell input: requests carry only short file NAMES ([A-Za-z0-9_.-]); they are resolved inside
    the job work dir (given by the parent via --work-dir) or the approved voice models dir. No subprocess, no eval;
  * the models dir comes from L23_VOICE_MODELS_DIR, else <workspace>/models/voice (same rule as voice_runtime.py);
  * the owner-approval record (config/voice_runtime_approvals.json, rvc entry) must exist, else every op but `hello`
    is refused;
  * every pinned weight is re-hashed (size + sha256) at start and again before each job;
  * checkpoints are loaded ONLY with torch.load(weights_only=True). A checkpoint that does not load that way is
    refused (UNSAFE_CHECKPOINT), never retried with weights_only=False;
  * after all gates pass, `infer`/`train` run the real RVC backend (RvcBackend: in-process inference, training through
    the allow-listed launcher scripts/voice_rvc_launch.py with fixed arguments, RMVPE F0 only). `Worker()` without a
    backend still defaults to DisabledBackend (INFERENCE_NOT_WIRED) so unit tests cannot start the engine by accident.
    There is no silent fallback to anything else.

Protocol: one JSON object per line on stdin, one JSON reply per line on stdout. Request {"id","op",...}; reply
{"id","ok":true,...} or {"id","ok":false,"code","message"}. ops: hello, verify, infer, train, shutdown.
A StubBackend exists ONLY for the protocol tests; it writes a labelled non-AI sine file and is never selectable
by the production entry point (it needs L23_RVC_WORKER_TEST_STUB=1 together with --stub).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

PROTOCOL = "l23-voice-worker/1"
PINNED_SHA = "81eed5e8f68b6bed1789f682fe78cdd324495afc"
# relpath -> (size, sha256). Must equal voice_runtime.RUNTIMES["rvc"].weights (a test asserts it).
WEIGHTS: dict[str, tuple[int, str]] = {
    "hubert_base.pt": (189507909, "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"),
    "rmvpe.pt": (181184272, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    "pretrained_v2/f0G40k.pth": (73106273, "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb"),
    "pretrained_v2/f0D40k.pth": (142875703, "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09"),
}
# Derived (locally converted) files the pinned code needs; checked by RvcBackend before it touches the engine.
DERIVED: dict[str, tuple[int, str]] = {
    "hubert_base_hf/model.safetensors": (378298232, "c6001424ebec530e5a66afcb848b28443aec068a7acb93884fa1b4f69f24e483"),
    "hubert_base_hf/config.json": (1505, "6171d90cf525801c3a3b10e1969b41af367a18caa201518fa09c9edeb5828cc0"),
    "hubert_base_hf/preprocessor_config.json": (216, "65fc599b4a29909738d23458e9456fbc2dff300888ed7d5e3db944ac77bda86f"),
}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
HEX_RE = re.compile(r"^[0-9a-f]{64}$")
STUB_LABEL = "STUB_NOT_AI_NOT_A_SINGER"


class WorkerError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def block_network() -> None:
    """Make any attempt to open a socket fail inside this process."""
    import socket

    def _no(*a: Any, **k: Any):
        raise OSError("network disabled in the voice worker")

    class _Blocked(socket.socket):  # a class (not a function) so ssl/http.client can still subclass it on import
        def __init__(self, *a: Any, **k: Any):
            raise OSError("network disabled in the voice worker")

    socket.socket = _Blocked  # type: ignore[assignment,misc]
    socket.create_connection = _no  # type: ignore[assignment]
    socket.getaddrinfo = _no  # type: ignore[assignment]
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[k] = "1"


def models_dir() -> Path:
    v = os.environ.get("L23_VOICE_MODELS_DIR")
    return Path(v) if v else Path(__file__).resolve().parents[2] / "models" / "voice"


def approvals_file() -> Path:
    v = os.environ.get("L23_VOICE_APPROVALS")
    return Path(v) if v else Path(__file__).resolve().parents[2] / "config" / "voice_runtime_approvals.json"


def owner_approved() -> bool:
    try:
        data = json.loads(approvals_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    rec = data.get("rvc") if isinstance(data, dict) else None
    return bool(isinstance(rec, dict) and rec.get("approved") is True and rec.get("approved_by") and rec.get("date"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights() -> list[str]:
    """Empty list = every pinned weight present with the right size and sha256."""
    problems = []
    base = models_dir() / "rvc"
    for rel, (size, sha) in WEIGHTS.items():
        p = base / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif p.stat().st_size != size or sha256_file(p) != sha:
            problems.append(f"hash mismatch {rel}")
    return problems


def safe_name(v: Any, what: str) -> str:
    if not isinstance(v, str) or not NAME_RE.match(v) or ".." in v:
        raise WorkerError("INVALID_INPUT", f"{what} must be a plain file name")
    return v


def resolve_in(root: Path, name: str) -> Path:
    p = (root / name).resolve()
    if root.resolve() not in p.parents:
        raise WorkerError("INVALID_INPUT", "path escapes its folder")
    return p


def load_checkpoint(path: Path, loader: Optional[Callable[..., Any]] = None) -> Any:
    """The ONLY way this worker loads a pickled checkpoint: weights_only=True, no fallback."""
    if loader is None:
        import torch  # voice venv only
        loader = torch.load
    try:
        return loader(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # UnpicklingError, RuntimeError from the restricted unpickler, ...
        raise WorkerError("UNSAFE_CHECKPOINT",
                          f"{path.name} does not load with weights_only=True; refused ({type(exc).__name__})") from None


class StubBackend:
    """PROTOCOL TEST ONLY. Writes a short sine tone labelled as a stub. This is not voice conversion and not AI."""
    name = "stub"

    def infer(self, req: dict, work: Path) -> dict:
        import math
        import struct
        import wave
        out = resolve_in(work, safe_name(req.get("output"), "output"))
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000))) for i in range(8000)))
        return {"label": STUB_LABEL, "counts_as_ai": False, "output": out.name}

    def train(self, req: dict, work: Path) -> dict:
        return {"label": STUB_LABEL, "counts_as_ai": False}


class DisabledBackend:
    """Production backend until the owner approves weights AND the RVC code path is wired and qualified."""
    name = "rvc-disabled"

    def infer(self, req: dict, work: Path) -> dict:
        raise WorkerError("INFERENCE_NOT_WIRED", "RVC inference is not wired yet (docs/RVC_INSTALL_PLAN.md)")

    train = infer




class RvcBackend:
    """Real RVC (pinned commit 81eed5e, MIT) inference + training, in this isolated worker process.

    Inference runs in-process (weights_only loads only; torch>=2.6 default is weights_only=True and this worker never
    passes False). Training runs the upstream scripts through scripts/voice_rvc_launch.py (allow-listed, fixed args,
    no shell). F0 is RMVPE only (praat-parselmouth is stubbed out, it is GPL)."""
    name = "rvc"
    CHECKOUT = Path(__file__).resolve().parents[1] / "external" / "voice-rvc"
    LAUNCH = Path(__file__).resolve().parent / "voice_rvc_launch.py"
    SR_KEY = {40000: "40k", 48000: "48k"}

    def __init__(self) -> None:
        self._vc = None
        self._vc_key = None
        self._ready = False

    # ---- environment ----
    def _prepare(self) -> None:
        if self._ready:
            return
        # CUDA graphs made repeated inference differ (max diff 0.54 FS in qa/evidence/5090/audit/batchV_voice);
        # without them the output is bit-identical for the same seed, so determinism wins over speed.
        os.environ["RVC_CUDA_GRAPH"] = "0"
        base = models_dir() / "rvc"
        for rel, (size, sha) in DERIVED.items():
            f = base / rel
            if not f.is_file() or f.stat().st_size != size or sha256_file(f) != sha:
                raise WorkerError("WEIGHTS_UNVERIFIED", f"derived file {rel} missing or hash mismatch (scripts/convert_rvc_hubert.py)")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import voice_rvc_launch as L
        L.prepare_env()
        L.patch_hubert()
        self._ready = True

    def _run_script(self, args: list[str], work: Path, log: str, should_cancel=None) -> None:
        import subprocess
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        with open(work / log, "ab") as lf:
            p = subprocess.Popen([sys.executable, "-I", str(self.LAUNCH), *args], cwd=str(self.CHECKOUT), env=env,
                                 stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            while p.poll() is None:
                time.sleep(0.5)
        if p.returncode != 0:
            tail = (work / log).read_bytes()[-400:].decode("utf-8", "replace")
            raise WorkerError("ENGINE_CRASH", f"{args[0]} exited {p.returncode}: {tail.strip()[-200:]}")

    # ---- inference ----
    def _f0(self, audio16k):
        import numpy as np
        if not hasattr(self, "_rmvpe"):
            from infer.rmvpe import RMVPE
            self._rmvpe = RMVPE(str(models_dir() / "rvc" / "rmvpe.pt"), is_half=self._cfg.is_half, device=self._cfg.device)
        return np.asarray(self._rmvpe.infer_from_audio(audio16k, thred=0.03), dtype="float64")

    def infer(self, req: dict, work: Path) -> dict:
        import numpy as np
        import soundfile as sf
        import torch
        self._prepare()
        t0 = time.time()
        inp = resolve_in(work, safe_name(req.get("input"), "input"))
        mdl = resolve_in(work, safe_name(req.get("model"), "model"))
        idx_name = req.get("index")
        idx = resolve_in(work, safe_name(idx_name, "index")) if idx_name else None
        out = resolve_in(work, safe_name(req.get("output"), "output"))
        pitch = req.get("pitch", 0)
        rate = float(req.get("index_rate", 0.5))
        protect = float(req.get("protect", 0.33))
        rms = float(req.get("rms_mix_rate", 1.0))
        if not isinstance(pitch, int) or isinstance(pitch, bool) or not -24 <= pitch <= 24:
            raise WorkerError("INVALID_INPUT", "pitch must be an integer within +-24 semitones")
        if not (0 <= rate <= 1 and 0 <= protect <= 0.5 and 0 <= rms <= 1):
            raise WorkerError("INVALID_INPUT", "index_rate/protect/rms_mix_rate out of range")
        if rate > 0 and (idx is None or not idx.is_file()):
            raise WorkerError("MODEL_MISSING", "index file required when index_rate > 0")
        ps = req.get("preview_seconds")
        if ps is not None:
            data, sr = sf.read(str(inp), always_2d=True)
            n = int(float(ps) * sr)
            trimmed = work / "preview_in.wav"
            sf.write(str(trimmed), data[:n], sr)
            inp = trimmed
        os.environ["weight_root"] = str(work)
        torch.manual_seed(int(req.get("seed", 1234)))
        np.random.seed(int(req.get("seed", 1234)))
        from configs.config import Config
        from infer.vc.modules import VC
        argv, sys.argv = sys.argv, [sys.argv[0]]
        try:
            cfg = Config()
        finally:
            sys.argv = argv
        self._cfg = cfg
        key = (str(mdl), mdl.stat().st_mtime_ns)
        if self._vc is None or self._vc_key != key:
            self._vc = VC(cfg)
            self._vc.get_vc(mdl.name)
            self._vc_key = key
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        status, res = self._vc.vc_single(int(req.get("speaker_id", 0)), str(inp), pitch, "rmvpe",
                                         str(idx) if idx else "", rate, 0, rms, protect)
        if not res or res[0] is None or res[1] is None:
            raise WorkerError("ENGINE_CRASH", "RVC inference failed")
        sr_out, audio = res
        sf.write(str(out), audio, sr_out, subtype="PCM_16")
        t2 = time.time()
        # pitch trace (VOX-010): RMVPE F0 of the source and of the output, 10 ms frames, shifted by the requested pitch
        import librosa
        src16 = librosa.load(str(inp), sr=16000, mono=True)[0].astype("float32")
        out16 = librosa.resample(np.asarray(audio, dtype="float32") / 32768.0 if audio.dtype == np.int16 else audio.astype("float32"),
                                 orig_sr=sr_out, target_sr=16000)
        fs, fo = self._f0(src16), self._f0(out16)
        n = min(len(fs), len(fo))
        fs, fo = fs[:n] * 2 ** (pitch / 12), fo[:n]
        both = (fs > 0) & (fo > 0)
        cents = 1200 * np.log2(fo[both] / fs[both]) if both.any() else np.array([])
        stats = {"frames": int(n), "src_voiced": int((fs > 0).sum()), "out_voiced": int((fo > 0).sum()),
                 "both_voiced": int(both.sum()),
                 "median_abs_cents_error": float(np.median(np.abs(cents))) if cents.size else None,
                 "p90_abs_cents_error": float(np.percentile(np.abs(cents), 90)) if cents.size else None,
                 "frames_within_50_cents": float((np.abs(cents) <= 50).mean()) if cents.size else None}
        trace = work / (out.stem + ".f0.json")
        trace.write_text(json.dumps({"hop_s": 0.01, "method": "rmvpe", "pitch_shift_semitones": pitch,
                                     "source_f0_hz_shifted": [round(float(x), 1) for x in fs],
                                     "output_f0_hz": [round(float(x), 1) for x in fo], "stats": stats}))
        return {"label": "rvc-real", "counts_as_ai": True, "output": out.name, "pitch_trace": trace.name,
                "sample_rate": int(sr_out), "f0_tracking": stats, "timings_s": {"load": round(t1 - t0, 2), "convert": round(t2 - t1, 2)},
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
                "device": str(cfg.device), "half": bool(cfg.is_half), "engine": f"rvc@{PINNED_SHA[:12]} torch {torch.__version__}"}

    # ---- training ----
    def train(self, req: dict, work: Path) -> dict:
        import shutil
        import numpy as np
        import soundfile as sf
        self._prepare()
        names = req.get("train_files")
        if not isinstance(names, list) or not names or len(names) > 400:
            raise WorkerError("INVALID_INPUT", "train_files must be a non-empty list of file names")
        files = [resolve_in(work, safe_name(n, "train file")) for n in names]
        epochs, sr = req.get("epochs", 20), req.get("sample_rate", 40000)
        bs = req.get("batch_size", 8)
        if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= 1000 or sr not in self.SR_KEY or \
                not isinstance(bs, int) or isinstance(bs, bool) or not 1 <= bs <= 32:
            raise WorkerError("INVALID_INPUT", "epochs 1-1000, sample_rate 40000/48000, batch_size 1-32")
        if sr != 40000:
            raise WorkerError("NOT_AVAILABLE", "only the 40 kHz pretrained base is installed (48 kHz pair not approved)")
        exp = "l23_" + hashlib.sha256(str(work.resolve()).encode()).hexdigest()[:10]  # same rule in voice_runtime (cleanup)
        ckdir = self.CHECKOUT / "logs" / exp
        ckdir.mkdir(parents=True, exist_ok=True)
        data_dir = work / "trainset"
        data_dir.mkdir(exist_ok=True)
        for f in files:
            shutil.copyfile(f, data_dir / f.name)
        try:
            return self._train_steps(exp, ckdir, data_dir, work, sr, epochs, bs)
        finally:  # never leave experiment folders or weights in the (ignored) checkout
            shutil.rmtree(ckdir, ignore_errors=True)
            for q in (self.CHECKOUT / "assets" / "weights").glob(f"{exp}*.pth"):
                q.unlink(missing_ok=True)

    def _train_steps(self, exp: str, ckdir: Path, data_dir: Path, work: Path, sr: int, epochs: int, bs: int) -> dict:
        import shutil
        import soundfile as sf
        t0 = time.time()
        models = models_dir() / "rvc"
        self._run_script(["train/preprocess.py", str(data_dir), str(sr), "2", str(ckdir), "False", "3.7"], work, "preprocess.log")
        self._run_script(["train/dataset/extract_f0.py", "cuda", "1", "0", "0", str(ckdir), "True"], work, "f0.log")
        self._run_script(["train/dataset/extract_hubert_feature.py", "cuda", "1", "0", "0", str(ckdir), "v2", "True"], work, "feat.log")
        t_feat = time.time()
        gt = ckdir / "0_gt_wavs"
        ids = sorted(p.stem for p in gt.glob("*.wav"))
        feat_ok = [i for i in ids if (ckdir / "3_feature768" / f"{i}.npy").is_file() and (ckdir / "2a_f0" / f"{i}.wav.npy").is_file()
                   and (ckdir / "2b-f0nsf" / f"{i}.wav.npy").is_file()]
        if not feat_ok:
            raise WorkerError("QC_FAILED", "no usable training slices after preprocessing")
        lines = [f"{(gt / (i + '.wav')).as_posix()}|{(ckdir / '3_feature768' / (i + '.npy')).as_posix()}|"
                 f"{(ckdir / '2a_f0' / (i + '.wav.npy')).as_posix()}|{(ckdir / '2b-f0nsf' / (i + '.wav.npy')).as_posix()}|0"
                 for i in feat_ok]
        (ckdir / "filelist.txt").write_text("\n".join(lines), encoding="utf-8")
        shutil.copyfile(self.CHECKOUT / "configs" / "v1" / "40k.json", ckdir / "config.json")
        pg, pd = models / "pretrained_v2" / "f0G40k.pth", models / "pretrained_v2" / "f0D40k.pth"
        self._run_script(["train/train.py", "-e", exp, "-sr", "40k", "-f0", "1", "-bs", str(bs), "-g", "0", "-te", str(epochs),
                          "-se", str(epochs), "-pg", str(pg), "-pd", str(pd), "-l", "1", "-c", "0", "-sw", "1", "-v", "v2"],
                         work, "train.log")
        t_train = time.time()
        self._run_script(["train/train_index.py", exp, "v2", str(work / "idx_out"), "4", "single"], work, "index.log")
        t_idx = time.time()
        pth = sorted((self.CHECKOUT / "assets" / "weights").glob(f"{exp}*.pth"), key=lambda p: p.stat().st_mtime)
        added = sorted(ckdir.glob("added_*.index"), key=lambda p: p.stat().st_mtime)
        if not pth or not added:
            raise WorkerError("ENGINE_CRASH", "training produced no model/index")
        shutil.copyfile(pth[-1], work / "model.pth")
        shutil.copyfile(added[-1], work / "model.index")
        for log in (ckdir / "train.log",):
            if log.is_file():
                shutil.copyfile(log, work / "upstream_train.log")
        slice_s = sum(sf.info(str(gt / (i + ".wav"))).duration for i in feat_ok)
        return {"label": "rvc-real", "counts_as_ai": True, "model": "model.pth", "index": "model.index",
                "validation": {"slices": len(feat_ok), "slice_seconds": round(slice_s, 1), "epochs": epochs, "sample_rate": sr,
                               "version": "v2", "f0": "rmvpe"},
                "timings_s": {"preprocess_features": round(t_feat - t0, 1), "train": round(t_train - t_feat, 1),
                              "index": round(t_idx - t_train, 1)},
                "engine": f"rvc@{PINNED_SHA[:12]}"}


class Worker:
    def __init__(self, work_dir: Optional[Path], backend: Any = None, loader: Optional[Callable[..., Any]] = None):
        self.work = work_dir
        self.backend = backend or DisabledBackend()
        self.loader = loader
        self.is_stub = isinstance(self.backend, StubBackend)

    def gate(self) -> None:
        if not owner_approved():
            raise WorkerError("NOT_APPROVED", "owner approval record for rvc is missing")
        problems = verify_weights()
        if problems:
            raise WorkerError("WEIGHTS_UNVERIFIED", "; ".join(problems))
        if self.work is None or not self.work.is_dir():
            raise WorkerError("INVALID_INPUT", "no job work dir")

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        if op == "hello":
            return {"protocol": PROTOCOL, "runtime": "rvc", "pinned_sha": PINNED_SHA, "backend": self.backend.name,
                    "stub": self.is_stub, "approved": owner_approved(), "weights_only_enforced": True}
        if op == "shutdown":
            return {"bye": True}
        if op == "verify":
            return {"approved": owner_approved(), "problems": verify_weights()}
        if op in ("infer", "train"):
            if not self.is_stub:
                self.gate()
            elif self.work is None or not self.work.is_dir():
                raise WorkerError("INVALID_INPUT", "no job work dir")
            for k in ("input", "model"):
                if k in req:
                    safe_name(req[k], k)
            if "model_sha256" in req and not HEX_RE.match(str(req["model_sha256"])):
                raise WorkerError("INVALID_INPUT", "model_sha256 must be 64 lowercase hex characters")
            if req.get("model") and not self.is_stub:
                mp = resolve_in(self.work, req["model"])  # the adapter copies the hash-recorded model into the job dir
                if not mp.is_file() or sha256_file(mp) != req.get("model_sha256"):
                    raise WorkerError("WEIGHTS_UNVERIFIED", "app-trained model missing or hash differs from its record")
                load_checkpoint(mp, self.loader)
            return getattr(self.backend, op)(req, self.work)
        raise WorkerError("INVALID_INPUT", "unknown op")

    def serve(self, rin, rout) -> None:
        for line in rin:
            line = line.strip()
            if not line:
                continue
            rid = None
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise WorkerError("INVALID_INPUT", "request must be an object")
                rid = req.get("id")
                reply = {"id": rid, "ok": True, **self.handle(req)}
            except WorkerError as e:
                reply = {"id": rid, "ok": False, "code": e.code, "message": e.message}
            except ValueError:
                reply = {"id": rid, "ok": False, "code": "INVALID_INPUT", "message": "not JSON"}
            except Exception as e:  # never leak paths/tracebacks to the parent (stderr only, for the job log)
                import traceback
                traceback.print_exc(file=sys.stderr)
                reply = {"id": rid, "ok": False, "code": "ENGINE_CRASH", "message": type(e).__name__}
            rout.write(json.dumps(reply) + "\n")
            rout.flush()
            if reply.get("bye"):
                break


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", help="job work folder created by the backend")
    ap.add_argument("--stub", action="store_true", help="protocol tests only; needs L23_RVC_WORKER_TEST_STUB=1")
    a = ap.parse_args(argv)
    block_network()
    backend = None
    if a.stub:
        if os.environ.get("L23_RVC_WORKER_TEST_STUB") != "1":
            sys.stderr.write("stub backend refused\n")
            return 2
        backend = StubBackend()
    if backend is None:
        backend = RvcBackend()  # production: the real, gated RVC backend (the gates run in Worker.gate before any op)
    proto_out, sys.stdout = sys.stdout, sys.stderr  # upstream code prints; stdout is reserved for protocol JSON
    Worker(Path(a.work_dir) if a.work_dir else None, backend).serve(sys.stdin, proto_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
