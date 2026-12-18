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
  * the real RVC inference is NOT wired yet: after all gates pass, `infer`/`train` answer INFERENCE_NOT_WIRED.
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

    socket.socket = _no  # type: ignore[assignment,misc]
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
                mp = resolve_in(models_dir() / "rvc" / "user", req["model"])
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
            except Exception as e:  # never leak paths/tracebacks to the parent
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
    Worker(Path(a.work_dir) if a.work_dir else None, backend).serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
