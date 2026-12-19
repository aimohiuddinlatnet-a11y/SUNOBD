"""Auxiliary speech models behind the pinned model manager: Whisper base (ASR + word timestamps) and a wav2vec2 CTC
forced aligner (English letters). Runs only from hash-verified pack folders (see model_manager.PACKS), offline, in a
subprocess using the ACE-Step venv (torch + transformers). No arbitrary model or path is accepted: pack ids are fixed.

Honest limits (shown to the user): the aligner places English/Latin letters only; Bengali or other scripts are reported
as not aligned (never guessed). Whisper base is a small model: its transcript of sung vocals is an estimate.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from . import config, model_manager

ASR_PACK = "asr_whisper_base"
ASR_PACK_LARGE = "asr_whisper_large_v3"
ALIGN_PACK = "align_wav2vec2_en"
ALIGN_PACK_BN = "align_wav2vec2_bn"
ASR_MODELS = {"base": ASR_PACK, "large-v3": ASR_PACK_LARGE}  # fixed ids only: no caller-supplied model path or name
ALIGN_LANGS = {"en": ALIGN_PACK, "bn": ALIGN_PACK_BN}
WORKER = Path(__file__).with_name("aux_worker.py")
_verified: dict[str, tuple] = {}


class AuxModelError(RuntimeError):
    pass


def _manager() -> model_manager.ModelManager:
    from .api import routes_models

    return routes_models.get_manager()


def _signature(pack_id: str) -> tuple:
    tgt = _manager().target(pack_id)
    return tuple((e["path"], p.stat().st_size, p.stat().st_mtime_ns) if (p := tgt / e["path"]).is_file() else (e["path"], 0, 0)
                 for e in model_manager.active_files(model_manager.PACKS[pack_id]))


def pack_dir_verified(pack_id: str) -> Path:
    """The pack folder, after every file matched the pinned size + sha256 (re-hashed only if a file changed)."""
    mgr = _manager()
    sig = _signature(pack_id)
    if _verified.get(pack_id) != sig:
        bad = mgr.verify(pack_id)
        if bad:
            raise AuxModelError(f"{pack_id} is not installed or failed verification ({bad}); install it from Model packs "
                                "(needs the owner's approval)")
        _verified[pack_id] = sig
    return mgr.target(pack_id)


def status() -> dict[str, Any]:
    out = {}
    for pid in (ASR_PACK, ASR_PACK_LARGE, ALIGN_PACK, ALIGN_PACK_BN):
        try:
            pack_dir_verified(pid)
            out[pid] = {"installed": True, "verified": True}
        except AuxModelError as exc:
            out[pid] = {"installed": False, "verified": False, "reason": str(exc)}
    return out


def python_exe() -> Path:
    sub = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    return Path(config.ACE_STEP_DIR) / ".venv" / sub


def _run(req: dict, timeout: float) -> dict:
    py = python_exe()
    if not py.is_file():
        raise AuxModelError("the speech-model runtime (ACE-Step venv with torch + transformers) is not installed")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONIOENCODING": "utf-8"})
    with tempfile.TemporaryDirectory(prefix="l23_aux_") as td:
        rq = Path(td) / "req.json"
        rq.write_text(json.dumps(req), encoding="utf-8")
        try:
            cp = subprocess.run([str(py), "-I", str(WORKER), str(rq)], capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, env=env, cwd=td)
        except subprocess.TimeoutExpired as exc:
            raise AuxModelError(f"timed out after {timeout:.0f} s") from exc
    last = [ln for ln in cp.stdout.splitlines() if ln.startswith("{")]
    if not last:
        raise AuxModelError(f"worker produced no result (exit {cp.returncode}): {cp.stderr[-600:]}")
    res = json.loads(last[-1])
    if not res.get("ok"):
        raise AuxModelError(res.get("error", "failed"))
    return res


def transcribe(audio: Path, language: Optional[str] = None, device: str = "auto", timeout: float = 900, model: str = "base") -> dict:
    """`model`: 'base' (default) or 'large-v3' (owner-approved 2026-12-19). A pack that is not installed is an error, never a fallback."""
    if model not in ASR_MODELS:
        raise AuxModelError(f"model must be one of {sorted(ASR_MODELS)}")
    pack = ASR_MODELS[model]
    d = pack_dir_verified(pack)
    res = _run({"task": "transcribe", "audio": str(audio), "model_dir": str(d), "language": language, "device": device}, timeout)
    res["model"] = {"pack": pack, "revision": model_manager.PACKS[pack]["revision"]}
    return res


def align(audio: Path, lyric_lines: list[str], device: str = "auto", timeout: float = 900, language: str = "en") -> dict:
    """`language`: 'en' (Latin letters, wav2vec2-base-960h) or 'bn' (Bengali script, XLS-R 300M Bengali CTC). Never a fallback to the other."""
    if language not in ALIGN_LANGS:
        raise AuxModelError(f"language must be one of {sorted(ALIGN_LANGS)}")
    pack = ALIGN_LANGS[language]
    d = pack_dir_verified(pack)
    res = _run({"task": "align", "audio": str(audio), "model_dir": str(d), "lyrics": lyric_lines, "device": device,
                "script": "bn" if language == "bn" else "latin"}, timeout)
    res["model"] = {"pack": pack, "revision": model_manager.PACKS[pack]["revision"]}
    res["language"] = language
    return res


def lyric_language(lines: list[str]) -> str:
    """'bn' when most letters of the lyrics are Bengali script, else 'en'."""
    bn = sum(1 for ln in lines for ch in ln if "\u0980" <= ch <= "\u09ff")
    latin = sum(1 for ln in lines for ch in ln if ch.isascii() and ch.isalpha())
    return "bn" if bn > latin else "en"


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on lower-cased letters/digits (for lyric-preservation checks)."""
    import re

    r = re.findall(r"[\w']+", reference.lower())
    h = re.findall(r"[\w']+", hypothesis.lower())
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev = cur
    return d[len(h)] / len(r)
