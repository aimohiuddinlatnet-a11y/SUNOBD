"""GPU detection and compatibility gating (SYS-004, GPU-021).

`gpus()` lists what nvidia-smi reports. `assess()` turns a GPU + the recorded installer probe (logs/cuda-probe.json)
into a verdict. Phase 01 supports exactly one target: an RTX 5090 (Blackwell, compute capability 12.0 / sm_120) with a
PyTorch build that contains sm_120 kernels. Anything else is reported with its real capabilities and a refusal message;
there is never a silent CPU fallback and a device that is not listed is refused (app/gpu_select.py).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from . import gpu_select

FIELDS = "index,name,uuid,compute_cap,memory.total,driver_version"


def parse(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6 or not p[0].isdigit():
            continue
        try:
            mem = int(float(p[4].split()[0]))
        except (ValueError, IndexError):
            mem = None
        out.append({"index": p[0], "name": p[1], "uuid": p[2], "compute_cap": p[3], "vram_mib": mem, "driver": p[5]})
    return out


def gpus() -> Optional[list[dict]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, f"--query-gpu={FIELDS}", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse(r.stdout) if r.returncode == 0 else None


def assess(gpu: dict, probe: Optional[dict] = None) -> dict:
    """Verdict for one GPU. `probe` is the read_gpu_probe() dict (status/arch/kernel_ran) or None."""
    cc = gpu.get("compute_cap") or ""
    name = gpu.get("name") or ""
    is_5090 = "5090" in name and cc == "12.0"
    reasons: list[str] = []
    if not is_5090:
        if cc and cc != "12.0":
            reasons.append(f"{name} (compute capability {cc}) is not the Phase 01 target: only the RTX 5090 (sm_120) is qualified; "
                           "other GPUs are deferred to a later phase and are not used silently")
        else:
            reasons.append(f"{name or 'this GPU'} is not an RTX 5090; Phase 01 qualifies only the RTX 5090")
    if (gpu.get("vram_mib") or 0) and gpu["vram_mib"] < 30000 and is_5090:
        reasons.append("less VRAM than a 5090 should report; check the driver")
    probe_status = (probe or {}).get("status", "not_probed")
    if probe is not None and probe_status not in ("ok", "not_probed"):
        reasons.append(f"the installer's CUDA probe says {probe_status}: {probe.get('message') or 'no detail'}; "
                       "the PyTorch build may lack sm_120 kernels, so GPU engines are refused rather than falling back to CPU")
    elif probe is not None and probe.get("arch") and "120" not in str(probe.get("arch")) and is_5090:
        reasons.append(f"the installed PyTorch reports arch {probe['arch']} without sm_120")
    supported = not reasons
    return {"supported": supported, "target": "RTX 5090 / sm_120", "probe_status": probe_status,
            "message": "RTX 5090 with an sm_120 kernel probe: supported." if supported and probe_status == "ok" else
                       ("RTX 5090 detected; the sm_120 kernel probe has not been recorded yet (it runs during setup)." if supported else "; ".join(reasons)),
            "refusal": None if supported else "GPU_INCOMPATIBLE", "cpu_fallback": False}


def report(probe: Optional[dict] = None) -> dict:
    found = gpus()
    if found is None:
        return {"detected": False, "gpus": [], "selected": None,
                "message": "nvidia-smi was not found or did not answer; no GPU engine can start and nothing falls back to CPU silently.",
                "preference": preference(), "fallback": fallback_preference(), "active_fallbacks": dict(_ACTIVE_FALLBACKS)}
    rows = [{**g, "assessment": assess(g, probe)} for g in found]
    return {"detected": bool(rows), "gpus": rows, "preference": preference(), "fallback": fallback_preference(),
            "active_fallbacks": dict(_ACTIVE_FALLBACKS),
            "any_supported": any(r["assessment"]["supported"] for r in rows), "probe": probe}


def _pref_file() -> Path:
    base = os.environ.get("REMIQORA_DATA_DIR") or str(Path(__file__).resolve().parent.parent / "data")
    return Path(base) / "gpu_device.json"


def _read_pref() -> dict:
    try:
        d = json.loads(_pref_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def preference() -> str:
    return str(_read_pref().get("device") or "")


def fallback_preference() -> str:
    """The explicit fallback GPU the owner chose (GPU-021): used ONLY when the chosen GPU is not present at engine start."""
    return str(_read_pref().get("fallback") or "")


def _same_gpu(a: str, b: str, listing: Optional[list[tuple[str, str]]]) -> bool:
    """Same physical GPU whether spelled as index or GPU-<uuid>."""
    rows = listing if listing is not None else (gpu_select.list_gpus() or [])
    def uid(v: str) -> str:
        v = v.strip().lower()
        return next((u.lower() for i, u in rows if i == v or u.lower() == v), v)
    return uid(a) == uid(b)


def set_preference(device: str, listing: Optional[list[tuple[str, str]]] = None, fallback: Optional[str] = None) -> dict:
    """Validate against nvidia-smi (bogus device -> error text) and persist; '' clears. Takes effect after restart.
    `fallback` (None = keep the saved one, '' = clear) is the explicit compatible fallback GPU; it is validated the same way
    and must differ from the main device. There is never a CPU fallback."""
    device = (device or "").strip()
    why = gpu_select.device_error(device, listing)
    if why:
        return {"ok": False, "error": why}
    fb = fallback_preference() if fallback is None else (fallback or "").strip()
    if fallback is None and fb and device and _same_gpu(fb, device, listing):
        fb = ""  # the saved fallback became the chosen GPU: a GPU cannot be its own fallback
    if fallback is not None and fb:
        why = gpu_select.device_error(fb, listing)
        if why:
            return {"ok": False, "error": f"fallback: {why}"}
        if device and _same_gpu(fb, device, listing):
            return {"ok": False, "error": "fallback: the fallback GPU must be a different GPU than the chosen one"}
    f = _pref_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"device": device, "fallback": fb}), encoding="utf-8")
    return {"ok": True, "device": device, "fallback": fb, "restart_required": True}


_ACTIVE_FALLBACKS: dict[str, dict] = {}


def resolve_device(engine: str, value: Optional[str], listing: Optional[list[tuple[str, str]]] = None,
                   details: Optional[list[dict]] = None) -> str:
    """The device an engine starts on. A configured device that nvidia-smi lists is used as is. A device that is NOT listed is
    refused (GPU_DEVICE_INVALID) unless the owner saved an explicit fallback GPU that is listed AND qualified (assess ->
    supported); then that GPU is used, recorded in active_fallbacks (shown in Settings) - never silently, never CPU."""
    from .l23.errors import ErrorCode, L23Error
    reason = gpu_select.device_error(value, listing)
    if not reason:
        _ACTIVE_FALLBACKS.pop(engine, None)
        return (value or "").strip()
    fb = fallback_preference()
    if not fb:
        raise L23Error(ErrorCode.GPU_DEVICE_INVALID, f"{engine} device setting rejected: {reason}")
    fb_reason = gpu_select.device_error(fb, listing)
    if fb_reason:
        raise L23Error(ErrorCode.GPU_DEVICE_INVALID, f"{engine} device setting rejected: {reason}; the saved fallback GPU is not usable either: {fb_reason}")
    found = details if details is not None else (gpus() or [])
    row = next((g for g in found if g["index"] == fb or g["uuid"].lower() == fb.lower()), None)
    if row is None or not assess(row)["supported"]:
        raise L23Error(ErrorCode.GPU_INCOMPATIBLE, f"{engine} device setting rejected: {reason}; the saved fallback GPU {fb} is not a qualified GPU "
                       "(Phase 01: RTX 5090 / sm_120), so it is not used. No CPU fallback.")
    _ACTIVE_FALLBACKS[engine] = {"wanted": (value or "").strip(), "used": fb, "reason": reason}
    return fb


BLOCKING = ("blocked", "no-cuda", "error")


def probe_refusal(log_dir=None) -> Optional[str]:
    """The reason GPU engines must not start, from the installer's recorded probe (logs/cuda-probe.json) when it says
    blocked / no-cuda / error; None when the probe passed, was never recorded (source/dev run) or is unreadable."""
    from .config import LOG_DIR
    try:
        data = json.loads((Path(log_dir if log_dir is not None else LOG_DIR) / "cuda-probe.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and str(data.get("status")) in BLOCKING:
        return f"{data.get('message') or data.get('status')} (probe: {data.get('code') or data.get('status')}). No CPU fallback is used."
    return None


def require_compatible(engine: str) -> None:
    from .l23.errors import ErrorCode, L23Error
    why = probe_refusal()
    if why:
        raise L23Error(ErrorCode.GPU_INCOMPATIBLE, f"{engine} was not started: {why}")
