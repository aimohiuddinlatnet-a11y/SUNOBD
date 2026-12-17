"""Explicit GPU selection check (audit D-007 / GPU-021).

The device of an engine comes from its env (ACE_STEP_DEVICE, YUE2_DEVICE, ...) and becomes CUDA_VISIBLE_DEVICES. A value
that names no GPU in nvidia-smi used to start the engine as "running" and fail later or on another device. It is now
refused at the engine start, with the GPUs that exist. Nothing is probed at import time.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Optional

from .l23.errors import ErrorCode, L23Error

NVSMI_TIMEOUT_S = 10


def list_gpus() -> Optional[list[tuple[str, str]]]:
    """[(index, uuid)] from nvidia-smi, or None when it is missing or did not answer."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=NVSMI_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    gpus = []
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1]:
            gpus.append((parts[0], parts[1]))
    return gpus


def device_error(value: Optional[str], gpus: Optional[list[tuple[str, str]]] = None) -> Optional[str]:
    """None when the value is empty (the engine's default) or names a GPU listed by nvidia-smi; else the reason."""
    v = (value or "").strip()
    if not v:
        return None
    if gpus is None:
        gpus = list_gpus()
    if gpus is None:
        return f"'{v}' cannot be checked because nvidia-smi was not found or did not answer"
    listing = ", ".join(f"{idx} ({uuid})" for idx, uuid in gpus) or "none"
    if v.isdigit():
        if any(idx == v for idx, _ in gpus):
            return None
        return f"GPU index {v} is not one of the GPUs nvidia-smi lists: {listing}"
    if v.upper().startswith("GPU-"):
        if any(uuid.lower() == v.lower() for _, uuid in gpus):
            return None
        return f"GPU {v} is not one of the GPUs nvidia-smi lists: {listing}"
    return f"'{v}' is not a GPU index or a GPU-<uuid> listed by nvidia-smi ({listing})"


def require_device(engine: str, value: Optional[str]) -> None:
    """Raises GPU_DEVICE_INVALID for a configured device that does not exist. An empty value passes."""
    reason = device_error(value)
    if reason:
        raise L23Error(ErrorCode.GPU_DEVICE_INVALID, f"{engine} device setting rejected: {reason}")
