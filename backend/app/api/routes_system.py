"""The header's memory meters (app/sysinfo.py) and which optional parts are installed (app/features.py)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from typing import Optional

from fastapi import APIRouter, Header
from pydantic import BaseModel

from ..l23 import trust
from ..l23.errors import ErrorCode, L23Error

from .. import egress, features, gpu_compat, stems, sysinfo
from ..config import LOG_DIR
from ..sfx_cpu import sampler
from ..orchestrator.manager import manager

router = APIRouter(prefix="/api/system")


@router.get("/about")
async def about() -> dict:
    """D-R8-3: how this build names itself. The desktop app passes L23_APP_VERSION / L23_RELEASE_LABEL (from its
    package.json: version + releaseStage); a source run reports null, never an invented label."""
    return {
        "app": "L23 Music Studio",
        "version": os.environ.get("L23_APP_VERSION") or None,
        "release_label": os.environ.get("L23_RELEASE_LABEL") or None,
    }


@router.get("/resources")
async def resources() -> dict:
    groups = manager.process_pids()
    demucs = stems.running_pids()
    if demucs:
        groups["demucs"] = demucs
    # the CPU sample server is Stable Audio too: its RAM counts there
    if sampler.pids():
        groups["stable_audio"] = [*groups.get("stable_audio", []), *sampler.pids()]
    # The per-process counters take ~1.5 s on Windows: off the event loop.
    return await asyncio.to_thread(sysinfo.snapshot, groups)


@router.get("/features")
async def installed_features() -> dict:
    return await asyncio.to_thread(features.snapshot)


def read_gpu_probe(log_dir=None) -> dict:
    """The desktop installer's sm_120/CUDA verdict (logs/cuda-probe.json), reported as recorded. When no probe has
    been recorded (a source/dev run, or setup not done) the answer is an honest `not_probed`, never a guess."""
    path = Path(log_dir if log_dir is not None else LOG_DIR) / "cuda-probe.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"status": "not_probed", "message": "No GPU probe has been recorded on this install."}
    if not isinstance(data, dict):
        return {"status": "not_probed", "message": "The recorded GPU probe is unreadable."}
    raw = data.get("raw") if isinstance(data.get("raw"), dict) else {}
    cap = raw.get("capability")
    return {
        "status": str(data.get("status") or "unknown"),
        "code": data.get("code"),
        "arch": data.get("arch"),
        "message": data.get("message"),
        "device": raw.get("device"),
        "vram_mib": raw.get("vram_mib"),
        "capability": f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) == 2 else None,
        "torch": raw.get("torch"),
        "torch_cuda": raw.get("torch_cuda"),
        "kernel_ran": raw.get("kernel_ran"),
    }


def _project_version(directory: Path) -> Optional[str]:
    """`version = "x.y.z"` of a project's pyproject.toml, or None."""
    import re
    try:
        text = (directory / "pyproject.toml").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else None


def _engine_versions() -> dict:
    """Engine versions and model revisions as installed (MCP-010 provenance). Read from the engine folders and the
    Hugging Face cache; nothing here starts an engine or touches the network. A field that cannot be read is None."""
    import hashlib
    from .. import engine_settings
    from ..config import ACE_STEP_DIR, DEMUCS_DIR
    out: dict = {}
    dit = engine_settings.get("ace_step").get("dit_model")
    rev = None
    cfg = Path(ACE_STEP_DIR) / "checkpoints" / str(dit) / "config.json"
    try:
        rev = "config.json sha256:" + hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
    except OSError:
        pass
    out["ace_step"] = {"engine_version": _project_version(Path(ACE_STEP_DIR)), "model": dit, "model_revision": rev}
    snap = None
    try:
        for folder in sorted(features._hf_hub_dir().glob("models--adefossez--HTDemucs/snapshots/*")):  # noqa: SLF001
            snap = folder.name
    except OSError:
        pass
    dem = None
    for d in sorted(Path(DEMUCS_DIR).glob(".venv/Lib/site-packages/demucs-*.dist-info")):
        dem = d.name[len("demucs-"):-len(".dist-info")]
    out["demucs"] = {"engine_version": dem or _project_version(Path(DEMUCS_DIR)), "model": engine_settings.get("demucs").get("model"),
                     "model_revision": f"hf snapshot {snap}" if snap else None}
    return out


@router.get("/engine-versions")
async def engine_versions() -> dict:
    return {"engines": await asyncio.to_thread(_engine_versions)}


@router.get("/gpu-probe")
async def gpu_probe() -> dict:
    return await asyncio.to_thread(read_gpu_probe)


class OfflineBody(BaseModel):
    offline: bool


class GpuDeviceBody(BaseModel):
    device: str = ""
    fallback: Optional[str] = None  # explicit fallback GPU (index or GPU-uuid); None keeps the saved one, "" clears it


@router.get("/offline")
async def offline_status() -> dict:
    return egress.status()


@router.put("/offline")
async def offline_set(body: OfflineBody, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    """Offline mode switch (SYS-003). Only the trusted UI flips it (MCP / other clients cannot re-enable the network)."""
    trust.require_trusted(x_ui, "changing Offline mode")
    egress.set_offline(body.offline)
    return egress.status()


@router.get("/gpus")
async def gpus() -> dict:
    """Detected GPUs with real capabilities and a per-GPU verdict (SYS-004). No silent CPU fallback."""
    return await asyncio.to_thread(lambda: gpu_compat.report(read_gpu_probe()))


@router.put("/gpu-device")
async def gpu_device(body: GpuDeviceBody, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    """Pick the local GPU by index or GPU-<uuid> (GPU-021). A device nvidia-smi does not list is refused (409)."""
    trust.require_trusted(x_ui, "choosing the GPU")
    r = await asyncio.to_thread(gpu_compat.set_preference, body.device, None, body.fallback)
    if not r["ok"]:
        raise L23Error(ErrorCode.GPU_DEVICE_INVALID, r["error"])
    return r
