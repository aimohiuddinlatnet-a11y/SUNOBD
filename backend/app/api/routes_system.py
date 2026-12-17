"""The header's memory meters (app/sysinfo.py) and which optional parts are installed (app/features.py)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter

from .. import features, stems, sysinfo
from ..config import LOG_DIR
from ..sfx_cpu import sampler
from ..orchestrator.manager import manager

router = APIRouter(prefix="/api/system")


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


@router.get("/gpu-probe")
async def gpu_probe() -> dict:
    return await asyncio.to_thread(read_gpu_probe)
