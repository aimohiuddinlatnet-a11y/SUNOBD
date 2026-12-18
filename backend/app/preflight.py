"""Actual VRAM / RAM / disk admission before a generation job (GPU-009).

A job is refused with a clear, structured message when the machine cannot run it: not enough free video memory (what is
free now, counting what this app's own engines hold, because switching engine frees it), free system RAM, or free disk
space where the audio is saved. The per-engine needs below are conservative planning estimates (GiB), not measurements;
they can be overridden with REMIQORA_PREFLIGHT_<ENGINE>_VRAM_GB / _RAM_GB / _DISK_GB, and the whole check turned off
with REMIQORA_PREFLIGHT=off (e.g. a headless CI box). Everything measured (free VRAM, RAM, disk) is read live.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

from . import sysinfo

GIB = 1024 ** 3
# engine -> (vram GiB, ram GiB, disk GiB for the output + scratch)
NEEDS: dict[str, tuple[float, float, float]] = {
    "ace_step": (8.0, 8.0, 1.0),
    "ace_music": (10.0, 10.0, 1.0),
    "yue2": (16.0, 16.0, 2.0),
    "stable_audio": (6.0, 8.0, 1.0),
}
DEFAULT_NEED = (8.0, 8.0, 1.0)


def enabled() -> bool:
    return os.environ.get("REMIQORA_PREFLIGHT", "on").strip().lower() not in ("off", "0", "false", "no")


def needs(engine: str) -> dict[str, float]:
    vram, ram, disk = NEEDS.get(engine, DEFAULT_NEED)
    key = engine.upper()
    for name, default in (("VRAM", vram), ("RAM", ram), ("DISK", disk)):
        raw = os.environ.get(f"REMIQORA_PREFLIGHT_{key}_{name}_GB")
        if raw:
            try:
                default = float(raw)
            except ValueError:
                pass
        if name == "VRAM":
            vram = default
        elif name == "RAM":
            ram = default
        else:
            disk = default
    return {"vram_gb": vram, "ram_gb": ram, "disk_gb": disk}


def _own_vram_bytes() -> int:
    """Video memory the app's own engines hold now (it is freed when another engine is switched in)."""
    try:
        from .orchestrator.manager import manager
        groups = manager.process_pids()
        snap = sysinfo.snapshot(groups)
        return int(sum(h["bytes"] for h in snap.get("vram_by", []) if h["key"] not in ("other", "backend")))
    except Exception:  # noqa: BLE001 - unknown: count nothing (the safe side)
        return 0


def _gb(n: float) -> str:
    return f"{n / GIB:.1f} GB"


def check(engine: str, *, output_dir: Optional[Path] = None, gpu_fn: Callable[[], Optional[dict]] = None,
          ram_fn: Callable[[], Optional[dict]] = None, disk_fn: Callable[[Path], Optional[int]] = None,
          own_vram_fn: Callable[[], int] = None) -> dict[str, Any]:
    """{ok, engine, needs, have, problems[{kind, need_bytes, have_bytes, message}]}. The *_fn arguments are the probes
    (replaceable in tests so an 8 GB card or a full disk can be simulated)."""
    need = needs(engine)
    gpu = (gpu_fn or sysinfo.gpu)()
    ram = (ram_fn or sysinfo.ram)()
    if output_dir is None:
        from . import db
        output_dir = db.FILES_DIR
    if disk_fn is None:
        def disk_fn(p: Path) -> Optional[int]:  # noqa: E306
            q = p
            while not q.exists() and q.parent != q:
                q = q.parent
            try:
                return shutil.disk_usage(q).free
            except OSError:
                return None
    free_disk = disk_fn(output_dir)
    problems: list[dict[str, Any]] = []
    have: dict[str, Optional[int]] = {"vram_free": None, "vram_total": None, "ram_free": None, "disk_free": free_disk}
    if gpu is not None:
        free_vram = gpu["total"] - gpu["used"]
        have["vram_total"] = gpu["total"]
        want = int(need["vram_gb"] * GIB)
        if free_vram < want:  # slow path: credit what this app's own engines hold
            free_vram += (own_vram_fn or _own_vram_bytes)()
        have["vram_free"] = free_vram
        if free_vram < want:
            problems.append({"kind": "vram", "need_bytes": want, "have_bytes": free_vram, "message": (
                f"Not enough free video memory for {engine}: it needs about {_gb(want)}, {_gb(max(free_vram, 0))} is free "
                f"on {gpu.get('name', 'the GPU')}. Close other GPU programs or pick a lighter engine/model.")})
    if ram is not None:
        free_ram = ram["total"] - ram["used"]
        have["ram_free"] = free_ram
        want = int(need["ram_gb"] * GIB)
        if free_ram < want:
            problems.append({"kind": "ram", "need_bytes": want, "have_bytes": free_ram, "message": (
                f"Not enough free system memory for {engine}: it needs about {_gb(want)}, {_gb(max(free_ram, 0))} is free. "
                f"Close other programs and try again.")})
    if free_disk is not None:
        want = int(need["disk_gb"] * GIB)
        if free_disk < want:
            problems.append({"kind": "disk", "need_bytes": want, "have_bytes": free_disk, "message": (
                f"Not enough free disk space where the music is saved: about {_gb(want)} is needed, {_gb(free_disk)} is "
                f"free. Free some space or move the Generated music folder in Settings.")})
    return {"ok": not problems, "engine": engine, "needs": need, "have": have, "problems": problems,
            "gpu": gpu.get("name") if gpu else None}


class ResourcesInsufficient(RuntimeError):
    """Raised by require(); carries the structured report."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__(" ".join(p["message"] for p in report["problems"]))


def require(engine: str, **kw: Any) -> dict[str, Any]:
    if not enabled():
        return {"ok": True, "skipped": True, "engine": engine, "problems": []}
    report = check(engine, **kw)
    if not report["ok"]:
        raise ResourcesInsufficient(report)
    return report
