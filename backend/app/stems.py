"""On-demand stem separation (Demucs) for a saved track.

Unlike ACE-Step/YuE2, Demucs isn't a persistent HTTP server tracked in
MODELS/OrchestratorState - it's a one-shot CLI job. This module keeps its own
tiny in-memory job registry and drives the subprocess directly.

Runs alongside whatever model (if any) is currently active, rather than
stopping it first: measured peak VRAM for a real separation is only ~1GB
above baseline (htdemucs is a small model), which comfortably coexists with
ACE-Step/YuE2 on this card - no need to evict the active model for this.
`_gpu_lock` below only serializes multiple *Demucs* jobs against each other
(so two simultaneous separations don't thrash the GPU scheduling each
other), independent of orchestrator.manager's model-switching lock.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from . import aproc, bg
from . import db, engine_settings
from .config import DEMUCS_DIR, DEMUCS_VENV, FFMPEG_BIN_DIR, LOG_DIR
from .orchestrator.process import tail_log

IS_WINDOWS = sys.platform == "win32"

STEM_NAMES = ("vocals", "drums", "bass", "other")
# htdemucs_6s adds two stems; the 4-stem taxonomy is what quick/advanced (htdemucs, htdemucs_ft) produce. No 12-stem claim.
SIX_STEM_NAMES = ("vocals", "drums", "bass", "guitar", "piano", "other")
DERIVED_NAMES = ("instrumental",)  # the sum of every non-vocal stem, written next to the stems (STEM-001)
SEPARATED_NAMES = tuple(dict.fromkeys((*STEM_NAMES, *SIX_STEM_NAMES)))
# quality choice -> the Demucs model it routes to (STU-030): quick = htdemucs; advanced = fine-tuned (about 4x slower);
# sixstem = htdemucs_6s. A model whose weights are not on this machine is refused with a reason, never silently swapped.
QUALITY_MODELS = {"quick": "htdemucs", "advanced": "htdemucs_ft", "sixstem": "htdemucs_6s"}

_gpu_lock = asyncio.Lock()

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


@dataclass
class StemJob:
    status: JobStatus
    error: Optional[str] = None
    proc: Optional[asyncio.subprocess.Process] = None
    cancel_requested: bool = False
    quality: str = "quick"
    model: str = "htdemucs"


_jobs: dict[int, StemJob] = {}


def running_pids() -> list[int]:
    """Root PIDs of the Demucs runs in flight (`uv run demucs`; the separation runs in its child)."""
    return [j.proc.pid for j in _jobs.values() if j.proc is not None and j.proc.returncode is None]


class StemError(ValueError):
    pass


def model_for(quality: str) -> str:
    """The Demucs model a quality choice routes to; raises StemError for an unknown quality or when the weights are
    not installed (a missing model is reported, not replaced by another one)."""
    if quality not in QUALITY_MODELS:
        raise StemError(f"unknown quality '{quality}' (quick / advanced / sixstem)")
    if quality == "quick":
        return engine_settings.get("demucs")["model"]  # the saved Settings choice (htdemucs by default); as before
    name = QUALITY_MODELS[quality]
    from . import features

    if not features.demucs_weights_installed(name):
        raise StemError(f"{name} weights are not installed on this machine; downloading them needs the owner's approval. "
                        "Use quick separation (htdemucs).")
    return name


async def start(track_id: int, *, force: bool = False, quality: str = "quick") -> StemJob:
    job = _jobs.get(track_id)
    if job and job.status in ("queued", "running"):
        return job
    if job and job.status == "done" and not force and getattr(job, "quality", "quick") == quality:  # another quality is a new run, never the old result
        return job
    model = model_for(quality)
    job = StemJob(status="queued", quality=quality, model=model)
    _jobs[track_id] = job
    bg.spawn(_run(track_id), name=f"demucs-{track_id}")
    return job


async def cancel(track_id: int) -> dict:
    job = _jobs.get(track_id)
    if job and job.status in ("queued", "running"):
        job.cancel_requested = True
        if job.proc is not None:
            await _kill_tree(job.proc)
    return status(track_id)


def is_active(track_id: int) -> bool:
    job = _jobs.get(track_id)
    return bool(job and job.status in ("queued", "running"))


def forget(track_id: int) -> None:
    """Drop any in-memory job record so status() falls back to the DB
    (used after deleting stems out from under a finished job)."""
    _jobs.pop(track_id, None)


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    # `uv run demucs ...` spawns demucs as a child process, so plain
    # terminate()/kill() on the "uv" process alone leaves the actual
    # GPU computation running. Mirrors ManagedProcess._force_kill().
    if IS_WINDOWS:
        killer = await aproc.create_subprocess_exec(
            "taskkill", "/PID", str(proc.pid), "/T", "/F",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def shutdown() -> None:
    """Backend shutdown: kills the Demucs runs in flight (their whole `uv run` trees) so none outlives the server."""
    for job in list(_jobs.values()):
        if job.status in ("queued", "running"):
            job.cancel_requested = True
            if job.proc is not None and job.proc.returncode is None:
                try:
                    await _kill_tree(job.proc)
                except Exception:  # noqa: BLE001 - shutting down: keep going with the others
                    pass


def status(track_id: int) -> dict:
    # A known job always wins over the DB: while a (re)run is in flight the
    # old stems_json may still point at files _run() is about to delete, so
    # trusting the DB here would misreport "done" for a cancelled/failed
    # redo. The DB is only consulted as a fallback once there's no job left
    # in memory (e.g. after a backend restart).
    job = _jobs.get(track_id)
    if job:
        return {"status": job.status, "error": job.error}
    row = db.get_track(track_id)
    if row and row["stems_json"]:
        return {"status": "done", "error": None}
    return {"status": "idle", "error": None}


async def _run(track_id: int) -> None:
    job = _jobs[track_id]
    log_name = f"demucs_{track_id}"
    try:
        async with _gpu_lock:
            if job.cancel_requested:
                job.status = "cancelled"
                return
            job.status = "running"

            row = db.get_track(track_id)
            if not row:
                job.status = "failed"
                job.error = "track not found"
                return
            audio_path = Path(row["audio_path"])
            out_dir = db.stems_dir(row["model"], track_id)
            shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            # Invalidate any previous run's stems_json now, since its files
            # were just deleted - the DB must never point at files that no
            # longer exist, even if this run itself fails or is cancelled.
            db.update_track_stems(track_id, None)

            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOG_DIR / f"{log_name}.log"
            env = os.environ.copy()
            env["PATH"] = f"{FFMPEG_BIN_DIR}{os.pathsep}{env.get('PATH', '')}"
            env.update(uv_env())
            if job.model in ("htdemucs_6s", "htdemucs_ft"):  # hash-verified pinned snapshot only: never let Demucs fetch a newer revision
                env["HF_HUB_OFFLINE"] = "1"

            with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
                proc = await aproc.create_subprocess_exec(
                    *demucs_argv(job.model, out_dir, audio_path),
                    cwd=str(DEMUCS_DIR),
                    env=env,
                    stdout=log_file,
                    stderr=asyncio.subprocess.STDOUT,
                )
                job.proc = proc
                returncode = await proc.wait()

            if job.cancel_requested:
                job.status = "cancelled"
                return
            if returncode != 0:
                job.status = "failed"
                job.error = f"demucs exited with code {returncode}\n{tail_log(log_name)}"
                return

            stems = {
                wav.stem: str(wav)
                for wav in out_dir.rglob("*.wav")
                if wav.stem in SEPARATED_NAMES
            }
            if not stems:
                job.status = "failed"
                job.error = f"demucs finished but produced no stem files\n{tail_log(log_name)}"
                return
            try:  # derived files + QC are additive: a failure here must not lose the separation itself
                stems.update(await asyncio.to_thread(_postprocess, audio_path, out_dir, stems, job.model, job.quality))
            except Exception as exc:  # noqa: BLE001
                (out_dir / "qc.json").write_text(json.dumps({"error": f"post-processing failed: {exc}", "model": job.model,
                                                             "quality": job.quality}), encoding="utf-8")
            db.update_track_stems(track_id, stems)
            job.status = "done"
    except Exception as exc:  # noqa: BLE001 - any failure must surface to the UI
        job.status = "failed"
        job.error = str(exc)


# ------------------------------------------------------------------ environment + post-processing (STEM-001/STU-029)
def _demucs_exe() -> Optional[Path]:
    venv = Path(DEMUCS_VENV) if DEMUCS_VENV else Path(".venv")
    venv = venv if venv.is_absolute() else Path(DEMUCS_DIR) / venv
    exe = venv / ("Scripts/demucs.exe" if IS_WINDOWS else "bin/demucs")
    return exe if exe.is_file() else None


def _uv_lock_unreadable() -> bool:
    """`uv run` refuses a Demucs uv.lock that is not valid UTF-8 (a damaged file, B042)."""
    try:
        (Path(DEMUCS_DIR) / "uv.lock").read_bytes().decode("utf-8")
        return False
    except FileNotFoundError:
        return False
    except (OSError, UnicodeDecodeError):
        return True


def demucs_argv(model: str, out_dir: Path, audio_path: Path) -> list[str]:
    """`uv run demucs ...`, or the venv's own demucs executable when uv.lock is damaged (uv would fail before starting)."""
    tail = ["-n", model, "-o", str(out_dir), str(audio_path)]
    exe = _demucs_exe() if _uv_lock_unreadable() else None
    return [str(exe), *tail] if exe else ["uv", "run", "demucs", *tail]


def uv_env() -> dict[str, str]:
    """Extra environment for `uv run demucs`: DEMUCS_VENV (dev override for a damaged .venv) becomes uv's
    UV_PROJECT_ENVIRONMENT and UV_NO_SYNC stops uv from touching it. Empty in the packaged app."""
    if not DEMUCS_VENV:
        return {}
    venv = Path(DEMUCS_VENV)
    return {"UV_PROJECT_ENVIRONMENT": str(venv if venv.is_absolute() else DEMUCS_DIR / venv), "UV_NO_SYNC": "1"}


LEAKAGE_NOTE = ("Separation is an AI estimate, not a studio multitrack: some vocal can remain in the instrumental and some "
                "instrumental in the vocal. The measured values below describe this track; stems also play at 44.1 kHz "
                "whatever the source rate.")


def qc_path(track_id: int) -> Optional[Path]:
    row = db.get_track(track_id)
    if not row or not row["stems_json"]:
        return None
    for p in json.loads(row["stems_json"]).values():
        q = Path(p).parent / "qc.json"
        if q.is_file():
            return q
    return None


def read_qc(track_id: int) -> Optional[dict]:
    q = qc_path(track_id)
    if q is None:
        return None
    try:
        return json.loads(q.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _postprocess(audio_path: Path, out_dir: Path, stems: dict[str, str], model: str, quality: str) -> dict[str, str]:
    """instrumental.wav = sum of the non-vocal stems (same sample grid, so lag 0 to the vocals) and qc.json: null test of
    the stem sum against the mix, and vocal/instrumental leakage numbers. Returns {'instrumental': path}."""
    from . import remix_metrics as rm

    loaded = {n: rm.load_audio(p) for n, p in stems.items()}
    sr = next(iter(loaded.values()))[1]
    mix, _ = rm.load_audio(audio_path, sr=sr)
    parts = [rm.to_stereo(y) for n, (y, _s) in loaded.items()]
    qc: dict = {"model": model, "quality": quality, "sample_rate": sr, "stems": sorted(stems),
                "null_test": rm.null_test(mix, parts, sr), "note": LEAKAGE_NOTE}
    derived: dict[str, str] = {}
    others = [rm.to_stereo(y) for n, (y, _s) in loaded.items() if n != "vocals"]
    if "vocals" in loaded and others:
        n = min(o.shape[1] for o in others)
        inst = np_sum(others, n)
        path = out_dir / "instrumental.wav"
        rm.write_wav(path, inst, sr)
        derived["instrumental"] = str(path)
        voc = rm.to_stereo(loaded["vocals"][0])
        qc["leakage"] = rm.stem_leakage(voc, inst, sr)
        qc["instrumental_is"] = "sum of " + " + ".join(n_ for n_ in loaded if n_ != "vocals")
    (out_dir / "qc.json").write_text(json.dumps(qc, indent=1), encoding="utf-8")
    return derived


def np_sum(arrs: list, n: int):
    import numpy as np

    total = np.zeros((2, n), np.float64)
    for a in arrs:
        total += a[:, :n]
    return total.astype(np.float32)


def make_remainder(track_id: int, target: str) -> dict:
    """STU-029: remainder = original mix - the chosen stem (aligned), written beside the stems as remainder_<target>.wav
    and registered in stems_json. Returns the QC (lag, levels, leakage correlation, sum check)."""
    from . import remix_metrics as rm

    row = db.get_track(track_id)
    if not row or not row["stems_json"]:
        raise StemError("no stems for this track: separate it first")
    paths = json.loads(row["stems_json"])
    if target not in SEPARATED_NAMES or target not in paths:
        raise StemError(f"stem '{target}' is not available for this track")
    t, sr = rm.load_audio(paths[target])
    mix, _ = rm.load_audio(Path(row["audio_path"]), sr=sr)
    rem, qc = rm.remainder(mix, t, sr)
    out = Path(paths[target]).parent / f"remainder_{target}.wav"
    rm.write_wav(out, rem, sr)
    paths[f"remainder_{target}"] = str(out)
    db.update_track_stems(track_id, paths)
    qc.update({"target": target, "sample_rate": sr, "path_name": out.name, "note": LEAKAGE_NOTE})
    q = out.parent / f"remainder_{target}.qc.json"
    q.write_text(json.dumps(qc, indent=1), encoding="utf-8")
    return qc
