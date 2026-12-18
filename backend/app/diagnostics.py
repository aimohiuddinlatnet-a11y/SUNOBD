"""Redacted diagnostics / reproducibility bundle (SYS-011).

One zip the user can attach to a bug report: ``manifest.json`` (app/OS/GPU/engine feature versions, storage roles without
paths, settings with secrets removed, queue summary, audit-chain verdict), ``reproducibility.json`` (per recent track:
model, seed, duration, parameter KEYS and values with paths redacted, no lyrics/titles unless asked), ``jobs.json`` (status
counts + recent failures, redacted), ``logs/*.log`` (tail, redacted). No audio, no lyrics, no consent/voice data, no
tokens. Redaction replaces the user's home/drive paths, tokens/keys/PINs and e-mail addresses.
"""
from __future__ import annotations

import json
import platform
import re
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

from . import db, features, storage, sysinfo
from .config import LOG_DIR

_SECRET_KEY = re.compile(r"token|secret|password|passwd|pin|api[_-]?key|authorization|hmac|signature|credential|cookie", re.I)
# Path segments may contain spaces ("C:\\Users\\John Smith\\My Music\\a.wav"); only segments that are followed by a separator
# are allowed to, so a path ends at the first whitespace after its last separator.
_SEG = r"(?:[^\\/\r\n\"'<>|:*?]{1,80}[\\/]+)*"
_END = r"[^\s\"'<>|,;)\\/]*"
_WIN_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]+" + _SEG + _END)
_UNIX_HOME = re.compile(r"/(?:Users|home)/" + _SEG.replace("[^\\/", "[^/").replace("[\\/]+", "/+") + _END)
_UNC = re.compile(r"\\\\[^\s\"'<>|\\]+(?:\\" + r"[^\\/\r\n\"'<>|:*?]{1,80})*(?:\\" + _END + r")?")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_BEARER = re.compile(r"(?i)(bearer|token|api[_-]?key|authorization|x-l23-[a-z\-]*token)(\s*[=:]\s*|\s+)[A-Za-z0-9._\-~+/=]{8,}")
_LONG_HEX = re.compile(r"\b[0-9a-fA-F]{40,}\b")


def _base(m: re.Match) -> str:
    p = m.group(0).rstrip(".")
    name = re.split(r"[\\/]", p)[-1]
    return f"<path>/{name}" if name and len(name) < 80 else "<path>"


def redact(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = _BEARER.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text)
    text = _EMAIL.sub("<email>", text)
    text = _WIN_PATH.sub(_base, text)
    text = _UNC.sub("<path>", text)
    text = _UNIX_HOME.sub(_base, text)
    return text


def redact_obj(obj: Any, key: str = "") -> Any:
    if key and _SECRET_KEY.search(key):
        return "<redacted>"
    if isinstance(obj, dict):
        return {k: redact_obj(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v, key) for v in obj]
    if isinstance(obj, str):
        return redact(obj)
    return obj


def _pkg(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _gpu_driver() -> Optional[str]:
    out = sysinfo._run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return out.strip().splitlines()[0] if out and out.strip() else None


def collect(*, include_titles: bool = False, max_tracks: int = 50, log_lines: int = 400) -> dict[str, Any]:
    gpu = sysinfo.gpu()
    ram = sysinfo.ram()
    state = storage.get_state()
    roles = {r["role"]: {"source": r["source"], "free_bytes": r["free_bytes"], "total_bytes": r["total_bytes"],
                         "writable": r["writable"], "warnings": [redact(w) for w in r["warnings"]]}
             for r in state.get("roles", [])}
    with db._lock:
        c = db.get_db()
        jobs_by_status = {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()}
        failed = [dict(r) for r in c.execute(
            "SELECT id, engine, status, error, attempts, created_at, finished_at FROM jobs WHERE status IN ('failed','cancelled')"
            " ORDER BY id DESC LIMIT 20").fetchall()]
        tracks = []
        for r in c.execute("SELECT id, model, created_at, seed, duration_ms, wall_ms, params_json, title FROM tracks"
                           " WHERE deleted_at IS NULL ORDER BY id DESC LIMIT ?", (max_tracks,)).fetchall():
            try:
                params = json.loads(r["params_json"] or "{}")
            except ValueError:
                params = {}
            t = {"id": r["id"], "model": r["model"], "created_at": r["created_at"], "seed": r["seed"],
                 "duration_ms": r["duration_ms"], "wall_ms": r["wall_ms"], "params": redact_obj(params)}
            if include_titles:
                t["title"] = redact(r["title"])
            tracks.append(t)
        counts = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("tracks", "projects", "collections", "jobs")}
    try:
        from .l23 import store
        chain = store.verify_audit_chain()
    except Exception as exc:  # noqa: BLE001
        chain = {"ok": None, "error": redact(str(exc))}
    try:
        feats = {k: v for k, v in features.snapshot().items() if isinstance(v, (bool, int, str, type(None)))}
    except Exception:  # noqa: BLE001
        feats = {}
    settings = {}
    with db._lock:
        for r in db.get_db().execute("SELECT key, value FROM settings").fetchall():
            if r["key"] in ("local_admin_pin", "archive_hmac_key"):
                settings[r["key"]] = "<redacted>"
            else:
                settings[r["key"]] = redact_obj(r["value"], r["key"])
    try:  # SYS-011: engine versions / model revisions (same data as GET /api/system/engine-versions)
        from .api.routes_system import _engine_versions
        engine_versions = redact_obj(_engine_versions())
    except Exception as exc:  # noqa: BLE001
        engine_versions = {"error": redact(str(exc))}
    manifest = {
        "format": "remiqora-diagnostics", "version": 1, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "redaction": "paths reduced to <path>/name, tokens/keys/PINs/e-mails removed, no audio, no lyrics, no voice/consent data",
        "system": {"os": platform.platform(), "python": sys.version.split()[0], "machine": platform.machine(),
                   "gpu": ({"name": gpu["name"], "vram_total_mb": gpu["total"] // (1024 * 1024), "vram_used_mb": gpu["used"] // (1024 * 1024),
                            "driver": _gpu_driver()} if gpu else None),
                   "ram_total_mb": (ram["total"] // (1024 * 1024)) if ram else None},
        "engine_versions": engine_versions,
        "packages": {n: _pkg(n) for n in ("fastapi", "uvicorn", "pydantic", "httpx", "numpy", "torch", "soundfile") if _pkg(n)},
        "features": feats, "storage_roles": roles, "settings": settings, "library_counts": counts,
        "queue": {"by_status": jobs_by_status}, "audit_chain": chain,
    }
    return {"manifest": manifest, "reproducibility": {"note": "seed + params reproduce a take on the same engine/model version",
                                                      "tracks": tracks},
            "jobs": {"by_status": jobs_by_status, "recent_failed": redact_obj(failed)}}


def _tail(path: Path, n: int) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return ""
    return redact("\n".join(lines))


def build_bundle(dest: Path, *, include_titles: bool = False) -> Path:
    data = collect(include_titles=include_titles)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(data["manifest"], indent=1, ensure_ascii=False))
        zf.writestr("reproducibility.json", json.dumps(data["reproducibility"], indent=1, ensure_ascii=False))
        zf.writestr("jobs.json", json.dumps(data["jobs"], indent=1, ensure_ascii=False))
        logs = sorted(Path(LOG_DIR).glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:8] if Path(LOG_DIR).is_dir() else []
        for p in logs:
            zf.writestr(f"logs/{re.sub(r'[^A-Za-z0-9_.-]', '_', p.name)}", _tail(p, 400))
    return dest
