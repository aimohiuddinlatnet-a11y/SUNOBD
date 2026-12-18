"""Configurable storage locations (WP-02).

Eight roles, each a directory the user may place on any local drive:

    ai_models, music_projects, voice_profiles, generated_music, video_score_projects, temp, model_cache, app_backups

Resolution order per role: environment variable L23_STORAGE_<ROLE> (the desktop shell sets these from its first-run
choice) > the persisted settings file (L23_STORAGE_FILE, default <data dir>/storage.json; outside Git) > the default
derived from the data directory (desktop: %LOCALAPPDATA%/L23/..., dev: backend/data). Nothing is ever moved or deleted
by changing a location: ``migrate`` copies, verifies and leaves the old copy where it was. Every change and every
migration is appended to an audit log (storage_audit.jsonl next to the settings file).

The running backend binds the locations once, at start (``active()``), so a changed location is applied after a restart
(``restart_required``). Standard library only; this module must not import app.config (config imports it).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ROLES: tuple[str, ...] = ("ai_models", "music_projects", "voice_profiles", "generated_music",
                          "video_score_projects", "temp", "model_cache", "app_backups")

LABELS = {
    "ai_models": "AI models",
    "music_projects": "Music projects (library database)",
    "voice_profiles": "Voice profiles",
    "generated_music": "Generated music",
    "video_score_projects": "Video-scoring projects",
    "temp": "Temporary files",
    "model_cache": "Model caches (Hugging Face, torch, uv)",
    "app_backups": "Application backups",
}

# Warn (never refuse) when the drive has less free space than this.
MIN_FREE_BYTES = {
    "ai_models": 40 * 1024 ** 3, "model_cache": 20 * 1024 ** 3, "generated_music": 5 * 1024 ** 3,
    "video_score_projects": 10 * 1024 ** 3, "music_projects": 1024 ** 3, "voice_profiles": 1024 ** 3,
    "temp": 5 * 1024 ** 3, "app_backups": 5 * 1024 ** 3,
}
HARD_MIN_FREE_BYTES = 64 * 1024 ** 2  # refuse below this

# The only things a role owns inside its folder. None = the whole folder. A role folder can be shared with other roles
# (music_projects defaults to the data dir itself), so migration copies exactly these and nothing else.
MANAGED_ITEMS: dict[str, Optional[tuple[str, ...]]] = {
    "music_projects": ("aicollector.db",),
}

# Extra environment names accepted for a role (older, role-specific switches).
ENV_ALIASES = {"video_score_projects": ("VS_DATA_DIR",)}

APPLIES = "restart"  # when a changed location takes effect


class StorageError(ValueError):
    """A location the storage rules refuse. ``code`` is stable for the UI; the message is for the user."""

    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


def env_name(role: str) -> str:
    return f"L23_STORAGE_{role.upper()}"


# ---------------------------------------------------------------------------------------------------------- context
def _default_data_dir() -> Path:
    return Path(os.getenv("REMIQORA_DATA_DIR") or (Path(__file__).resolve().parent.parent / "data"))


@dataclass
class Context:
    """Everything the module reads from the outside, so tests can run it against a temp folder."""

    data_dir: Path
    settings_file: Path
    env: dict = field(default_factory=lambda: dict(os.environ))
    install_dirs: tuple[Path, ...] = ()
    platform: str = sys.platform
    home: Path = field(default_factory=Path.home)

    @property
    def audit_file(self) -> Path:
        return self.settings_file.with_name("storage_audit.jsonl")


def default_context() -> Context:
    data_dir = _default_data_dir()
    env = dict(os.environ)
    settings = env.get("L23_STORAGE_FILE", "").strip()
    installs = [Path(__file__).resolve().parent]  # the application package itself is never a data folder
    if env.get("L23_INSTALL_DIR", "").strip():
        installs.append(Path(env["L23_INSTALL_DIR"].strip()))
    return Context(data_dir=data_dir, settings_file=Path(settings) if settings else data_dir / "storage.json",
                   env=env, install_dirs=tuple(installs))


# ------------------------------------------------------------------------------------------------ settings + defaults
def _default_cache_root(ctx: Context) -> Path:
    hf = ctx.env.get("HF_HOME", "").strip()
    if hf and Path(hf).name.lower() == "huggingface":
        return Path(hf).parent
    return ctx.home / ".cache"


def default_path(role: str, ctx: Context) -> Path:
    base = ctx.data_dir
    return {
        "ai_models": base.parent / "models",
        "music_projects": base,
        "voice_profiles": base / "l23_voice",
        "generated_music": base / "files",
        "video_score_projects": base / "video_score",
        "temp": base / "tmp",
        "model_cache": _default_cache_root(ctx),
        "app_backups": base.parent / "backups",
    }[role]


def load_settings(ctx: Context) -> dict:
    try:
        data = json.loads(ctx.settings_file.read_text(encoding="utf-8-sig"))  # tolerate a BOM (F12)
    except (OSError, ValueError):
        return {"version": 1, "locations": {}, "previous": {}}
    if not isinstance(data, dict):
        return {"version": 1, "locations": {}, "previous": {}}
    data.setdefault("locations", {})
    data.setdefault("previous", {})
    return data


def _save_settings(ctx: Context, data: dict) -> None:
    ctx.settings_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=ctx.settings_file.parent, prefix=".storage_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, ctx.settings_file)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _env_value(role: str, ctx: Context) -> tuple[Optional[str], Optional[str]]:
    for name in (env_name(role), *ENV_ALIASES.get(role, ())):
        value = ctx.env.get(name, "").strip()
        if value:
            return value, name
    return None, None


def resolve(role: str, ctx: Context) -> tuple[Path, str, Optional[str]]:
    """(path, source, env var name). source is 'env', 'settings' or 'default'."""
    if role not in ROLES:
        raise StorageError("unknown_role", f"unknown storage role {role!r}", 404)
    value, name = _env_value(role, ctx)
    if value:
        return _canon(value), "env", name
    saved = load_settings(ctx)["locations"].get(role)
    if isinstance(saved, str) and saved.strip():
        return _canon(saved), "settings", None
    return default_path(role, ctx), "default", None


def _canon(raw: str) -> Path:
    return Path(os.path.normpath(os.path.realpath(raw)))


# ---------------------------------------------------------------------------------------------------------- checks
def _is_unc(raw: str) -> bool:
    return raw.startswith("\\\\") or raw.startswith("//")


def _is_network_drive(path: Path, ctx: Context) -> bool:
    if ctx.platform != "win32":
        return False
    try:
        import ctypes
        drive = path.drive
        if not drive or drive.startswith("\\\\"):
            return bool(drive)
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4  # DRIVE_REMOTE
    except Exception:
        return False


def _under(path: Path, parent: Path) -> bool:
    a, b = os.path.normcase(str(path)), os.path.normcase(str(parent))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def _system_dirs(ctx: Context) -> list[Path]:
    if ctx.platform == "win32":
        keys = ("SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432")
        found = [Path(ctx.env[k]) for k in keys if ctx.env.get(k)]
        drive = ctx.env.get("SystemDrive", "C:")
        found += [Path(drive + "\\Windows"), Path(drive + "\\Program Files"), Path(drive + "\\Program Files (x86)"),
                  Path(drive + "\\$Recycle.Bin"), Path(drive + "\\System Volume Information")]
        return found
    return [Path(p) for p in ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/sbin", "/sys", "/usr")]


def _nearest_existing(path: Path) -> Optional[Path]:
    p = path
    while True:
        if p.exists():
            return p
        if p.parent == p:
            return None
        p = p.parent


def _writable(directory: Path) -> bool:
    # One create attempt with a unique name. tempfile.mkstemp retries a refused create up to 10 000 times on Windows
    # (a folder such as the root of C: that a normal user cannot write to), which froze the whole backend for minutes.
    probe = Path(directory) / f".l23_write_test_{uuid.uuid4().hex}"
    try:
        fd = os.open(str(probe), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _disk(path: Path) -> tuple[Optional[int], Optional[int]]:
    anchor = _nearest_existing(path)
    if anchor is None:
        return None, None
    try:
        u = shutil.disk_usage(anchor)
        return u.free, u.total
    except OSError:
        return None, None


def validate_location(role: str, raw: Any, ctx: Context, *, allow_network: bool = False,
                      others: Optional[dict[str, Path]] = None) -> tuple[Path, list[str]]:
    """Returns (canonical path, warnings) or raises StorageError. Creates nothing."""
    if role not in ROLES:
        raise StorageError("unknown_role", f"unknown storage role {role!r}", 404)
    if not isinstance(raw, str) or not raw.strip():
        raise StorageError("empty", "the path is empty")
    raw = raw.strip()
    if "\x00" in raw:
        raise StorageError("invalid", "the path contains a NUL character")
    if len(raw) > 240:
        raise StorageError("too_long", "the path is longer than 240 characters")
    if any(part == ".." for part in raw.replace("\\", "/").split("/")):
        raise StorageError("traversal", "the path may not contain '..'")
    if "%" in raw or raw.startswith("~"):
        raise StorageError("not_absolute", "give the full path; environment variables and ~ are not expanded")
    win = ctx.platform == "win32"
    unc = _is_unc(raw)
    if win:
        absolute = unc or (len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in "\\/")
    else:
        absolute = raw.startswith("/") and not unc
    if not absolute:
        raise StorageError("not_absolute", "the path must be absolute (for example D:\\L23\\models)")
    if unc and not allow_network:
        raise StorageError("network", "network (UNC) locations are refused unless allow_network is set")
    path = Path(os.path.normpath(os.path.realpath(raw)))
    if not allow_network and _is_network_drive(path, ctx):
        raise StorageError("network", "that drive is a network drive; network locations are refused unless allow_network is set")
    if path.parent == path:
        raise StorageError("drive_root", "a drive root cannot be used; choose a folder on it")
    for sysdir in _system_dirs(ctx):
        if _under(path, sysdir):
            raise StorageError("system_dir", f"{sysdir} is a system folder")
    if _under(ctx.home, path) and not _under(path, ctx.home):
        raise StorageError("system_dir", "that folder contains your whole user profile")
    if os.path.normcase(str(path)) == os.path.normcase(str(ctx.home)):
        raise StorageError("system_dir", "your user profile folder itself cannot be used; choose a subfolder")
    for inst in ctx.install_dirs:
        if _under(path, Path(os.path.realpath(inst))):
            raise StorageError("install_dir", f"inside the application install folder ({inst}); an update or uninstall could remove it")
    for other_role, other_path in (others or {}).items():
        if other_role != role and os.path.normcase(str(other_path)) == os.path.normcase(str(path)):
            raise StorageError("duplicate", f"already used for '{other_role}'; each role needs its own folder")
    if path.exists():
        if not path.is_dir():
            raise StorageError("not_directory", "that path exists and is not a folder")
        if not _writable(path):
            raise StorageError("not_writable", "that folder is not writable")
    else:
        anchor = _nearest_existing(path)
        if anchor is None or not anchor.is_dir():
            raise StorageError("not_creatable", "no existing parent folder: the drive may not be present")
        if not _writable(anchor):
            raise StorageError("not_creatable", f"cannot create the folder: {anchor} is not writable")
    warnings: list[str] = []
    free, _total = _disk(path)
    if free is not None:
        if free < HARD_MIN_FREE_BYTES:
            raise StorageError("no_space", f"only {free // 1024 ** 2} MB free on that drive")
        if free < MIN_FREE_BYTES[role]:
            warnings.append(f"low free space: {free / 1024 ** 3:.1f} GB free, {MIN_FREE_BYTES[role] / 1024 ** 3:.0f} GB recommended")
    if unc or (allow_network and _is_network_drive(path, ctx)):
        warnings.append("network location: speed and availability are not guaranteed")
    return path, warnings


# ------------------------------------------------------------------------------------------------------------ state
def inventory(role: str, path: Path, limit: int = 200_000) -> dict:
    """What is at ``path`` that this role owns (read-only; stops counting at ``limit`` entries)."""
    if not path.exists():
        return {"exists": False, "files": 0, "bytes": 0, "truncated": False}
    items = MANAGED_ITEMS.get(role)
    roots = [path / i for i in items] if items else [path]
    files = size = 0
    truncated = False
    for root in roots:
        if root.is_file():
            files, size = files + 1, size + root.stat().st_size
            continue
        for dirpath, _dirs, names in os.walk(root):
            for n in names:
                files += 1
                try:
                    size += os.path.getsize(os.path.join(dirpath, n))
                except OSError:
                    pass
                if files >= limit:
                    truncated = True
                    break
            if truncated:
                break
    return {"exists": files > 0 or path.exists(), "files": files, "bytes": size, "truncated": truncated}


def _snapshot_key(path: Path) -> str:
    return os.path.normcase(str(path))


_active: Optional[dict[str, Path]] = None
_active_sources: dict[str, str] = {}
_lock = threading.Lock()


def active(ctx: Optional[Context] = None) -> dict[str, Path]:
    """The locations the running process bound at its first call (start-up)."""
    global _active
    with _lock:
        if _active is None:
            c = ctx or default_context()
            _active_sources.clear()
            _active = {}
            for role in ROLES:
                p, src, _ = resolve(role, c)
                _active[role] = p
                _active_sources[role] = src
        return _active


def active_override(role: str) -> Optional[Path]:
    """The start-up location when the user (env or settings) chose one, else None: callers then keep their own default."""
    active()
    return _active[role] if _active_sources.get(role) in ("env", "settings") else None  # type: ignore[index]


def active_path(role: str, fallback: Path) -> Path:
    return active_override(role) or Path(fallback)


def reset_active_for_tests() -> None:
    global _active
    with _lock:
        _active = None


def _role_state(role: str, ctx: Context, startup: Optional[dict[str, Path]]) -> dict:
    path, source, var = resolve(role, ctx)
    default = default_path(role, ctx)
    settings = load_settings(ctx)
    exists = path.exists()
    writable = _writable(path) if exists and path.is_dir() else False
    creatable = False
    if not exists:
        anchor = _nearest_existing(path)
        creatable = bool(anchor and anchor.is_dir() and _writable(anchor))
    free, total = _disk(path)
    warnings: list[str] = []
    if free is not None and free < MIN_FREE_BYTES[role]:
        warnings.append(f"low free space: {free / 1024 ** 3:.1f} GB free")
    if exists and not writable:
        warnings.append("folder is not writable")
    if not exists and not creatable:
        warnings.append("folder cannot be created (drive missing or read-only)")
    prev = settings["previous"].get(role)
    return {
        "role": role, "label": LABELS[role], "path": str(path), "default_path": str(default), "source": source,
        "env_var": var, "locked_by_env": source == "env", "exists": exists, "writable": writable,
        "creatable": creatable, "free_bytes": free, "total_bytes": total, "min_free_bytes": MIN_FREE_BYTES[role],
        "warnings": warnings, "applies": APPLIES,
        "active_path": str(startup[role]) if startup else str(path),
        "restart_required": bool(startup) and _snapshot_key(startup[role]) != _snapshot_key(path),
        "managed_items": list(MANAGED_ITEMS.get(role) or []) or None,
        # sub-folders of this role that hold weights the app resolves (voice/RVC + aux packs follow ai_models)
        "subpaths": ({"voice_models": str(path / "voice")} if role == "ai_models" else None),
        "pending_migration": ({"from": prev, "to": str(path)} if prev and _snapshot_key(Path(prev)) != _snapshot_key(path) else None),
    }


def get_state(ctx: Optional[Context] = None, use_active: bool = True) -> dict:
    c = ctx or default_context()
    startup = active(c) if (use_active and ctx is None) else None
    roles = [_role_state(r, c, startup) for r in ROLES]
    return {"schema": 1, "roles": roles, "settings_file": str(c.settings_file), "audit_file": str(c.audit_file),
            "data_dir": str(c.data_dir), "restart_required": any(r["restart_required"] for r in roles),
            "platform": c.platform}


# ---------------------------------------------------------------------------------------------------------- audit
def _audit(ctx: Context, event: str, **fields: Any) -> str:
    entry = {"id": uuid.uuid4().hex[:12], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
    ctx.audit_file.parent.mkdir(parents=True, exist_ok=True)
    with open(ctx.audit_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry["id"]


def read_audit(ctx: Optional[Context] = None, limit: int = 100) -> list[dict]:
    c = ctx or default_context()
    try:
        lines = c.audit_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------------------------------------- change
def _effective_others(ctx: Context) -> dict[str, Path]:
    return {r: resolve(r, ctx)[0] for r in ROLES}


def plan_change(changes: dict[str, Any], ctx: Context, *, allow_network: bool = False) -> list[dict]:
    """Validate a {role: path | None} change set without writing anything. Raises StorageError on the first refusal
    (code, role in ``.args`` text). A role locked by an environment variable cannot be changed."""
    if not isinstance(changes, dict) or not changes:
        raise StorageError("empty", "no locations given")
    planned: list[dict] = []
    others = _effective_others(ctx)
    for role, raw in changes.items():
        if role not in ROLES:
            raise StorageError("unknown_role", f"unknown storage role {role!r}", 404)
        old, _src, var = resolve(role, ctx)
        if _src == "env":
            raise StorageError("env_locked", f"{role} is set by the environment variable {var}; remove it to change it here", 409)
        if raw is None:  # back to the default
            new, warnings = default_path(role, ctx), []
        else:
            try:
                new, warnings = validate_location(role, raw, ctx, allow_network=allow_network, others=others)
            except StorageError as exc:
                raise StorageError(exc.code, f"{role}: {exc}", exc.status) from None
        others[role] = new
        planned.append({"role": role, "old": old, "new": new, "reset": raw is None, "warnings": warnings})
    return planned


def apply_change(changes: dict[str, Any], ctx: Context, *, allow_network: bool = False, dry_run: bool = False) -> dict:
    planned = plan_change(changes, ctx, allow_network=allow_network)
    report = []
    for p in planned:
        same = _snapshot_key(p["old"]) == _snapshot_key(p["new"])
        at_old = inventory(p["role"], p["old"])
        report.append({"role": p["role"], "old_path": str(p["old"]), "new_path": str(p["new"]), "changed": not same,
                       "warnings": p["warnings"], "existing_at_old": at_old,
                       "migrate_available": (not same) and at_old["files"] > 0,
                       "note": "nothing was moved or deleted; use POST /api/settings/storage/migrate to copy it"
                               if (not same and at_old["files"] > 0) else ""})
    if dry_run:
        return {"dry_run": True, "changes": report}
    settings = load_settings(ctx)
    for p, r in zip(planned, report):
        if not r["changed"]:
            continue
        p["new"].mkdir(parents=True, exist_ok=True)
        if p["reset"]:
            settings["locations"].pop(p["role"], None)
        else:
            settings["locations"][p["role"]] = str(p["new"])
        if r["existing_at_old"]["files"] > 0:
            settings["previous"][p["role"]] = str(p["old"])
        _audit(ctx, "set_location", role=p["role"], old=str(p["old"]), new=str(p["new"]), reset=p["reset"],
               existing_files_at_old=r["existing_at_old"]["files"])
    _save_settings(ctx, settings)
    return {"dry_run": False, "changes": report}


# ------------------------------------------------------------------------------------------------------- migration
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _plan_files(role: str, src: Path, dst: Path) -> list[tuple[Path, Path]]:
    items = MANAGED_ITEMS.get(role)
    pairs: list[tuple[Path, Path]] = []
    roots = [src / i for i in items] if items else [src]
    for root in roots:
        if root.is_file():
            pairs.append((root, dst / root.relative_to(src)))
            continue
        for dirpath, dirs, names in os.walk(root):
            here = Path(dirpath)
            dirs[:] = [d for d in dirs if not _under(here / d, dst)]  # never copy the destination into itself
            for n in names:
                f = here / n
                pairs.append((f, dst / f.relative_to(src)))
    return pairs


def _copy_sqlite(src: Path, dst: Path) -> None:
    """A consistent copy of a (possibly open, WAL-mode) SQLite database."""
    tmp = dst.with_name(dst.name + ".migrating")
    if tmp.exists():
        tmp.unlink()
    source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    try:
        target = sqlite3.connect(tmp)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    check = sqlite3.connect(tmp)
    try:
        ok = check.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check.close()
    if ok != "ok":
        tmp.unlink()
        raise OSError(f"integrity_check failed on the copy of {src.name}: {ok}")
    os.replace(tmp, dst)


def migration_source(role: str, ctx: Context, requested: Optional[str] = None) -> Path:
    """The folder to copy from: only the recorded previous location or the role's default. Never an arbitrary path."""
    allowed: list[Path] = [default_path(role, ctx)]
    prev = load_settings(ctx)["previous"].get(role)
    if prev:
        allowed.append(Path(prev))
    if requested:
        req = _canon(requested)
        if not any(_snapshot_key(req) == _snapshot_key(a) for a in allowed):
            raise StorageError("source_not_allowed", "source must be the previous location recorded for this role or its default", 403)
        return req
    for a in reversed(allowed):  # previous first
        if a.exists() and _snapshot_key(a) != _snapshot_key(resolve(role, ctx)[0]):
            return a
    raise StorageError("no_source", "there is no previous location to migrate from", 404)


def migrate(role: str, ctx: Context, *, source: Optional[str] = None, dry_run: bool = False,
            progress: Optional[Callable[[dict], None]] = None) -> dict:
    """Copy this role's data from its previous location to the current one, verify every file by SHA-256 (SQLite: a
    backup plus integrity_check) and leave the source untouched. Existing different files at the destination are
    never overwritten (reported as conflicts). Safe to repeat."""
    if role not in ROLES:
        raise StorageError("unknown_role", f"unknown storage role {role!r}", 404)
    dst = resolve(role, ctx)[0]
    src = migration_source(role, ctx, source)
    if _snapshot_key(src) == _snapshot_key(dst):
        raise StorageError("same_location", "source and destination are the same folder")
    if not src.is_dir():
        raise StorageError("no_source", f"{src} does not exist", 404)
    pairs = _plan_files(role, src, dst)
    total_bytes = sum(s.stat().st_size for s, _ in pairs if s.exists())
    free, _ = _disk(dst)
    result: dict[str, Any] = {"role": role, "source": str(src), "destination": str(dst), "files_total": len(pairs),
                              "bytes_total": total_bytes, "dry_run": dry_run, "source_retained": True,
                              "free_bytes_at_destination": free}
    if free is not None and total_bytes > free - HARD_MIN_FREE_BYTES:
        raise StorageError("no_space", f"need {total_bytes / 1024 ** 3:.2f} GB, only {free / 1024 ** 3:.2f} GB free at the destination")
    if dry_run:
        return result
    audit_id = _audit(ctx, "migrate_start", role=role, source=str(src), destination=str(dst), files=len(pairs), bytes=total_bytes)
    copied = skipped = verified = 0
    conflicts: list[str] = []
    failed: list[dict] = []
    done_bytes = 0
    for i, (s, d) in enumerate(pairs, 1):
        try:
            size = s.stat().st_size
            if d.exists():
                if d.is_file() and (d.stat().st_size == size and (s.suffix == ".db" or _sha256(s) == _sha256(d))):
                    skipped += 1
                else:
                    conflicts.append(str(d))
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.suffix == ".db" and role == "music_projects":
                _copy_sqlite(s, d)
                verified += 1
            else:
                tmp = d.with_name(d.name + ".migrating")
                shutil.copy2(s, tmp)
                if _sha256(tmp) != _sha256(s):
                    tmp.unlink()
                    raise OSError("checksum mismatch after copy")
                os.replace(tmp, d)
                verified += 1
            copied += 1
            done_bytes += size
        except OSError as exc:
            failed.append({"file": str(s), "error": str(exc)})
        if progress:
            progress({"files_done": i, "files_total": len(pairs), "bytes_done": done_bytes, "bytes_total": total_bytes})
    settings = load_settings(ctx)
    complete = not failed and not conflicts
    if complete:
        settings["previous"].pop(role, None)  # the pending-migration hint; the old copy itself stays
        # what the explicit relink step (storage_relink.py) may rewrite: only from this old root to this new one
        settings.setdefault("migrated", {})[role] = {"from": str(src), "to": str(dst), "audit_id": audit_id,
                                                     "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        _save_settings(ctx, settings)
    result.update({"copied": copied, "skipped_identical": skipped, "verified": verified, "conflicts": conflicts,
                   "failed": failed, "complete": complete, "audit_id": audit_id,
                   "note": "the old copy was left in place and can be deleted by you once you have checked the new one"})
    _audit(ctx, "migrate_end", role=role, audit_of=audit_id, copied=copied, skipped=skipped, verified=verified,
           conflicts=len(conflicts), failed=len(failed), complete=complete)
    return result


# ---------------------------------------------------------------------------------------------- applying at start
def apply_environment(ctx: Optional[Context] = None) -> dict[str, str]:
    """Pushes the chosen locations into this process's environment so every engine it spawns sees them. Only roles
    the user chose (env or settings) are applied; the rest keep the launcher's or the engines' own defaults."""
    c = ctx or default_context()
    act = active(c) if ctx is None else {r: resolve(r, c)[0] for r in ROLES}
    srcs = _active_sources if ctx is None else {r: resolve(r, c)[1] for r in ROLES}
    chosen = {r: p for r, p in act.items() if srcs.get(r) in ("env", "settings")}
    out: dict[str, str] = {}
    if "model_cache" in chosen:
        mc = chosen["model_cache"]
        out.update({"HF_HOME": str(mc / "huggingface"), "HF_HUB_CACHE": str(mc / "huggingface" / "hub"),
                    "TORCH_HOME": str(mc / "torch"), "UV_CACHE_DIR": str(mc / "uv")})
    if "temp" in chosen:
        t = str(chosen["temp"])
        out.update({"TMP": t, "TEMP": t, "TMPDIR": t})
        # ACE-Step's api server puts its api_audio folder under ACESTEP_TMPDIR (default <engine>/.cache/acestep/tmp; read in
        # acestep/api/lifespan_runtime.py, upstream untouched). Its own subfolder keeps the engine away from other temp files.
        out["ACESTEP_TMPDIR"] = str(chosen["temp"] / "acestep")
    if "ai_models" in chosen:
        out["L23_MODELS_DIR"] = str(chosen["ai_models"])
        # the video-scoring VLM follows it unless its own switch is already set
        if not os.environ.get("VS_VLM_MODEL_DIR"):
            out["VS_VLM_MODEL_DIR"] = str(chosen["ai_models"] / "video-score" / "Qwen3-VL-4B-Instruct")
    for k, v in out.items():
        os.environ[k] = v
    for p in chosen.values():
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    if "temp" in chosen and ctx is None:
        tempfile.tempdir = str(chosen["temp"])
    return out


def engine_env() -> dict[str, str]:
    """The same variables as a dict (for tests and for child-process specs)."""
    return {k: os.environ[k] for k in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR", "ACESTEP_TMPDIR", "L23_MODELS_DIR", "VS_VLM_MODEL_DIR") if k in os.environ}
