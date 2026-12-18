"""Local backup / restore of the library database (SYS-008), stored in the ``app_backups`` storage role.

A backup is one zip: ``library.db`` (a consistent SQLite copy made with the online backup API, so tracks, projects,
playlists, rights records, consents and the hash-chained audit log are all in it) and ``backup.json`` (versioned manifest:
database sha256, table row counts and every library audio file with size and sha256, to prove or find what is missing).
A ``<name>.zip.sha256`` sidecar protects the zip itself. Audio files are listed, not copied (the audio folder is the other
half of the storage layout; copy it with the Storage migrate tool). Restore verifies hashes and SQLite integrity first
(dry-run reports what would change), takes a safety backup of the current library, then replaces the live database
atomically (SQLite backup into the open connection in one transaction) and re-checks integrity, rolling back on failure.
"""
from __future__ import annotations

import asyncio
import calendar
import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from . import db, storage
from .l23 import store

log = logging.getLogger("backup")
VERSION = 1
NAME_RE = re.compile(r"^remiqora-backup-[0-9TZ]{16}(?:-[a-z0-9\-]{1,30})?(?:\.\d+)?\.zip$")
INTERVAL_KEY, KEEP_KEY, LAST_KEY = "backup_interval_hours", "backup_keep", "backup_last_auto"


class BackupError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        self.code, self.message, self.status = code, message, status
        super().__init__(message)


def _mk(*, prefix: str, suffix: str, dir: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=dir)
    os.close(fd)  # an open descriptor would keep the file locked on Windows
    return Path(name)


def backup_dir() -> Path:
    d = storage.resolve("app_backups", storage.default_context())[0]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrity(path: Path) -> str:
    c = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        return c.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        c.close()


def _counts(c: sqlite3.Connection) -> dict[str, int]:
    out = {}
    for t in ("tracks", "projects", "collections", "jobs", "project_revisions", "audit_event"):
        try:
            out[t] = c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        except sqlite3.Error:
            pass
    return out


def create_backup(label: str = "manual", *, hash_audio: bool = True) -> dict[str, Any]:
    label = re.sub(r"[^a-z0-9\-]", "", label.lower())[:30]
    d = backup_dir()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name, n = f"remiqora-backup-{stamp}{'-' + label if label else ''}.zip", 1
    while (d / name).exists():
        n += 1
        name = f"remiqora-backup-{stamp}{'-' + label if label else ''}.{n}.zip"
    final = d / name
    tmp_db = _mk(prefix="library_", suffix=".db", dir=d)
    tmp_zip = d / (name + ".part")
    try:
        with db._lock:
            live = db.get_db()
            live.commit()
            target = sqlite3.connect(tmp_db)
            try:
                live.backup(target)
                counts = _counts(target)
                audio = []
                for r in target.execute("SELECT id, audio_path FROM tracks WHERE deleted_at IS NULL").fetchall():
                    p = Path(r[1])
                    ent: dict[str, Any] = {"track_id": r[0], "exists": p.is_file()}
                    if ent["exists"]:
                        ent["size"] = p.stat().st_size
                        if hash_audio:
                            ent["sha256"] = _sha_file(p)
                    audio.append({**ent, "name": p.name})
            finally:
                target.close()
        ok = _integrity(tmp_db)
        if ok != "ok":
            raise BackupError("BACKUP_CORRUPT", f"the database copy failed its integrity check: {ok}", 500)
        manifest = {"format": "remiqora-backup", "version": VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "label": label or "manual", "db_sha256": _sha_file(tmp_db), "db_size": tmp_db.stat().st_size,
                    "counts": counts, "audio_files": audio, "audio_included": False}
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_db, "library.db")
            zf.writestr("backup.json", json.dumps(manifest, indent=1))
        zip_sha = _sha_file(tmp_zip)
        os.replace(tmp_zip, final)
        (d / (name + ".sha256")).write_text(f"{zip_sha}  {name}\n", encoding="ascii")
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise
    finally:
        tmp_db.unlink(missing_ok=True)
    try:
        store.append_audit("local", "backup.create", name, {"counts": counts, "sha256": zip_sha, "label": label})
    except Exception:  # noqa: BLE001
        pass
    return {"id": name, "size": final.stat().st_size, "sha256": zip_sha, "created_at": manifest["created_at"], "label": label or "manual", "counts": counts}


def list_backups() -> list[dict[str, Any]]:
    out = []
    for p in sorted(backup_dir().glob("remiqora-backup-*.zip"), reverse=True):
        if not NAME_RE.match(p.name):
            continue
        item: dict[str, Any] = {"id": p.name, "size": p.stat().st_size, "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime))}
        try:
            with zipfile.ZipFile(p) as zf:
                m = json.loads(zf.read("backup.json"))
            item.update(created_at=m.get("created_at"), label=m.get("label"), counts=m.get("counts"))
        except Exception:  # noqa: BLE001
            item["damaged"] = True
        out.append(item)
    return out


def _path(backup_id: str) -> Path:
    if not isinstance(backup_id, str) or not NAME_RE.match(backup_id):
        raise BackupError("BAD_ID", "unknown backup id", 404)
    p = backup_dir() / backup_id
    if not p.is_file():
        raise BackupError("NOT_FOUND", "backup not found", 404)
    return p


def verify_backup(backup_id: str) -> dict[str, Any]:
    """Hash of the zip vs its sidecar, the database vs the manifest, SQLite integrity. Raises BackupError when bad."""
    p = _path(backup_id)
    side = p.with_name(p.name + ".sha256")
    if side.is_file():
        want = side.read_text(encoding="ascii", errors="ignore").split()[0] if side.read_text(encoding="ascii", errors="ignore").split() else ""
        if _sha_file(p) != want:
            raise BackupError("HASH_MISMATCH", "the backup file does not match its recorded sha256 (damaged or edited)", 409)
        sidecar = "ok"
    else:
        sidecar = "missing"
    try:
        zf = zipfile.ZipFile(p)
    except zipfile.BadZipFile as exc:
        raise BackupError("BAD_ZIP", f"the backup is not a valid zip: {exc}", 409) from exc
    with zf:
        try:
            manifest = json.loads(zf.read("backup.json"))
        except (KeyError, ValueError) as exc:
            raise BackupError("BAD_MANIFEST", "backup.json is missing or unreadable", 409) from exc
        if manifest.get("format") != "remiqora-backup" or manifest.get("version", 0) > VERSION:
            raise BackupError("UNSUPPORTED", "unsupported backup format/version", 409)
        tmp = _mk(prefix="verify_", suffix=".db", dir=backup_dir())
        try:
            with zf.open("library.db") as src, open(tmp, "wb") as out:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    out.write(chunk)
            if _sha_file(tmp) != manifest.get("db_sha256"):
                raise BackupError("HASH_MISMATCH", "library.db does not match the manifest sha256", 409)
            ok = _integrity(tmp)
            if ok != "ok":
                raise BackupError("INTEGRITY", f"the backup database failed integrity_check: {ok}", 409)
        finally:
            tmp.unlink(missing_ok=True)
    return {"id": backup_id, "ok": True, "sidecar": sidecar, "counts": manifest.get("counts"), "manifest": manifest}


def restore(backup_id: str, *, dry_run: bool = True) -> dict[str, Any]:
    """Dry-run by default; a real restore replaces the live library database atomically (see module doc)."""
    info = verify_backup(backup_id)
    manifest = info["manifest"]
    missing = [a for a in manifest.get("audio_files", []) if not a.get("exists") or not Path(a.get("name", "")).name]
    with db._lock:
        live_counts = _counts(db.get_db())
    report = {"id": backup_id, "dry_run": dry_run, "backup_counts": manifest.get("counts"), "live_counts": live_counts,
              "audio_listed": len(manifest.get("audio_files", [])), "audio_missing_at_backup": len(missing)}
    # audio files named in the backup but absent now (after a restore those tracks would play nothing)
    if dry_run:
        return report
    p = _path(backup_id)
    safety = create_backup("pre-restore", hash_audio=False)
    report["safety_backup"] = safety["id"]
    tmp = _mk(prefix="restore_", suffix=".db", dir=backup_dir())
    try:
        with zipfile.ZipFile(p) as zf, zf.open("library.db") as src, open(tmp, "wb") as out:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                out.write(chunk)
        with db._lock:
            live = db.get_db()
            live.commit()
            source = sqlite3.connect(tmp)
            try:
                source.backup(live)
            finally:
                source.close()
            live.commit()
            ok = live.execute("PRAGMA integrity_check").fetchone()[0]
            if ok != "ok":
                raise BackupError("RESTORE_FAILED", f"integrity check failed after restore: {ok}", 500)
            db._ensure_library_schema(live)
            report["restored_counts"] = _counts(live)
    except BaseException:
        # roll the library back to what it was
        try:
            with db._lock, zipfile.ZipFile(backup_dir() / safety["id"]) as zf2:
                rb = _mk(prefix="rollback_", suffix=".db", dir=backup_dir())
                try:
                    with zf2.open("library.db") as s2, open(rb, "wb") as o2:
                        o2.write(s2.read())
                    src2 = sqlite3.connect(rb)
                    try:
                        src2.backup(db.get_db())
                    finally:
                        src2.close()
                finally:
                    rb.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            log.exception("could not roll the library back after a failed restore")
        raise
    finally:
        tmp.unlink(missing_ok=True)
    try:
        store.append_audit("local", "backup.restore", backup_id, {"restored_counts": report["restored_counts"], "safety_backup": safety["id"]})
    except Exception:  # noqa: BLE001
        pass
    return report


def delete_backup(backup_id: str) -> bool:
    p = _path(backup_id)
    p.unlink()
    p.with_name(p.name + ".sha256").unlink(missing_ok=True)
    try:
        store.append_audit("local", "backup.delete", backup_id, {})
    except Exception:  # noqa: BLE001
        pass
    return True


def prune(keep: int) -> int:
    """Keeps the newest `keep` scheduled ('auto') backups; manual / pre-restore ones are never pruned."""
    autos = [b for b in list_backups() if b.get("label") == "auto"]
    n = 0
    for b in autos[max(1, keep):]:
        try:
            delete_backup(b["id"])
            n += 1
        except BackupError:
            pass
    return n


def settings() -> dict[str, Any]:
    def num(key: str, default: float) -> float:
        try:
            return float(db.get_setting(key, str(default)))
        except ValueError:
            return default
    return {"interval_hours": num(INTERVAL_KEY, 0), "keep": int(num(KEEP_KEY, 10)), "last_auto": db.get_setting(LAST_KEY, "") or None}


def set_settings(interval_hours: Optional[float], keep: Optional[int]) -> dict[str, Any]:
    if interval_hours is not None:
        if not 0 <= interval_hours <= 24 * 30:
            raise BackupError("BAD_INTERVAL", "interval_hours must be 0 (off) to 720")
        db.set_setting(INTERVAL_KEY, str(interval_hours))
    if keep is not None:
        if not 1 <= keep <= 100:
            raise BackupError("BAD_KEEP", "keep must be 1 to 100")
        db.set_setting(KEEP_KEY, str(keep))
    return settings()


def due(now: Optional[float] = None) -> bool:
    s = settings()
    if s["interval_hours"] <= 0:
        return False
    last = s["last_auto"]
    if not last:
        return True
    try:
        t = calendar.timegm(time.strptime(last, "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return True
    return (now or time.time()) - t >= s["interval_hours"] * 3600


def run_due() -> Optional[dict]:
    if not due():
        return None
    res = create_backup("auto", hash_audio=False)
    db.set_setting(LAST_KEY, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    prune(settings()["keep"])
    return res


async def scheduler_loop(period_s: float = 600) -> None:
    """Started with the app: a scheduled backup when one is due (default: scheduling off)."""
    while True:
        try:
            await asyncio.to_thread(run_due)
        except Exception:  # noqa: BLE001
            log.exception("the scheduled backup failed")
        await asyncio.sleep(period_s)
