"""Library relink after a storage migration (docs/STORAGE_API.md).

Library rows keep absolute paths. After ``POST /api/settings/storage/migrate`` finished verified, this explicit, audited
step rewrites a path from the OLD root to the NEW root only where the copy at the destination exists and has the same
SHA-256 as the old file. The old copy is never deleted. A real run first writes a consistent copy of the database into
the ``app_backups`` folder, then updates every row in ONE transaction (any error rolls everything back).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from . import storage
from .storage import StorageError

RELINK_ROLES = ("generated_music", "music_projects")
PATH_COLUMNS = ("audio_path", "cover_path", "abc_path", "semantic_path")
JSON_PATH_COLUMNS = ("stems_json", "midi_json")  # {name: path}


def _key(p: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _rel(path: str, old_root: Path) -> Optional[Path]:
    k, r = _key(path), _key(old_root)
    if k == r or not k.startswith(r.rstrip("\\/") + os.sep):
        return None
    return Path(os.path.normpath(str(path))).relative_to(Path(os.path.normpath(str(old_root))))


class _Mapper:
    """old path -> (new path | None, reason). Hashes every file once."""

    def __init__(self, old_root: Path, new_root: Path):
        self.old, self.new = old_root, new_root
        self._hash: dict[str, str] = {}
        self.cache: dict[str, tuple[Optional[str], Optional[str]]] = {}

    def _h(self, p: Path) -> str:
        k = _key(p)
        if k not in self._hash:
            self._hash[k] = storage._sha256(p)
        return self._hash[k]

    def map(self, path: str) -> tuple[Optional[str], Optional[str]]:
        if path in self.cache:
            return self.cache[path]
        rel = _rel(path, self.old)
        if rel is None:
            res: tuple[Optional[str], Optional[str]] = (None, "outside_old_root")
        else:
            src, dst = Path(os.path.normpath(path)), self.new / rel
            if not src.is_file():
                res = (None, "source_missing")  # nothing to compare the copy with
            elif not dst.is_file():
                res = (None, "destination_missing")
            else:
                try:
                    res = (str(dst), None) if self._h(src) == self._h(dst) else (None, "hash_mismatch")
                except OSError as exc:
                    res = (None, f"unreadable: {exc}")
        self.cache[path] = res
        return res


def _plan(conn: sqlite3.Connection, m: _Mapper) -> tuple[list[dict], list[dict], dict[int, dict[str, Any]]]:
    rows_changed: list[dict] = []
    skipped: list[dict] = []
    updates: dict[int, dict[str, Any]] = {}
    cols = {r[1] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
    want = [c for c in (*PATH_COLUMNS, *JSON_PATH_COLUMNS) if c in cols]
    if not want:
        return rows_changed, skipped, updates
    for row in conn.execute(f"SELECT id, {', '.join(want)} FROM tracks ORDER BY id").fetchall():
        tid = row[0]
        for i, col in enumerate(want, 1):
            val = row[i]
            if not val:
                continue
            if col in JSON_PATH_COLUMNS:
                try:
                    data = json.loads(val)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                changed = False
                for name, p in list(data.items()):
                    if not isinstance(p, str):
                        continue
                    new, why = m.map(p)
                    if new:
                        rows_changed.append({"track_id": tid, "column": f"{col}.{name}", "old": p, "new": new})
                        data[name] = new
                        changed = True
                    elif why != "outside_old_root":
                        skipped.append({"track_id": tid, "column": f"{col}.{name}", "old": p, "reason": why})
                if changed:
                    updates.setdefault(tid, {})[col] = json.dumps(data, ensure_ascii=False)
            else:
                new, why = m.map(val)
                if new:
                    rows_changed.append({"track_id": tid, "column": col, "old": val, "new": new})
                    updates.setdefault(tid, {})[col] = new
                elif why != "outside_old_root":
                    skipped.append({"track_id": tid, "column": col, "old": val, "reason": why})
    return rows_changed, skipped, updates


def _backup(conn: sqlite3.Connection, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"aicollector-pre-relink-{time.strftime('%Y%m%d-%H%M%S')}.db"
    n = 1
    while out.exists():
        n += 1
        out = out.with_name(f"{out.stem.split('.')[0]}.{n}.db")
    target = sqlite3.connect(out)
    try:
        conn.backup(target)
    finally:
        target.close()
    check = sqlite3.connect(out)
    try:
        ok = check.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check.close()
    if ok != "ok":
        raise StorageError("backup_failed", f"the database backup failed its integrity check: {ok}", 500)
    return out


def relink(role: str, ctx: storage.Context, conn: sqlite3.Connection, *, live_db_path: Path,
           dry_run: bool = True, sample: int = 50) -> dict:
    """Plan (dry_run) or perform the relink for ``role`` on the connection ``conn`` (the live library database)."""
    if role not in RELINK_ROLES:
        raise StorageError("unsupported_role", f"relink is only for {', '.join(RELINK_ROLES)}", 422)
    mig = storage.load_settings(ctx).get("migrated", {}).get(role)
    if not mig:
        raise StorageError("no_verified_migration", "no completed, verified migration is recorded for this role", 409)
    old_root, new_root = Path(mig["from"]), Path(mig["to"])
    cur = storage.resolve(role, ctx)[0]
    if _key(cur) != _key(new_root):
        raise StorageError("location_changed", "the role's location changed after that migration; migrate again first", 409)
    db_here = storage.resolve("music_projects", ctx)[0] / "aicollector.db"
    if _key(live_db_path) != _key(db_here):
        raise StorageError("db_not_active", "the library database in use is not the one at the configured Music projects "
                           "location (restart the app after migrating it, then relink)", 409)
    if not new_root.is_dir():
        raise StorageError("destination_missing", f"{new_root} does not exist", 409)
    m = _Mapper(old_root, new_root)
    result: dict[str, Any] = {"role": role, "old_root": str(old_root), "new_root": str(new_root), "dry_run": dry_run,
                              "old_copy_retained": True}

    def finish(changed: list[dict], skipped: list[dict], n_tracks: int, **extra: Any) -> dict:
        result.update({"paths_to_update" if dry_run else "paths_updated": len(changed), "tracks": n_tracks,
                       "skipped_count": len(skipped), "rows": changed[:sample], "skipped": skipped[:sample],
                       "truncated": len(changed) > sample or len(skipped) > sample, **extra})
        return result

    if dry_run:
        changed, skipped, updates = _plan(conn, m)
        return finish(changed, skipped, len(updates))
    audit_id = storage._audit(ctx, "relink_start", role=role, old_root=str(old_root), new_root=str(new_root))
    backup_dir = storage.resolve("app_backups", ctx)[0]
    try:
        conn.commit()
        backup = _backup(conn, backup_dir)
        conn.execute("BEGIN IMMEDIATE")
        try:
            changed, skipped, updates = _plan(conn, m)
            for tid, cols in updates.items():
                sets = ", ".join(f"{c} = ?" for c in cols)
                conn.execute(f"UPDATE tracks SET {sets} WHERE id = ?", (*cols.values(), tid))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    except StorageError:
        storage._audit(ctx, "relink_end", audit_of=audit_id, role=role, ok=False, error="backup_failed")
        raise
    except Exception as exc:
        storage._audit(ctx, "relink_end", audit_of=audit_id, role=role, ok=False, error=str(exc))
        raise StorageError("relink_failed", f"relink rolled back, nothing changed: {exc}", 500) from exc
    storage._audit(ctx, "relink_end", audit_of=audit_id, role=role, ok=True, paths=len(changed), tracks=len(updates),
                   skipped=len(skipped), backup=str(backup))
    return finish(changed, skipped, len(updates), backup=str(backup), audit_id=audit_id)
