"""Managed-file cleanup with a persisted pending-deletions list (VID-076).

`remove_tree` deletes a directory under the video-score data root. Files that cannot be removed right now (Windows keeps
a file locked while a player/AV scanner/another process has it open) are recorded in the backend's existing
``pending_deletions`` table and retried by `sweep` (before every delete) and at the next backend start (app.main).
Nothing outside the data root is ever queued.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from . import jobs

_lock = threading.RLock()


def _root() -> Path:
    return jobs.data_root()


def _inside(p: Path) -> bool:
    try:
        p.resolve().relative_to(_root())
        return p.resolve() != _root()
    except (ValueError, OSError):
        return False


def _try_unlink(p: Path, tries: int = 3) -> bool:
    for i in range(tries):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(0.05 * (i + 1))
    return False


def _remove(p: Path) -> list[Path]:
    """Remove ``p`` (file or tree); return the files that could not be removed."""
    left: list[Path] = []
    if p.is_file() or p.is_symlink():
        return [] if _try_unlink(p) else [p]
    if not p.exists():
        return []
    for dp, dns, fns in os.walk(p, topdown=False):
        for fn in fns:
            fp = Path(dp) / fn
            if not _try_unlink(fp):
                left.append(fp)
        for dn in dns:
            try:
                (Path(dp) / dn).rmdir()
            except OSError:
                pass
    try:
        p.rmdir()
    except OSError:
        pass
    return left


def remove_tree(path: Path) -> dict:
    """Delete a managed file/dir. Returns {"removed": bool, "pending": n}: n locked files were queued in the backend's
    ``pending_deletions`` table (retried by `sweep` and at the next backend start, app.main)."""
    with _lock:
        p = Path(path)
        if not _inside(p):
            return {"removed": False, "pending": 0, "refused": True}
        left = _remove(p)
        if left:
            from .. import db
            db._add_pending_deletions([(x.resolve(), False) for x in left])
        return {"removed": not left, "pending": len(left)}


def sweep() -> dict:
    """Retry every pending deletion (the backend-wide table; same routine the backend runs at start), then drop empty
    husk directories of this module's managed trees."""
    with _lock:
        from .. import db
        removed, left = db.retry_pending_deletions()
        root = _root()
        for d in ("assets", "takes", "previews", "exports", "arrangements"):
            base = root / d
            if base.is_dir():
                for sub in list(base.iterdir()):
                    if sub.is_dir():
                        try:
                            sub.rmdir()
                        except OSError:
                            pass
        return {"cleaned": removed, "pending": left}


def pending() -> list[str]:
    """Pending deletions that live under this module's data root."""
    from .. import db
    root = str(_root())
    return [r["path"] for r in db.list_pending_deletions() if str(r["path"]).startswith(root)]
