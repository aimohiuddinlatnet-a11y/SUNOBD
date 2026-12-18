"""Local roles and permission checks (LIB-015).

Local-first model: there are no accounts. Without an admin PIN the app is in "open" mode and everything is allowed (the
behaviour before this module). Once an admin PIN is set, every *admin action* (see ADMIN_ACTIONS) needs an unlocked
admin session (header ``X-L23-Admin-Token`` from POST /api/local/permissions/unlock); the rest of the app is the
"standard" role. A refused operation is answered 403 ``ADMIN_REQUIRED`` and written to the hash-chained audit log
(action ``permission.denied``). The PIN is stored salted and scrypt-hashed in the settings table, never in clear.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from typing import Callable, Optional

from fastapi import HTTPException, Request

from . import db
from .l23 import store

PIN_KEY = "local_admin_pin"
HEADER = "X-L23-Admin-Token"
SESSION_TTL_S = 30 * 60
MAX_FAILS = 5
LOCKOUT_S = 60
MIN_PIN = 4

# action id -> what it protects (shown in the UI matrix)
ADMIN_ACTIONS: dict[str, str] = {
    "library.purge": "Delete tracks for good / empty the trash",
    "library.project_delete": "Delete an editor project",
    "library.collection_delete": "Delete a playlist or album",
    "library.folder_delete": "Delete a folder",
    "backup.restore": "Restore the library from a backup",
    "backup.delete": "Delete a backup",
    "permissions.manage": "Change or remove the admin PIN",
}

_lock = threading.Lock()
_sessions: dict[str, float] = {}
_fails: dict[str, list[float]] = {}


def _hash(pin: str, salt: bytes) -> str:
    return hashlib.scrypt(pin.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()


def pin_set() -> bool:
    return bool(db.get_setting(PIN_KEY, ""))


def _verify_pin(pin: str) -> bool:
    raw = db.get_setting(PIN_KEY, "")
    if not raw or ":" not in raw:
        return False
    salt_hex, want = raw.split(":", 1)
    return hmac.compare_digest(_hash(pin or "", bytes.fromhex(salt_hex)), want)


def set_pin(pin: str) -> None:
    if not isinstance(pin, str) or len(pin) < MIN_PIN or len(pin) > 128:
        raise ValueError(f"the PIN must be {MIN_PIN} to 128 characters")
    salt = secrets.token_bytes(16)
    db.set_setting(PIN_KEY, f"{salt.hex()}:{_hash(pin, salt)}")


def clear_pin() -> None:
    db.set_setting(PIN_KEY, "")
    with _lock:
        _sessions.clear()


def _audit(action: str, subject: str, details: Optional[dict] = None) -> None:
    try:
        store.append_audit("local", action, subject, details or {})
    except Exception:  # noqa: BLE001 - never let the audit itself break the request
        pass


def unlock(pin: str, client: str = "local") -> str:
    """A session token for a correct PIN; raises PermissionError(msg) when wrong or locked out."""
    now = time.time()
    with _lock:
        recent = [t for t in _fails.get(client, []) if now - t < LOCKOUT_S]
        _fails[client] = recent
        if len(recent) >= MAX_FAILS:
            _audit("permission.lockout", "admin", {"retry_after_s": int(LOCKOUT_S - (now - recent[0]))})
            raise PermissionError(f"too many wrong PINs; try again in {int(LOCKOUT_S - (now - recent[0])) + 1} s")
    if not pin_set():
        raise PermissionError("no admin PIN is set")
    if not _verify_pin(pin):
        with _lock:
            _fails.setdefault(client, []).append(now)
        _audit("permission.unlock_failed", "admin")
        raise PermissionError("wrong PIN")
    token = secrets.token_urlsafe(24)
    with _lock:
        _sessions[token] = now + SESSION_TTL_S
        _fails.pop(client, None)
    _audit("permission.unlock", "admin")
    return token


def lock(token: Optional[str]) -> None:
    with _lock:
        _sessions.pop(token or "", None)


def is_admin(token: Optional[str]) -> bool:
    if not pin_set():
        return True  # open mode: single local user, as before
    now = time.time()
    with _lock:
        for t in [t for t, exp in _sessions.items() if exp < now]:
            _sessions.pop(t, None)
        return bool(token) and _sessions.get(token, 0) > now


def role(token: Optional[str]) -> str:
    if not pin_set():
        return "open"
    return "admin" if is_admin(token) else "standard"


def enforce(request: Request, action: str) -> None:
    """Raises 403 ADMIN_REQUIRED (and audits it) when `action` needs admin and the request has no admin session."""
    token = request.headers.get(HEADER)
    if is_admin(token):
        return
    _audit("permission.denied", action, {"action": action, "method": request.method, "path": request.url.path})
    raise HTTPException(status_code=403, detail={"code": "ADMIN_REQUIRED", "action": action,
                                                 "message": "This action needs the admin PIN (unlock it in Data safety)."})


def guard(action: str) -> Callable[[Request], None]:
    """FastAPI dependency: Depends(local_perms.guard("backup.restore"))."""
    def _dep(request: Request) -> None:
        enforce(request, action)
    return _dep
