"""Central egress guard / Offline mode (SYS-003, GPU-006).

When offline mode is on, this process refuses every socket operation whose destination is not the local machine:
`socket.socket.connect/connect_ex/sendto` to a non-loopback address and `socket.getaddrinfo` for a non-loopback name
(a DNS lookup is already an outbound packet). The patch is installed once and the flag is read at call time, so
toggling needs no restart. Blocked attempts are counted and the last few are kept for the Settings page.

Offline is ON when L23_OFFLINE=1 (the desktop shell / owner) or the persisted switch `offline_mode.json` in the data
dir says so. Switching it on also exports HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / HF_DATASETS_OFFLINE so engine
subprocesses spawned afterwards inherit it.

Documented exceptions (nothing else is allowed through):
  * loopback (127.0.0.0/8, ::1, "localhost") and AF_UNIX - the UI, MCP and engine workers talk over loopback;
  * engine subprocesses are separate processes: this in-process guard does not patch them, they get the offline env flags
    and only ever talk to the loopback backend/engine ports (see docs/OFFLINE_MODE.md);
  * the model manager (app/model_manager.py) and the Hugging Face login are *explicit* network features and are refused
    here with a clear OFFLINE_MODE message instead of being silently skipped.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Optional

ENV_FLAG = "L23_OFFLINE"
_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
_lock = threading.Lock()
_installed = False
_runtime: Optional[bool] = None  # set by set_offline(); None = fall back to env / persisted file
_blocked: list[dict] = []
_blocked_count = 0
_orig: dict[str, Any] = {}


class OfflineBlocked(OSError):
    """Raised instead of a network call while offline mode is on."""


def _state_file() -> Path:
    base = os.environ.get("REMIQORA_DATA_DIR")
    if base:
        return Path(base) / "offline_mode.json"
    return Path(__file__).resolve().parent.parent / "data" / "offline_mode.json"


def is_offline() -> bool:
    if _runtime is not None:
        return _runtime
    if os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    try:
        return bool(json.loads(_state_file().read_text(encoding="utf-8")).get("offline"))
    except (OSError, ValueError, AttributeError):
        return False


def set_offline(value: bool, persist: bool = True) -> None:
    global _runtime
    _runtime = bool(value)
    if persist:
        try:
            f = _state_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"offline": bool(value), "changed": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
        except OSError:
            pass
    for k, v in _OFFLINE_ENV.items():
        if value:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)


def is_local_host(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "ignore")
    h = str(host).strip().strip("[]").lower()
    if h in ("", "localhost", "localhost.localdomain", "ip6-localhost", "::1"):
        return True
    h = h.split("%", 1)[0]
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _record(kind: str, target: Any) -> None:
    global _blocked_count
    with _lock:
        _blocked_count += 1
        _blocked.append({"kind": kind, "target": str(target)[:200], "at": time.strftime("%H:%M:%S")})
        del _blocked[:-20]


def _check(kind: str, host: Any) -> None:
    if is_offline() and not is_local_host(host):
        _record(kind, host)
        raise OfflineBlocked(f"Offline mode is on: outbound network access to {host!r} is blocked ({kind}).")


def _addr_host(address: Any) -> Any:
    if isinstance(address, tuple) and address:
        return address[0]
    return None  # AF_UNIX path (str) or malformed: not a network destination


def install() -> None:
    """Idempotent. Safe to call at import time; does nothing until offline mode is switched on."""
    global _installed
    if _installed:
        return
    _installed = True
    _orig.update(connect=socket.socket.connect, connect_ex=socket.socket.connect_ex, sendto=socket.socket.sendto,
                 getaddrinfo=socket.getaddrinfo)

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check("connect", _addr_host(address))
        return _orig["connect"](self, address)

    def connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check("connect_ex", _addr_host(address))
        return _orig["connect_ex"](self, address)

    def sendto(self, data, *args):
        if self.family in (socket.AF_INET, socket.AF_INET6) and args:
            _check("sendto", _addr_host(args[-1]))
        return _orig["sendto"](self, data, *args)

    def getaddrinfo(host, *a, **kw):
        _check("dns", host)
        return _orig["getaddrinfo"](host, *a, **kw)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = sendto  # type: ignore[method-assign]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    if is_offline():  # started offline: engine subprocesses spawned later inherit the flags
        for k, v in _OFFLINE_ENV.items():
            os.environ[k] = v


def require_online(what: str) -> None:
    """For explicit network features (model download, HF login): refuse early with a readable message."""
    if is_offline():
        from .l23.errors import ErrorCode, L23Error
        raise L23Error(ErrorCode.OFFLINE_MODE, f"{what} needs the network, and Offline mode is on.",
                       hint="Turn Offline mode off in Settings, then retry.", status=409)


def status() -> dict:
    with _lock:
        return {"offline": is_offline(), "blocked_count": _blocked_count, "recent_blocked": list(_blocked),
                "allowed": ["loopback (127.0.0.0/8, ::1, localhost)", "AF_UNIX"], "guard_installed": _installed,
                "subprocess_env": {k: os.environ.get(k) for k in _OFFLINE_ENV}}


def reset_for_tests() -> None:
    global _runtime, _blocked_count
    _runtime = None
    _blocked_count = 0
    _blocked.clear()
    for k in _OFFLINE_ENV:
        os.environ.pop(k, None)
