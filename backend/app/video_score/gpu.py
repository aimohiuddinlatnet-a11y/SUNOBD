"""GPU gate: one heavy GPU job at a time, shared with scripts/l23_generate.py via a lock FILE.

Lock convention (same as scripts/l23_generate.py): O_CREAT|O_EXCL create, content "<pid> <name>".
A lock whose pid is no longer alive is stale and is recovered. A busy gate raises the typed GPU_BUSY error.
An optional residency probe (callable returning True while an ACE engine is resident) also blocks the gate,
so the VLM never runs next to a resident ACE engine.
"""
from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from app.l23.errors import ErrorCode, L23Error

DEFAULT_LOCK = Path(__file__).resolve().parents[4] / "qa" / "evidence" / "5090" / "gpu.lock"

_residency_probe: Optional[Callable[[], bool]] = None
_mutex = threading.Lock()


_resident: dict[int, str] = {}     # pid -> label of resident engine processes started by this backend (worker)


def set_residency_probe(fn: Optional[Callable[[], bool]]) -> None:
    """Register a callable that returns True while an ACE engine holds the GPU."""
    global _residency_probe
    _residency_probe = fn


def register_resident(pid: int, label: str) -> None:
    """Mark a resident engine process (the persistent ACE-Step worker) from the moment it is spawned, before it has
    created the lock file, so the gate is closed during the worker's start-up window too."""
    with _mutex:
        _resident[int(pid)] = str(label)[:64]


def unregister_resident(pid: int) -> None:
    with _mutex:
        _resident.pop(int(pid), None)


def resident_engines() -> dict[int, str]:
    """Live resident engine processes (dead pids are dropped)."""
    with _mutex:
        for p in [p for p in _resident if not pid_alive(p)]:
            _resident.pop(p, None)
        return dict(_resident)


def gpu_resident() -> bool:
    """True while a registered worker is alive or the optional residency probe reports an engine."""
    if resident_engines():
        return True
    probe = _residency_probe
    return bool(probe is not None and probe())


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k32.GetLastError() == 5  # access denied: exists
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(path: Path) -> tuple[int, str]:
    """Return (pid, name); pid 0 when unreadable or malformed (treated as stale)."""
    try:
        txt = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return 0, ""
    head, _, rest = txt.partition(" ")
    return (int(head), rest) if head.isdigit() else (0, "")


def _busy(msg: str) -> L23Error:
    return L23Error(ErrorCode.GPU_BUSY, msg)


class GpuGate:
    def __init__(self, lock_path: Path | str | None = None):
        self.lock_path = Path(lock_path) if lock_path else DEFAULT_LOCK
        self._held = False

    def _try_create(self, name: str) -> bool:
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        try:
            os.write(fd, f"{os.getpid()} {name}".encode())
        finally:
            os.close(fd)
        return True

    def acquire(self, name: str = "vid_vlm") -> None:
        name = "".join(c for c in str(name) if c.isalnum() or c in "-_.")[:64] or "job"
        with _mutex:
            if self._held:
                raise _busy("this process already holds the GPU gate")
            for p in [p for p in _resident if not pid_alive(p)]:
                _resident.pop(p, None)
            if _resident:
                pid, lbl = next(iter(_resident.items()))
                raise _busy(f"a resident engine worker holds the GPU (pid {pid}, {lbl})")
            probe = _residency_probe
            if probe is not None and probe():
                raise _busy("an ACE-Step engine is resident on the GPU; unload it first")
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(2):
                if self._try_create(name):
                    self._held = True
                    return
                pid, holder = read_lock(self.lock_path)
                if pid and pid_alive(pid):
                    raise _busy(f"GPU lock held by pid {pid} ({holder or 'unknown'})")
                try:  # stale: holder is gone
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as e:
                    raise _busy(f"stale GPU lock could not be removed: {e.__class__.__name__}") from e
            raise _busy("GPU lock could not be acquired")

    def release(self) -> None:
        with _mutex:
            if not self._held:
                return
            self._held = False
            pid, _ = read_lock(self.lock_path)
            if pid == os.getpid():
                try:
                    self.lock_path.unlink()
                except OSError:
                    pass

    @property
    def held(self) -> bool:
        return self._held

    @contextmanager
    def hold(self, name: str = "vid_vlm") -> Iterator["GpuGate"]:
        self.acquire(name)
        try:
            yield self
        finally:
            self.release()


def gate(lock_path: Path | str | None = None) -> GpuGate:
    return GpuGate(lock_path)
