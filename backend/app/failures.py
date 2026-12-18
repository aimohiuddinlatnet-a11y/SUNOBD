"""Clean, structured failure messages for resource exhaustion (SYS-006): disk full and GPU/system out-of-memory.

``classify(exc_or_text)`` -> ``{"code": "DISK_FULL" | "GPU_OOM" | "RAM_OOM", "message": ...}`` or None. The queue shows the
message instead of a raw traceback line; the HTTP layer answers 507 with the same code (install(app)). Nothing is
guessed from partial matches of unrelated errors: only the well-known error texts of Windows/Python/SQLite/CUDA/PyTorch.
"""
from __future__ import annotations

import errno
import re
import sqlite3
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

DISK_MSG = ("The disk is full: nothing was saved and no partial file was kept. Free some disk space "
            "(or move the Generated music / Music projects folders in Settings) and run it again.")
GPU_MSG = ("The GPU ran out of memory: the take was not saved. Close other GPU programs, lower the duration / batch size "
           "or pick a lighter model, then run it again.")
RAM_MSG = ("The computer ran out of memory: the take was not saved. Close other programs or lower the batch size, "
           "then run it again.")

_GPU = re.compile(r"cuda[^\n]{0,40}out of memory|out of memory[^\n]{0,60}cuda|cudaErrorMemoryAllocation|"
                  r"torch\.(cuda\.)?OutOfMemoryError|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED|"
                  r"CUDNN_STATUS_ALLOC_FAILED|not enough memory resources are available to process this command"
                  r"|failed to allocate[^\n]{0,40}(GPU|device|VRAM)", re.I)
_DISK = re.compile(r"No space left on device|there is not enough space on the disk|disk is full|database or disk is full|"
                   r"\[Errno 28\]|\[WinError 112\]|ENOSPC|disk full", re.I)
_RAM = re.compile(r"MemoryError|DefaultCPUAllocator: not enough memory|std::bad_alloc|Unable to allocate [\d.]+ [KMGT]i?B", re.I)


def classify(exc: Any) -> Optional[dict[str, str]]:
    text = exc if isinstance(exc, str) else f"{exc.__class__.__name__}: {exc}"
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        return {"code": "DISK_FULL", "message": DISK_MSG}
    if isinstance(exc, sqlite3.OperationalError) and "disk is full" in str(exc).lower():
        return {"code": "DISK_FULL", "message": DISK_MSG}
    if isinstance(exc, MemoryError):
        return {"code": "RAM_OOM", "message": RAM_MSG}
    if _GPU.search(text):
        return {"code": "GPU_OOM", "message": GPU_MSG}
    if _DISK.search(text):
        return {"code": "DISK_FULL", "message": DISK_MSG}
    if _RAM.search(text):
        return {"code": "RAM_OOM", "message": RAM_MSG}
    return None


def humanize(exc: Any, fallback: Optional[str] = None) -> str:
    c = classify(exc)
    if c:
        return f"{c['message']} [{c['code']}]"
    return fallback if fallback is not None else (str(exc) or exc.__class__.__name__)


def install(app: FastAPI) -> None:
    """HTTP 507 + {code, message} for a disk-full/OOM that escapes a route (instead of an opaque 500)."""
    async def _handler(_: Request, exc: Exception) -> JSONResponse:
        c = classify(exc)
        if c is None:
            raise exc
        return JSONResponse({"error": c["message"], "code": c["code"], "detail": c["message"]}, status_code=507)

    app.add_exception_handler(OSError, _handler)
    app.add_exception_handler(sqlite3.OperationalError, _handler)
    app.add_exception_handler(MemoryError, _handler)
