from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

DEFAULT_BACKEND_PORT = 9000  # source/backend/run.bat: uvicorn ... --host 127.0.0.1 --port 9000
DEFAULT_URL = f"http://127.0.0.1:{DEFAULT_BACKEND_PORT}"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class Config:
    base_url: str = DEFAULT_URL
    token: str | None = None
    timeout: float = 20.0

    @classmethod
    def from_env(cls) -> "Config":
        url = os.getenv("L23_API_URL", "").strip() or DEFAULT_URL
        token = os.getenv("L23_API_TOKEN", "").strip() or None
        return cls(base_url=check_loopback(url), token=token)


def check_loopback(url: str) -> str:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or (p.hostname or "") not in LOOPBACK:
        raise ValueError("L23_API_URL must be a loopback http(s) URL (127.0.0.1 / localhost)")
    return url.rstrip("/")
