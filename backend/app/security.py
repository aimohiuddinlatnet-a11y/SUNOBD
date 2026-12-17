"""Request checks for a server that has no login and listens on the loopback address.

* Host: a page on another site can make the browser talk to 127.0.0.1 by pointing its own domain at it (DNS
  rebinding); the browser then sends that domain as the Host header. Only loopback names are served
  (127.0.0.1, localhost, [::1], any port), plus what REMIQORA_ALLOWED_HOSTS adds. When the server is told to
  listen elsewhere (REMIQORA_HOST other than a loopback address, e.g. 0.0.0.0 on a trusted LAN), the host check is
  off unless REMIQORA_ALLOWED_HOSTS names the hosts; "*" in it switches the check off too.
* Origin: a page on another site can still send a form or a fetch to http://127.0.0.1:<port> (CSRF). A state-
  changing request (POST, PUT, PATCH, DELETE) that carries an Origin header is refused (403) unless the origin is
  allowed. Requests without Origin (curl, the backend's own clients, the engines) are not affected.
  - Default (REMIQORA_STRICT_ORIGIN unset): any loopback origin, any port (the legacy behaviour, kept so existing
    dev setups keep working).
  - Strict (REMIQORA_STRICT_ORIGIN=1): only the request's own origin (same scheme, host and port as the Host
    header), loopback origins on the dev-server ports in REMIQORA_DEV_PORTS (default 5173,5174), and hosts named in
    REMIQORA_ALLOWED_HOSTS (with any port).
* API token (opt-in, REMIQORA_REQUIRE_TOKEN=1 or the L23_REQUIRE_TOKEN=1 alias): every /api request must carry
  the per-launch token in an "Authorization: Bearer <token>" or "X-L23-Token: <token>" header. The token is
  L23_API_TOKEN when that is set (the desktop app generates it and passes it to the backend), otherwise a random
  one generated for this process. Comparison is constant time. /api/health is the only exempt path. Non-/api
  paths (the built SPA) are not gated.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
from typing import Iterable, Optional
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
API_TOKEN_HEADER = "x-l23-token"
TOKEN_EXEMPT_PATHS = frozenset({"/api/health"})
DEFAULT_DEV_PORTS = frozenset({5173, 5174})
_TRUE = ("1", "true", "yes", "on")

_process_token: Optional[str] = None


def _bare(host: str) -> str:
    """The host name of a Host header value or netloc, lower case, without port and IPv6 brackets."""
    host = host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    if host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host.rstrip(".")


def allowed_hosts_from_env() -> Optional[frozenset[str]]:
    """The hosts to serve, or None when the host check is off (see the module docstring)."""
    extra = [h for h in (x.strip() for x in os.getenv("REMIQORA_ALLOWED_HOSTS", "").split(",")) if h]
    if "*" in extra:
        return None
    listen = os.getenv("REMIQORA_HOST", "").strip()
    if listen and _bare(listen) not in LOOPBACK_HOSTS and not extra:
        log.warning("listening on %s: the Host header check is off (set REMIQORA_ALLOWED_HOSTS to enable it)", listen)
        return None
    return LOOPBACK_HOSTS | {_bare(h) for h in extra}


def token_required_from_env() -> bool:
    """True when REMIQORA_REQUIRE_TOKEN (or the L23_REQUIRE_TOKEN alias) is set to a true value."""
    for name in ("REMIQORA_REQUIRE_TOKEN", "L23_REQUIRE_TOKEN"):
        if os.getenv(name, "").strip().lower() in _TRUE:
            return True
    return False


def api_token_from_env() -> str:
    """L23_API_TOKEN when set, else a random token generated once per process (never logged)."""
    global _process_token
    given = os.getenv("L23_API_TOKEN", "").strip()
    if given:
        return given
    if _process_token is None:
        _process_token = secrets.token_urlsafe(32)
    return _process_token


def strict_origin_from_env() -> bool:
    return os.getenv("REMIQORA_STRICT_ORIGIN", "").strip().lower() in _TRUE


def dev_ports_from_env() -> frozenset[int]:
    raw = os.getenv("REMIQORA_DEV_PORTS", "").strip()
    if not raw:
        return DEFAULT_DEV_PORTS
    ports = set()
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            ports.add(int(part))
    return frozenset(ports)


class LocalOnlyMiddleware:
    """Pure ASGI middleware doing the Host, Origin and (opt-in) API token checks above.

    Keyword arguments override the environment (used by tests); None means "read the environment".
    """

    def __init__(
        self,
        app,
        allowed_hosts: Optional[Iterable[str]] = (),
        *,
        use_env: bool = True,
        require_token: Optional[bool] = None,
        api_token: Optional[str] = None,
        strict_origin: Optional[bool] = None,
        dev_ports: Optional[Iterable[int]] = None,
    ) -> None:
        self.app = app
        if use_env:
            hosts = allowed_hosts_from_env()
            self.hosts = None if hosts is None else hosts | {_bare(h) for h in (allowed_hosts or ())}
        else:
            self.hosts = None if allowed_hosts is None else LOOPBACK_HOSTS | {_bare(h) for h in allowed_hosts}
        # hosts the operator named explicitly (any port allowed for them in strict mode)
        self.extra_hosts = frozenset() if self.hosts is None else self.hosts - LOOPBACK_HOSTS

        if require_token is None:
            require_token = token_required_from_env() if use_env else False
        self.require_token = bool(require_token)
        self._token = None
        if self.require_token:
            token = api_token or api_token_from_env()
            self._token = token.encode("utf-8")

        if strict_origin is None:
            strict_origin = strict_origin_from_env() if use_env else False
        self.strict_origin = bool(strict_origin)
        self.dev_ports = frozenset(dev_ports) if dev_ports is not None else (
            dev_ports_from_env() if use_env else DEFAULT_DEV_PORTS)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        host = headers.get("host", "")
        if self.hosts is not None and _bare(host) not in self.hosts:
            await self._reject(scope, send, 400, "Invalid host header")
            return
        path = scope.get("path") or ""
        if self.require_token and self._is_gated(path) and not self._token_ok(headers):
            await self._reject(scope, send, 401, "API token required")
            return
        method = scope.get("method", "GET").upper() if scope["type"] == "http" else "GET"
        origin = headers.get("origin")
        if origin is not None and (scope["type"] == "websocket" or method in UNSAFE_METHODS) and not self._origin_ok(origin, host):
            await self._reject(scope, send, 403, "cross-origin request refused")
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _is_gated(path: str) -> bool:
        return (path == "/api" or path.startswith("/api/")) and path not in TOKEN_EXEMPT_PATHS

    def _token_ok(self, headers: dict) -> bool:
        """True when the Authorization (Bearer) or X-L23-Token header carries the token. Constant-time compare."""
        candidates = []
        auth = headers.get("authorization", "").strip()
        if auth[:7].lower() == "bearer ":
            candidates.append(auth[7:].strip())
        candidates.append(headers.get(API_TOKEN_HEADER, "").strip())
        ok = False
        for candidate in candidates:
            if candidate and hmac.compare_digest(candidate.encode("utf-8"), self._token):
                ok = True  # no early return: every candidate is compared
        return ok

    def _origin_ok(self, origin: str, host: str) -> bool:
        try:
            parts = urlsplit(origin.strip())
            port = parts.port
        except ValueError:
            return False
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return False  # "null" (sandboxed frames, file:), extension schemes, ...
        name = (parts.hostname or "").lower()
        # same origin as the request itself (the Host header the host check let through)
        if parts.netloc.lower() == host.strip().lower():
            return True
        if not self.strict_origin:
            return name in LOOPBACK_HOSTS or (self.hosts is not None and name in self.hosts)
        if name in LOOPBACK_HOSTS and port in self.dev_ports:
            return True
        return name in self.extra_hosts

    @staticmethod
    async def _reject(scope, send, status: int, detail: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
