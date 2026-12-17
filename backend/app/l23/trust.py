"""Per-session trust secret for rights decisions (consent review, voice activation, export, ...).

Replaces the old static "X-L23-Trusted-UI: 1" header (audit D-C3). A random secret is created when the backend
process starts (or taken from L23_UI_SESSION_SECRET when the desktop shell generates it and passes it down). It is
handed only to the served UI through POST /api/l23/ui-session, which requires a loopback peer AND a browser Origin
header that is a loopback origin (or the request's own origin). The MCP server never calls that endpoint and never
sends the secret, so it cannot approve consent. The secret is compared in constant time and never logged.

Limit: a hostile local process that forges an Origin header can still fetch the secret; this closes the "any client
that knows a constant" hole, not a fully compromised local user session.
"""
from __future__ import annotations

import hmac
import os
import secrets
from typing import Optional
from urllib.parse import urlsplit

from .errors import ErrorCode, L23Error

UI_SESSION_HEADER = "X-L23-UI-Session"
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
_secret: Optional[str] = None


def session_secret() -> str:
    global _secret
    if _secret is None:
        _secret = os.getenv("L23_UI_SESSION_SECRET", "").strip() or secrets.token_urlsafe(32)
    return _secret


def reset_for_tests(value: Optional[str] = None) -> None:
    global _secret
    _secret = value


def is_trusted(value: Optional[str]) -> bool:
    if not value:
        return False
    return hmac.compare_digest(value.encode("utf-8"), session_secret().encode("utf-8"))


def require_trusted(value: Optional[str], what: str) -> None:
    if not is_trusted(value):
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, f"{what} is only available from the trusted desktop UI",
                       hint=f"Use the desktop app; it sends the per-session {UI_SESSION_HEADER} header.", status=403)


def bootstrap_allowed(client_host: Optional[str], origin: Optional[str], host: Optional[str]) -> bool:
    """Loopback peer plus an allowed Origin (loopback host, or equal to the request's own Host)."""
    if (client_host or "").lower() not in _LOOPBACK:
        return False
    if not origin:
        return False
    try:
        parts = urlsplit(origin.strip())
        parts.port  # noqa: B018 - validates the port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return False
    name = (parts.hostname or "").lower()
    if name in _LOOPBACK:
        return True
    return bool(host) and parts.netloc.lower() == host.strip().lower() and name in _LOOPBACK
