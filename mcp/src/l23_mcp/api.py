"""Thin async client for the local backend. Only loopback; maps failures to actionable errors."""
from __future__ import annotations

import json
from typing import Any

import httpx

from .config import Config
from .redact import clean_text


class ApiError(Exception):
    def __init__(self, code: str, message: str, hint: str, status: int | None = None,
                 details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.hint, self.status = code, message, hint, status
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": {"code": self.code, "message": self.message, "hint": self.hint}}


_HTTP_HINTS = {
    400: ("INVALID_INPUT", "Check the parameters and plan again."),
    401: ("AUTH_REQUIRED", "Set L23_API_TOKEN in the MCP server environment to the backend's per-launch token."),
    403: ("FORBIDDEN", "The backend refused the request (token, host or rights check). Open the desktop app to review."),
    404: ("NOT_FOUND", "That id does not exist (it may have been deleted or dismissed)."),
    409: ("CONFLICT", "The backend is busy or the engine is not ready; wait for the running job or check engines_list."),
    413: ("TOO_LARGE", "The payload is too large."),
    422: ("INVALID_INPUT", "The backend rejected the request shape; adjust the parameters."),
    502: ("ENGINE_UNAVAILABLE", "An engine did not answer; check engines_list and retry."),
    504: ("ENGINE_TIMEOUT", "The engine timed out; retry later."),
}


class Api:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None):
        # X-L23-Actor: mcp on EVERY call: the backend audits it as 'mcp' and never treats it as the trusted desktop UI
        # (it strips the UI-session header from such requests), so MCP can never attest rights or approve consent.
        headers = {"User-Agent": "l23-mcp/0.1", "X-L23-Actor": "mcp"}
        if cfg.token:
            headers["X-L23-Token"] = cfg.token
        self._c = httpx.AsyncClient(base_url=cfg.base_url, headers=headers, timeout=cfg.timeout, transport=transport)

    async def aclose(self) -> None:
        await self._c.aclose()

    async def request(self, method: str, path: str, *, json_body: Any = None, data: dict | None = None,
                      headers: dict | None = None, params: dict | None = None, timeout: float | None = None,
                      files: dict | None = None, raw: bool = False) -> Any:
        # timeout: a per-call limit in seconds (long engine calls); None keeps the client's own limit
        t = httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        try:
            r = await self._c.request(method, path, json=json_body, data=data, files=files, headers=headers, params=params, timeout=t)
        except httpx.ConnectError:
            raise ApiError("BACKEND_UNREACHABLE", "The L23 backend is not reachable on the configured local URL.",
                           "Start the L23 Music Studio backend (or desktop app), then retry.") from None
        except httpx.TimeoutException:
            raise ApiError("BACKEND_TIMEOUT", "The backend did not answer in time.", "Retry in a moment.") from None
        except httpx.HTTPError as exc:
            raise ApiError("BACKEND_ERROR", clean_text(f"Backend request failed: {exc.__class__.__name__}"),
                           "Check the backend is running.") from None
        if r.is_success:
            if raw:  # bytes stay inside this process (loopback); used only to hand a library track back to the backend
                return r.content
            try:
                return r.json()
            except ValueError:
                return {}
        raise self._map(r)

    @staticmethod
    def _map(r: httpx.Response) -> ApiError:
        code, hint = _HTTP_HINTS.get(r.status_code, ("BACKEND_ERROR", "Unexpected backend error; check the backend log."))
        msg = f"Backend returned HTTP {r.status_code}"
        try:
            body = r.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):  # L23 typed error (+ the additive keys of the 409 bodies, WP-21)
                extra = {k: body[k] for k in ("arrangement_id", "unresolved_mandatory", "preflight") if k in body}
                return ApiError(str(err.get("code") or code), clean_text(str(err.get("message") or msg)),
                                clean_text(str(err.get("hint") or hint)), r.status_code, extra)
            detail = body.get("detail")
            if isinstance(detail, str):
                msg = clean_text(detail)
            elif detail is not None:
                msg = clean_text(json.dumps(detail)[:300])
        return ApiError(code, msg, hint, r.status_code)

    async def get(self, path: str, **kw: Any) -> Any:
        return await self.request("GET", path, **kw)

    async def post(self, path: str, **kw: Any) -> Any:
        return await self.request("POST", path, **kw)
