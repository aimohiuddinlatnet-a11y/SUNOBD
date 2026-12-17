"""Generic reverse proxy: /api/{ace,yue2,sa3,acemusic}/* -> the active model's own REST API.

Mirrors the proxy pattern YuE2's own web-ui/server.py already uses for its
/v1/* passthrough (strip hop-by-hop headers, forward method/body/query as-is)
so both frontends can be written against a single same-origin API surface.

Only the upstream endpoints the frontend calls are forwarded (UPSTREAM_ALLOWLIST, derived from frontend/src/api
and the stores). Everything else under a proxy prefix is refused before anything is sent upstream. The API token
and the Authorization header are never forwarded to the engine.
"""
from __future__ import annotations

import re
from typing import Optional

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ..config import MODELS
from ..l23 import proxy_gate
from ..l23.errors import L23Error
from ..orchestrator.manager import manager
from ..orchestrator.state import ModelStatus

router = APIRouter(prefix="/api")

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "content-encoding", "content-length", "host",
}
# Credentials of the backend itself: never sent to an engine.
_NOT_FORWARDED = _HOP_BY_HOP | {"authorization", "x-l23-token", "cookie"}

_client = httpx.AsyncClient(timeout=None)

GET, POST, PUT = frozenset({"GET"}), frozenset({"POST"}), frozenset({"PUT"})
_ID = r"[A-Za-z0-9_\-]+"
_DIGITS = r"[0-9]+"

# proxy_prefix -> (methods, upstream path regex) rules. Paths are relative to the engine root, no leading slash.
# An unlisted prefix (e.g. "cover", which the frontend does not call through the proxy) has no rules: all refused.
UPSTREAM_ALLOWLIST: dict[str, tuple[tuple[frozenset[str], re.Pattern], ...]] = {}


def _rules(prefix: str, *entries: tuple[frozenset[str], str]) -> None:
    UPSTREAM_ALLOWLIST[prefix] = tuple((methods, re.compile(pattern)) for methods, pattern in entries)


# ACE-Step 1.5 (api/ace): api/aceStep.ts, api/aceStepTraining.ts, stores/aceStep.ts, stores/aiParts.ts
_rules(
    "ace",
    (GET, r"health"), (GET, r"v1/model_inventory"), (GET, r"v1/stats"), (GET, r"v1/audio"),
    (POST, r"v1/init"), (POST, r"release_task"), (POST, r"query_result"),
    (POST, r"cancel_task"), (POST, r"cancel_all_tasks"),
    (POST, r"v1/lora/load"), (POST, r"v1/lora/unload"), (POST, r"v1/lora/toggle"), (POST, r"v1/lora/scale"),
    (POST, r"v1/create_sample"),
    # LoRA training (api/aceStepTraining.ts). These take server-side paths in their bodies.
    (POST, r"v1/dataset/scan"), (POST, r"v1/dataset/load"), (POST, r"v1/dataset/save"),
    (GET, r"v1/dataset/samples"), (PUT, rf"v1/dataset/sample/{_DIGITS}"),
    (POST, r"v1/dataset/auto_label_async"), (GET, rf"v1/dataset/auto_label_status/{_ID}"),
    (POST, r"v1/dataset/preprocess_async"), (GET, rf"v1/dataset/preprocess_status/{_ID}"),
    (POST, r"v1/training/start"), (GET, r"v1/training/status"), (POST, r"v1/training/stop"),
    (POST, r"v1/training/export"),
)

# ACE Music V1 Flash (api/aceMusic.ts): the frontend uses /api/acemusic/api/... so the engine path starts "api/".
_rules(
    "acemusic",
    (GET, r"api/info"), (POST, r"api/sessions"),
    (GET, rf"api/sessions/{_ID}/events"), (POST, rf"api/sessions/{_ID}/stop"),
    (POST, rf"api/sessions/{_ID}/score"), (GET, rf"api/sessions/{_ID}/pcm"),
)

# YuE2 (api/yue2.ts)
_rules(
    "yue2",
    (GET, r"health"), (GET, r"v1/models"),
    (POST, r"v1/models/load"), (POST, r"v1/models/unload"),
    (POST, r"v1/ui/upload"), (POST, r"v1/tasks/run"),
)

# Stable Audio 3 (api/stableAudio.ts; /api/sa3 GPU and /api/sa3cpu device). The job report's audio URL is
# assumed to be v1/audio (not verified against external/sa3-server; see docs/audit/p3_followup.md).
_rules(
    "sa3",
    (GET, r"health"), (GET, r"v1/models"), (GET, r"v1/audio"),
    (POST, r"v1/models/load"), (POST, r"v1/jobs"), (POST, r"v1/jobs/query"),
    (POST, rf"v1/jobs/{_ID}/cancel"),
)


_BAD_PATH = re.compile(r"[A-Za-z0-9_\-./]+")


def check_upstream_path(prefix: str, method: str, path: str) -> Optional[tuple[int, str]]:
    """None when the request may be forwarded; otherwise (HTTP status, message) for the refusal.

    `path` is the decoded path after /api/{prefix}/. Malformed paths (traversal, absolute URLs, backslashes, query
    or fragment characters, percent signs, empty segments) are refused with 400 before the allowlist is consulted.
    """
    if not path or path.startswith("/") or path.endswith("/") or "//" in path:
        return 400, "malformed engine path"
    if any(seg in ("", ".", "..") for seg in path.split("/")) or not _BAD_PATH.fullmatch(path):
        return 400, "malformed engine path"
    rules = UPSTREAM_ALLOWLIST.get(prefix, ())
    method = method.upper()
    for methods, pattern in rules:
        if method in methods and pattern.fullmatch(path):
            return None
    return 404, "not an allowed engine endpoint"


class _UpstreamResponse(StreamingResponse):
    """Streams the engine's answer and closes the upstream response however the stream ends. The generator's own
    finally does not run when the client went away before the first chunk was asked for (the generator was never
    started), and a BackgroundTask does not run on a disconnect half way; this finally always does."""

    def __init__(self, *args, upstream: httpx.Response, **kwargs) -> None:
        super().__init__(*args, background=BackgroundTask(upstream.aclose), **kwargs)
        self._upstream = upstream

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._upstream.aclose()  # idempotent: a second close after the generator's is a no-op


async def _proxy_to(base_url: str, request: Request, path: str) -> Response:
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _NOT_FORWARDED}
    body = await request.body()
    url = httpx.URL(f"{base_url}/{path}", params=list(request.query_params.multi_items()))

    req = _client.build_request(
        request.method,
        url,
        headers=headers,
        content=body,
    )
    upstream = await _client.send(req, stream=True)
    response_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _HOP_BY_HOP}

    async def body_stream():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    return _UpstreamResponse(
        body_stream(),
        upstream=upstream,
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )


def _make_proxy_route(model_id: str):
    prefix = MODELS[model_id].proxy_prefix

    async def _route(request: Request, path: str = ""):
        refusal = check_upstream_path(prefix, request.method, path)
        if refusal is not None:
            return JSONResponse({"error": refusal[1]}, status_code=refusal[0])
        try:  # WP-03: source rights / trust / path-in-body, before anything reaches the engine
            await proxy_gate.enforce(prefix, request.method, path, request)
        except L23Error as exc:
            return JSONResponse(exc.to_dict(), status_code=exc.status)
        rs = manager.state.models[model_id]
        if rs.status != ModelStatus.RUNNING:
            return JSONResponse({"error": f"model '{model_id}' is not active"}, status_code=503)
        try:
            return await _proxy_to(MODELS[model_id].proxy_target, request, path)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"upstream request failed: {exc}"}, status_code=502)

    return _route


for _model_id, _definition in MODELS.items():
    router.add_api_route(
        f"/{_definition.proxy_prefix}/{{path:path}}",
        _make_proxy_route(_model_id),
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
