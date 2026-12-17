"""Source-rights enforcement for the raw engine proxies (/api/{ace,sa3,sa3cpu,yue2,acemusic}/...) and the YuE2 upload.

These routes forward a request to an engine unchanged, so a browser, a script or the MCP server can start audio
generation / training here without going through the job queue. The gate runs in the backend, before anything is
forwarded: the same declaration, expiry, revocation and trust rules as the queue (source_rights.py).

Declaration transport: header ``X-L23-Source-Rights`` (JSON, same shape as ``request.source_rights``); an attestation
also needs the per-session ``X-L23-UI-Session`` header (never sent by MCP, and refused when ``X-L23-Actor: mcp``).

What needs a declaration (POST only):
* ace   ``release_task`` with an audio file part, or task_type cover / repaint / extract / lego / complete;
        ``v1/dataset/*``, ``v1/training/*`` (LoRA training from an audio folder) always (attested, trusted).
* sa3   ``v1/jobs`` with an ``audio`` file part (Stable Audio editor panels: audio-to-audio, inpaint, context audio) or
        task a2a / inpaint.
* yue2  ``v1/ui/upload`` (the audio reaches the engine; the issued server path is remembered with its declaration) and
        ``v1/tasks/run`` whose request names an audio file: the path must be one this backend issued for an upload.
* any   a body that names a server path / URL for audio (PATH_KEYS) is refused (path-in-body bypass).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Optional

from . import source_rights, store
from .errors import ErrorCode, L23Error

AUDIO_EXT = re.compile(r"(?i)\.(wav|mp3|flac|ogg|opus|m4a|aac|aif|aiff|wma)$")
_FILE_FIELDS = frozenset({"ctx_audio", "src_audio", "reference_audio", "audio", "file", "context_audio", "init_audio"})
_ACE_TRAIN = re.compile(r"v1/(dataset/(scan|load|save|auto_label_async|preprocess_async)|training/(start|export))")
_issued: dict[str, dict] = {}  # normalised server path returned by the YuE2 upload -> declaration it was issued under


def _norm(p: str) -> str:
    return p.replace("\\", "/").strip().casefold()


def issued_count() -> int:
    return len(_issued)


def reset_for_tests() -> None:
    _issued.clear()


async def _inspect(request) -> dict:
    """What the body carries: parsed JSON, text form fields and the audio file parts (field, name, sha256, size)."""
    ctype = (request.headers.get("content-type") or "").lower()
    body = await request.body()  # cached by Starlette: the forward still reads it
    out: dict[str, Any] = {"json": None, "fields": {}, "files": [], "body": body}
    if "multipart/form-data" in ctype or "application/x-www-form-urlencoded" in ctype:
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 - an unparsable multipart is refused below only if it names audio
            return out
        for k, v in form.multi_items():
            if hasattr(v, "filename") and getattr(v, "filename", None) is not None:
                data = await v.read()
                await v.seek(0)
                out["files"].append({"field": k, "name": v.filename, "size": len(data),
                                     "sha256": hashlib.sha256(data).hexdigest() if data else None})
            else:
                out["fields"][k] = str(v)
    elif body and ("json" in ctype or body[:1] in (b"{", b"[")):
        try:
            out["json"] = json.loads(body)
        except ValueError:
            pass
    return out


def _task(info: dict) -> str:
    j = info["json"] if isinstance(info["json"], dict) else {}
    f = info["fields"]
    return str(j.get("task_type") or f.get("task_type") or j.get("task") or f.get("task") or j.get("mode")
               or f.get("mode") or "").lower()


def _audio_strings(obj: Any, depth: int = 0) -> list[str]:
    if depth > 5:
        return []
    if isinstance(obj, str):
        return [obj] if AUDIO_EXT.search(obj.strip()) else []
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _audio_strings(v, depth + 1)]
    if isinstance(obj, list):
        return [s for v in obj[:200] for s in _audio_strings(v, depth + 1)]
    return []


def _decl(request) -> Optional[dict]:
    return source_rights.declaration_from_headers(request.headers)


async def enforce(prefix: str, method: str, path: str, request) -> None:
    """Raise L23Error (403) when this proxied call uses audio without valid source rights. Nothing is forwarded then."""
    if method.upper() != "POST":
        return
    actor = source_rights.actor_of(request.headers)
    info = await _inspect(request)
    task = _task(info)
    files = [f for f in info["files"] if f["field"] in _FILE_FIELDS and f["size"]]
    kind: Optional[str] = None
    path_check = True
    if prefix == "ace" and path == "release_task":
        if files or task in source_rights.SOURCE_TASKS:
            kind = "ace_release_task"
    elif prefix == "ace" and _ACE_TRAIN.fullmatch(path):
        kind, path_check = "ace_lora_training", False  # server-relative dataset folder by design (uploaded via /api/lora-dataset)
    elif prefix in ("sa3", "sa3cpu") and path == "v1/jobs":
        if files or task in source_rights.SOURCE_MODES:
            kind = "stable_audio_editor"
    elif prefix == "yue2" and path == "v1/ui/upload":
        kind = "yue2_upload"
    elif prefix == "yue2" and path == "v1/tasks/run":
        names = _audio_strings(info["json"])
        if names:
            kind = "yue2_task"
    try:
        if path_check:
            source_rights.reject_path_inputs(info["json"] if info["json"] is not None else {}, "body")
            source_rights.reject_path_inputs(info["fields"], "form")
        if kind is None:
            return
        if kind == "yue2_task":
            for name in _audio_strings(info["json"]):
                prior = _issued.get(_norm(name))
                if prior is None:
                    raise L23Error(ErrorCode.RIGHTS_REQUIRED, "audio can only be used from a file this app received "
                                   "(upload it first with a source-rights declaration); a server path is refused")
                # the declaration was validated as trusted when the file was uploaded; expiry / revocation are re-checked now
                source_rights.require_source_rights({k: v for k, v in prior.items() if k != "_sha256"}, kind=kind,
                                                    trusted=actor != "mcp", actor=actor, sha256=prior.get("_sha256"))
            return
        sha = max(files, key=lambda f: f["size"])["sha256"] if files else (
            hashlib.sha256(info["body"]).hexdigest() if kind == "yue2_upload" and info["body"] else None)
        rec = source_rights.require_for_request(request, kind=kind, sha256=sha)
        if kind == "ace_lora_training" and rec["basis"] != "attested":
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "training from audio needs a rights attestation (own_generated "
                           "tracks cannot be declared for a dataset folder)")
        info["decl"], info["sha256"] = rec, sha
    except L23Error as exc:
        if exc.code == ErrorCode.RIGHTS_REQUIRED and kind is None:  # path-in-body refusal
            store.append_audit(actor, "source.blocked", f"proxy:{prefix}", {"kind": "path_in_body", "path": path,
                                                                           "reason": exc.message})
        raise
    info["kind"] = kind
    request.state.l23_proxy_gate = info


def remember_upload(request, response_json: Any) -> None:
    """After a YuE2 upload succeeded: remember the server path the engine returned with the declaration it was
    accepted under, so a later tasks/run may use exactly that file (and is re-checked then)."""
    info = getattr(request.state, "l23_proxy_gate", None)
    if not info or info.get("kind") != "yue2_upload" or not isinstance(response_json, dict):
        return
    p = response_json.get("path")
    d = _decl(request)
    if isinstance(p, str) and p.strip() and d is not None:
        _issued[_norm(p)] = {**d, "_sha256": info.get("sha256")}
