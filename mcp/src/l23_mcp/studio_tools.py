"""General (music, non-video) MCP tools: MCP-004, MCP-006, MCP-007, MCP-008, MCP-010 (docs/MCP_DESIGN.md "Studio tools").

Bound only to routes that exist in the backend (see the design doc for the exact missing ones). Rules shared with the
vs_* tools: every mutation is PROPOSE -> APPROVE (one-time approval id bound to scope, target revision and change hash,
approvals.py); no path/URL/shell/model/consent parameter exists; rights and consent are the backend's (this server only
dry-runs `/api/l23/jobs/check` and never grants anything); the one heavy GPU job rule is checked before an approval is
consumed; errors are structured; output is redacted.

"Revision" here is a content hash of the target as the backend reports it (tracks, collections, projects have no
backend revision counter): a stale proposal is rejected when the target changed between propose and apply. The backend
has no If-Match, so a write that lands between our re-read and our PUT cannot be detected (documented gap).
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any, Awaitable, Callable

from .api import Api, ApiError
from .approvals import ApprovalError, ApprovalStore
from .arrange_tools import structured
from .plans import PlanError, canonical_hash
from .redact import clean_text, redact

STUDIO_TOOL_NAMES = (
    "voices_list", "voice_select", "voice_export_check",
    "library_get_track", "collections_list", "library_propose_change", "library_apply_change", "library_change_log",
    "timeline_get", "timeline_propose_edit", "timeline_apply_edit", "timeline_propose_undo",
    "analysis_status", "analysis_propose", "analysis_apply", "analysis_cancel",
    "capability_report", "resource_provenance")

ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PURPOSES = ("render", "preview", "training", "export")
LIBRARY_KINDS = ("track_update", "track_trash", "track_restore", "collection_create", "collection_rename",
                 "collection_delete", "collection_add_track", "collection_remove_track", "project_create",
                 "project_rename")
ANALYSIS_KINDS = ("stems", "midi")
MIDI_SOURCES = ("mix", "vocals", "drums", "bass", "other")
LIB_SCOPE, ACTOR = "library", {"X-L23-Actor": "mcp"}
RETRYABLE = {"GPU_BUSY", "BACKEND_TIMEOUT", "BACKEND_UNREACHABLE", "ENGINE_TIMEOUT", "ENGINE_UNAVAILABLE"}
MAX_TIMELINE_OPS = 50

# Static licence/provenance policy MCP reports. Source: BUG_REGISTER.md (B016), CLAUDE.md (YuE2). The backend exposes no
# licence data, so this table is MCP-owned, labelled as policy (not a measurement) and must be updated with the registers.
LICENCE_FLAGS: dict[str, dict[str, Any]] = {
    "demucs": {"component": "Demucs pretrained weights", "state": "UNCLEAR", "bug": "B016", "release_blocker": True,
               "allowed_use": "internal qualification only", "bundling": False, "commercial_claims": False},
    "yue2": {"component": "YuE2", "state": "BLOCKED", "company_use_blocked": True, "release_blocker": True,
             "allowed_use": "company use blocked until written permission", "bundling": False},
}
AI_OUTPUT_MODELS = {"yue2", "ace_step", "stable_audio", "ace_music", "cover"}
HUMAN_ORIGIN_MODELS = {"editor", "upload"}


def _int_id(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PlanError(f"{what} must be a positive integer")
    return value


def _name(value: Any, what: str = "name") -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 120 or any(ord(c) < 32 for c in value):
        raise PlanError(f"{what} must be 1-120 printable characters")
    return value.strip()


def _num(value: Any, what: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
        raise PlanError(f"{what} must be a number from {lo} to {hi}")
    return float(value)


def _sid(value: Any, what: str) -> str:
    if not isinstance(value, str) or not ID_RE.match(value):
        raise PlanError(f"{what} is malformed")
    return value


def _approval_needed(reason: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "status": "needs_desktop_approval", "approval_reason": reason,
            "next_step": "Open the L23 Music Studio desktop app and review the rights/consent there; this server cannot "
                         "grant it. Nothing was changed.", **extra}


def not_available(feature: str, missing_routes: list[str], hint: str) -> dict[str, Any]:
    out = structured("NOT_AVAILABLE", f"{feature} is not available: the backend has no such route", {
        "missing_routes": missing_routes}, False, hint)
    out["status"] = "not_available"
    return out


def _apply_timeline_ops(data: dict[str, Any], ops: list[dict[str, Any]]) -> list[str]:
    """Apply whitelisted edit ops to a project data dict in place; returns human lines. Raises PlanError."""
    lanes = data.get("lanes")
    if not isinstance(lanes, list):
        raise PlanError("this project has no timeline lanes (it is not a timeline project)")
    lines: list[str] = []

    def lane_of(lid: str) -> dict[str, Any]:
        for ln in lanes:
            if isinstance(ln, dict) and ln.get("id") == lid:
                return ln
        raise PlanError(f"lane '{lid}' does not exist in this project")

    def clip_of(lid: str, cid: str) -> dict[str, Any]:
        for c in lane_of(lid).get("clips") or []:
            if isinstance(c, dict) and c.get("id") == cid:
                return c
        raise PlanError(f"clip '{cid}' does not exist in lane '{lid}'")

    for op in ops:
        kind = op["op"]
        if kind == "rename_lane":
            lane_of(op["lane_id"])["name"] = op["name"]
        elif kind == "move_clip":
            clip_of(op["lane_id"], op["clip_id"])["timelineStart"] = op["timeline_start"]
        elif kind == "trim_clip":
            c = clip_of(op["lane_id"], op["clip_id"])
            if op["trim_end"] <= op["trim_start"]:
                raise PlanError("trim_end must be greater than trim_start")
            c["trimStart"], c["trimEnd"] = op["trim_start"], op["trim_end"]
        elif kind == "set_clip_fades":
            c = clip_of(op["lane_id"], op["clip_id"])
            c["fadeInDuration"], c["fadeOutDuration"] = op["fade_in"], op["fade_out"]
        elif kind == "set_clip_muted":
            clip_of(op["lane_id"], op["clip_id"])["muted"] = op["muted"]
        elif kind == "remove_clip":
            ln = lane_of(op["lane_id"])
            clip_of(op["lane_id"], op["clip_id"])
            ln["clips"] = [c for c in ln["clips"] if c.get("id") != op["clip_id"]]
        else:  # pragma: no cover - validated earlier
            raise PlanError(f"unknown op {kind}")
        lines.append(f"{kind} " + " ".join(f"{k}={v}" for k, v in op.items() if k != "op"))
    return lines


def _clean_ops(ops: Any) -> list[dict[str, Any]]:
    if not isinstance(ops, list) or not 1 <= len(ops) <= MAX_TIMELINE_OPS:
        raise PlanError(f"ops must be a list of 1 to {MAX_TIMELINE_OPS} edit operations")
    out: list[dict[str, Any]] = []
    for raw in ops:
        if not isinstance(raw, dict) or not isinstance(raw.get("op"), str):
            raise PlanError("each op must be an object with an 'op' name")
        k, o = raw["op"], {"op": raw["op"]}
        allowed: dict[str, tuple[str, ...]] = {
            "rename_lane": ("lane_id", "name"), "move_clip": ("lane_id", "clip_id", "timeline_start"),
            "trim_clip": ("lane_id", "clip_id", "trim_start", "trim_end"),
            "set_clip_fades": ("lane_id", "clip_id", "fade_in", "fade_out"),
            "set_clip_muted": ("lane_id", "clip_id", "muted"), "remove_clip": ("lane_id", "clip_id")}
        if k not in allowed:
            raise PlanError(f"op '{k}' is not supported", f"Supported ops: {sorted(allowed)}")
        extra = set(raw) - set(allowed[k]) - {"op"}
        if extra:
            raise PlanError(f"op '{k}' does not accept {sorted(extra)}")
        for f in allowed[k]:
            if f not in raw:
                raise PlanError(f"op '{k}' needs '{f}'")
            v = raw[f]
            if f in ("lane_id", "clip_id"):
                o[f] = _sid(v, f)
            elif f == "name":
                o[f] = _name(v)
            elif f == "muted":
                if not isinstance(v, bool):
                    raise PlanError("muted must be true or false")
                o[f] = v
            else:
                o[f] = _num(v, f, 0, 86400)
        out.append(o)
    return out


def register_studio_tools(mcp: Any, api: Api, approvals: ApprovalStore) -> None:
    snapshots: dict[str, dict[str, Any]] = {}      # undo snapshots of project data, in memory only (never persisted)

    def tool(fn: Callable[..., Awaitable[dict[str, Any]]]):
        async def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            try:
                return await fn(*a, **kw)
            except ApprovalError as exc:
                return structured(exc.code, exc.message, exc.details, exc.retryable, exc.hint)
            except PlanError as exc:
                return structured("INVALID_INPUT", exc.message, None, False, exc.hint)
            except ApiError as exc:
                if exc.code in ("RIGHTS_REQUIRED", "CONSENT_REVOKED", "CONSENT_EXPIRED", "CONSENT_REQUIRED"):
                    out = _approval_needed(f"{exc.code}: {exc.message}")
                    out.update(error={"code": exc.code, "message": clean_text(exc.message), "hint": clean_text(exc.hint)})
                    return out
                return structured(exc.code, exc.message, exc.details, None, exc.hint)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return mcp.tool()(wrapper)

    # -- shared -----------------------------------------------------------------------------------------------------
    async def gpu_busy() -> dict[str, Any]:
        jobs = (await api.get("/api/jobs")).get("jobs") or []
        active = [j.get("id") for j in jobs if j.get("status") in ("queued", "running")]
        return {"busy": bool(active), "active_job_ids": active[:10]}

    def issue(kind: str, scope: str, revision: str, change: dict[str, Any], summary: dict[str, Any], tool_name: str) -> dict[str, Any]:
        pr = approvals.propose(kind, scope, revision, change, summary)
        return {"ok": True, "status": "proposed", "applied": False, "kind": kind, "scope": scope,
                "approval_id": pr.approval_id, "change_hash": pr.change_hash, "revision": pr.revision_id,
                "expires_in_s": int(approvals.ttl), "summary": summary,
                "next_step": f"Review the summary. To execute call {tool_name} with approval_id and expected_hash="
                             "change_hash. Nothing has been changed."}

    async def tracks() -> list[dict[str, Any]]:
        return (await api.get("/api/tracks")).get("data") or []

    async def collections() -> list[dict[str, Any]]:
        return (await api.get("/api/collections")).get("data") or []

    def _track_rev(t: dict[str, Any]) -> str:
        return canonical_hash({"id": t.get("id"), "title": t.get("title"), "favorite": bool(t.get("favorite")),
                               "tags": sorted(t.get("tags") or []), "trashed": t.get("trashed_at")})[:32]

    def _proj_rev(p: dict[str, Any]) -> str:
        return canonical_hash({"id": p.get("id"), "name": p.get("name"), "updated_at": p.get("updated_at"),
                               "data": p.get("data")})[:32]

    def _track_out(t: dict[str, Any]) -> dict[str, Any]:
        from .server import _track
        return {**_track(t), "revision": _track_rev(t), "provenance": _prov(t)}

    def _prov(t: dict[str, Any]) -> dict[str, Any]:
        model = str(t.get("model") or "")
        ai = model in AI_OUTPUT_MODELS
        lic = {k: v for k, v in LICENCE_FLAGS.items() if k == model}
        return {"model": model or None, "ai_output": ai, "origin": ("generated" if ai else "imported" if model in HUMAN_ORIGIN_MODELS else "unknown"),
                "created_at": t.get("created_at"), "licence_flags": lic,
                "engine_version": None, "model_revision": None,
                "note": "engine_version/model_revision are not exposed by the backend (NOT_AVAILABLE)"}

    # ======================= MCP-004 voice profile selection (list/select only) =====================================
    async def _profiles() -> list[dict[str, Any]]:
        try:
            return (await api.get("/api/l23/voice-profiles")).get("items") or []
        except ApiError as exc:
            if exc.status == 404:
                raise ApiError("NOT_AVAILABLE", "the backend has no voice-profile route", "Voice selection is unavailable.") from None
            raise

    def _profile(p: dict[str, Any]) -> dict[str, Any]:
        return {"id": p.get("id"), "name": clean_text(str(p.get("name") or ""), 80), "status": p.get("status"),
                "owner": clean_text(str(p.get("owner") or ""), 80), "consent_id": p.get("consent_id"),
                "model_version": p.get("model_version"), "created_at": p.get("created_at")}

    @tool
    async def voices_list() -> dict[str, Any]:
        """List voice profiles (safe metadata only: id, name, status, consent id). Cannot create, clone or grant consent."""
        try:
            items = await _profiles()
        except ApiError as exc:
            if exc.code == "NOT_AVAILABLE":
                return not_available("voice profile listing", ["GET /api/l23/voice-profiles"], exc.hint)
            raise
        return {"ok": True, "total": len(items), "profiles": [_profile(p) for p in items[:50]],
                "consent_note": "Consent is granted and reviewed only in the desktop app."}

    @tool
    async def voice_select(voice_id: str, purpose: str = "render", project_id: int | None = None,
                                   commercial: bool = False) -> dict[str, Any]:
        """Check that a voice profile may be used for a purpose (backend dry run, nothing recorded). Returns the profile id to
        pass to plan_job when the backend allows it; an expired, revoked, wrong-purpose or wrong-project consent is denied
        with the backend's typed code. Never grants or extends consent."""
        voice_id = _sid(voice_id, "voice_id")
        if purpose not in PURPOSES:
            raise PlanError(f"purpose must be one of {list(PURPOSES)}")
        if project_id is not None:
            _int_id(project_id, "project_id")
        try:
            items = await _profiles()
        except ApiError as exc:
            if exc.code == "NOT_AVAILABLE":
                return not_available("voice profile selection", ["GET /api/l23/voice-profiles"], exc.hint)
            raise
        prof = next((p for p in items if p.get("id") == voice_id), None)
        if prof is None:
            return structured("NOT_FOUND", "no such voice profile", None, False, "Use an id from voices_list.")
        body: dict[str, Any] = {"voice_profile_id": voice_id, "purpose": purpose, "commercial": bool(commercial)}
        if project_id is not None:
            body["project_id"] = str(project_id)
        try:
            chk = await api.post("/api/l23/jobs/check", json_body=body)
        except ApiError as exc:
            return {"ok": True, "selected": False, "profile": _profile(prof), "purpose": purpose,
                    "denied": {"code": exc.code, "message": clean_text(exc.message), "hint": clean_text(exc.hint)},
                    "next_step": "Review or renew the consent in the desktop app; this server cannot."}
        return {"ok": True, "selected": True, "profile": _profile(prof), "purpose": purpose,
                "rights": redact(chk.get("rights") or {}),
                "use_with": {"tool": "plan_job", "parameters": {"voice_profile_id": voice_id, "purpose": purpose}},
                "note": "Voice jobs are still never submitted from MCP: plan_job returns needs_desktop_approval."}

    @tool
    async def voice_export_check(track_id: int, project_id: int | None = None, commercial: bool = False) -> dict[str, Any]:
        """VOX-012 dry run: may this library track be exported? Tracks made with a voice profile need a consent that
        allows 'export' for the project and the commercial flag and has not expired or been revoked. Nothing is
        exported or recorded; exporting itself is done in the desktop app."""
        _int_id(track_id, "track_id")
        q: dict[str, Any] = {"track_id": track_id, "commercial": "true" if commercial else "false"}
        if project_id is not None:
            q["project_id"] = str(_int_id(project_id, "project_id"))
        try:
            chk = await api.get("/api/l23/voice/export-check", params=q)
        except ApiError as exc:
            if exc.status == 404 and exc.code not in ("INVALID_INPUT",):
                return not_available("voice export check", ["GET /api/l23/voice/export-check"], exc.hint)
            return {"ok": True, "track_id": track_id, "exportable": False,
                    "denied": {"code": exc.code, "message": clean_text(exc.message), "hint": clean_text(exc.hint)},
                    "next_step": "Renew or widen the consent in the desktop app; this server cannot."}
        return {"ok": True, "track_id": track_id, "exportable": True, "voice": bool(chk.get("voice")),
                "provenance": redact(chk.get("provenance") or {}),
                "note": "Export itself needs approval in the desktop app."}

    # ======================= MCP-006 library / project / playlist management ========================================
    @tool
    async def library_get_track(track_id: int) -> dict[str, Any]:
        """One track's safe metadata, revision hash and provenance (no path, no audio)."""
        tid = _int_id(track_id, "track_id")
        t = next((x for x in await tracks() if x.get("id") == tid), None)
        if t is None:
            return structured("NOT_FOUND", "track not found", None, False, "Use an id from library_search.")
        return {"ok": True, "track": _track_out(t)}

    @tool
    async def collections_list(limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
        """List collections (playlists), paginated, with a revision hash per collection."""
        from .server import _page
        data = await collections()
        page, nxt = _page(data, limit, cursor)
        return {"ok": True, "total": len(data), "next_cursor": nxt,
                "collections": [{**redact({k: v for k, v in c.items() if k != "tracks"}), "revision": canonical_hash(c)[:32],
                                 "track_count": len(c["track_ids"]) if isinstance(c.get("track_ids"), list) else c.get("track_count")}
                                for c in page]}

    async def _target_rev(kind: str, tgt: dict[str, Any]) -> str:
        if kind.startswith("track_"):
            t = next((x for x in await tracks() if x.get("id") == tgt["track_id"]), None)
            if t is None:
                raise ApiError("NOT_FOUND", "track not found", "Use an id from library_search.", 404)
            return _track_rev(t)
        if kind.startswith("collection_") and kind != "collection_create":
            c = next((x for x in await collections() if x.get("id") == tgt["collection_id"]), None)
            if c is None:
                raise ApiError("NOT_FOUND", "collection not found", "Use an id from collections_list.", 404)
            if kind in ("collection_add_track", "collection_remove_track") and not any(
                    x.get("id") == tgt["track_id"] for x in await tracks()):
                raise ApiError("NOT_FOUND", "track not found", "Use an id from library_search.", 404)
            return canonical_hash(c)[:32]
        if kind == "project_rename":
            return _proj_rev(await api.get(f"/api/projects/{tgt['project_id']}"))
        return "none"    # create kinds have no existing target

    def _lib_request(kind: str, a: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """-> (target ids, request spec). Validates arguments."""
        if kind == "track_update":
            body: dict[str, Any] = {}
            if a.get("title") is not None:
                body["title"] = _name(a["title"], "title")
            if a.get("favorite") is not None:
                if not isinstance(a["favorite"], bool):
                    raise PlanError("favorite must be true or false")
                body["favorite"] = a["favorite"]
            if a.get("tags") is not None:
                if not isinstance(a["tags"], list) or len(a["tags"]) > 20:
                    raise PlanError("tags must be a list of at most 20 short strings")
                body["tags"] = [_name(x, "tag") for x in a["tags"]]
            if not body:
                raise PlanError("track_update needs at least one of title, favorite, tags")
            tid = _int_id(a.get("track_id"), "track_id")
            return {"track_id": tid}, {"method": "PUT", "path": f"/api/tracks/{tid}", "json": body}
        if kind in ("track_trash", "track_restore"):
            tid = _int_id(a.get("track_id"), "track_id")
            if kind == "track_trash":    # trash only; permanent delete is never exposed over MCP
                return {"track_id": tid}, {"method": "DELETE", "path": f"/api/tracks/{tid}", "json": None}
            return {"track_id": tid}, {"method": "POST", "path": "/api/tracks/bulk", "json": {"ids": [tid], "action": "restore"}}
        if kind == "collection_create":
            return {}, {"method": "POST", "path": "/api/collections", "json": {"name": _name(a.get("name"))}}
        if kind in ("collection_rename", "collection_delete", "collection_add_track", "collection_remove_track"):
            cid = _int_id(a.get("collection_id"), "collection_id")
            if kind == "collection_rename":
                return {"collection_id": cid}, {"method": "PUT", "path": f"/api/collections/{cid}", "json": {"name": _name(a.get("name"))}}
            if kind == "collection_delete":
                return {"collection_id": cid}, {"method": "DELETE", "path": f"/api/collections/{cid}", "json": None}
            tid = _int_id(a.get("track_id"), "track_id")
            return ({"collection_id": cid, "track_id": tid},
                    {"method": "PUT" if kind == "collection_add_track" else "DELETE",
                     "path": f"/api/collections/{cid}/tracks/{tid}", "json": None})
        if kind == "project_create":
            return {}, {"method": "POST", "path": "/api/projects", "json": {"name": _name(a.get("name")), "data": {}}}
        if kind == "project_rename":
            pid = _int_id(a.get("project_id"), "project_id")
            return {"project_id": pid}, {"method": "PUT", "path": f"/api/projects/{pid}", "json": {"name": _name(a.get("name"))}}
        raise PlanError(f"kind must be one of {list(LIBRARY_KINDS)}",
                        "Project deletion and permanent track deletion are desktop-only.")

    @tool
    async def library_propose_change(kind: str, track_id: int | None = None, collection_id: int | None = None,
                                     project_id: int | None = None, name: str | None = None, title: str | None = None,
                                     favorite: bool | None = None, tags: list[str] | None = None) -> dict[str, Any]:
        """Propose a library/collection/project change; nothing changes until library_apply_change.

        kind: track_update (title/favorite/tags) | track_trash | track_restore | collection_create | collection_rename |
        collection_delete | collection_add_track | collection_remove_track | project_create | project_rename.
        Permanent deletion and project deletion are not available over MCP."""
        if kind not in LIBRARY_KINDS:
            raise PlanError(f"kind must be one of {list(LIBRARY_KINDS)}", "Project deletion and permanent track deletion are desktop-only.")
        tgt, req = _lib_request(kind, dict(track_id=track_id, collection_id=collection_id, project_id=project_id, name=name,
                                           title=title, favorite=favorite, tags=tags))
        rev = await _target_rev(kind, tgt)
        summary = {"action": kind, "target": tgt, "request": f"{req['method']} {req['path']}", "fields": sorted((req["json"] or {}).keys()),
                   "reversible": kind not in ("collection_delete", "project_create", "collection_create")}
        return issue(f"lib:{kind}", LIB_SCOPE, rev, {"kind": kind, "target": tgt, "request": req}, summary, "library_apply_change")

    @tool
    async def library_apply_change(approval_id: str, expected_hash: str) -> dict[str, Any]:
        """Execute exactly the change proposed by library_propose_change (one-time approval, revision re-checked)."""
        pr = approvals.peek(approval_id, LIB_SCOPE)
        kind, tgt, req = pr.change["kind"], pr.change["target"], pr.change["request"]
        cur = await _target_rev(kind, tgt)
        pr = approvals.consume(approval_id, LIB_SCOPE, expected_hash, cur)
        try:
            res = await api.request(req["method"], req["path"], json_body=req["json"], headers=ACTOR)
        except ApiError as exc:
            approvals.record(LIB_SCOPE, "failed", pr.kind, pr.revision_id, pr.change_hash, approval_id, error=exc.code)
            raise
        new = await _target_rev(kind, tgt) if kind != "collection_delete" else "deleted"
        if kind in ("project_create", "collection_create"):
            tgt = {**tgt, "created_id": (res or {}).get("id")}
        approvals.record(LIB_SCOPE, "applied", pr.kind, pr.revision_id, pr.change_hash, approval_id, new_revision=new)
        return {"ok": True, "applied": True, "kind": pr.kind, "target": tgt, "previous_revision": pr.revision_id,
                "revision": new, "change_hash": pr.change_hash, "actor": "mcp",
                "undo": {"track_trash": "track_restore", "track_restore": "track_trash", "collection_add_track": "collection_remove_track",
                         "collection_remove_track": "collection_add_track"}.get(kind, "propose the inverse change")}

    @tool
    async def library_change_log(limit: int = 30) -> dict[str, Any]:
        """What this MCP server proposed/applied/refused on the library (in-memory journal)."""
        return {"ok": True, "entries": approvals.entries(LIB_SCOPE, max(1, min(int(limit), 100)))}

    # ======================= MCP-007 timeline edit plan/apply =======================================================
    async def _project(pid: int) -> dict[str, Any]:
        return await api.get(f"/api/projects/{_int_id(pid, 'project_id')}")

    def _tl_summary(p: dict[str, Any]) -> dict[str, Any]:
        lanes = (p.get("data") or {}).get("lanes") or []
        return {"lanes": [{"id": ln.get("id"), "name": clean_text(str(ln.get("name") or ""), 60), "kind": ln.get("kind") or "audio",
                           "clips": [{"id": c.get("id"), "label": clean_text(str(c.get("sourceLabel") or ""), 60),
                                      "timeline_start": c.get("timelineStart"), "trim_start": c.get("trimStart"),
                                      "trim_end": c.get("trimEnd"), "muted": bool(c.get("muted"))}
                                     for c in (ln.get("clips") or [])[:50] if isinstance(c, dict)]}
                          for ln in lanes[:25] if isinstance(ln, dict)]}

    @tool
    async def timeline_get(project_id: int) -> dict[str, Any]:
        """Timeline project summary (lanes, clips, positions) and its revision hash. No audio, no source URLs."""
        p = await _project(project_id)
        return {"ok": True, "project": {"id": p.get("id"), "name": clean_text(str(p.get("name") or ""), 120),
                                        "updated_at": p.get("updated_at")}, "revision": _proj_rev(p), **_tl_summary(p)}

    @tool
    async def timeline_propose_edit(project_id: int, ops: list[dict[str, Any]]) -> dict[str, Any]:
        """Propose timeline edits (dry run on the current data, nothing written). Ops: rename_lane{lane_id,name},
        move_clip{lane_id,clip_id,timeline_start}, trim_clip{...,trim_start,trim_end}, set_clip_fades{...,fade_in,fade_out},
        set_clip_muted{...,muted}, remove_clip{lane_id,clip_id}. Apply with timeline_apply_edit."""
        pid = _int_id(project_id, "project_id")
        clean = _clean_ops(ops)
        p = await _project(pid)
        trial = copy.deepcopy(p.get("data") or {})
        lines = _apply_timeline_ops(trial, clean)
        return issue("timeline:edit", str(pid), _proj_rev(p), {"ops": clean}, {
            "ops": lines, "operation_count": len(clean), "undoable": True}, "timeline_apply_edit")

    async def _tl_write(kinds: tuple[str, ...], pid: int, approval_id: str, expected_hash: str,
                        mutate: Callable[[dict[str, Any], Any], dict[str, Any]]) -> dict[str, Any]:
        scope = str(pid)
        approvals.peek(approval_id, scope, kinds)
        p = await _project(pid)
        pr = approvals.consume(approval_id, scope, expected_hash, _proj_rev(p), kinds)
        before = copy.deepcopy(p.get("data") or {})
        try:
            data = mutate(copy.deepcopy(before), pr)
            res = await api.request("PUT", f"/api/projects/{pid}", json_body={"data": data}, headers=ACTOR)
        except (ApiError, PlanError) as exc:
            approvals.record(scope, "failed", pr.kind, pr.revision_id, pr.change_hash, approval_id, error=getattr(exc, "code", "INVALID_INPUT"))
            raise
        new = _proj_rev(res if isinstance(res, dict) and "data" in res else {**p, "data": data})
        if pr.kind == "timeline:edit":
            snapshots[scope] = {"data": before, "after_revision": new, "before_revision": pr.revision_id}
        else:
            snapshots.pop(scope, None)
        approvals.record(scope, "applied", pr.kind, pr.revision_id, pr.change_hash, approval_id, new_revision=new)
        return {"ok": True, "applied": True, "kind": pr.kind, "project_id": pid, "previous_revision": pr.revision_id,
                "revision": new, "change_hash": pr.change_hash, "actor": "mcp",
                "undo": ({"tool": "timeline_propose_undo", "args": {"project_id": pid}} if pr.kind == "timeline:edit" else None)}

    def _do_edit(data: dict[str, Any], pr: Any) -> dict[str, Any]:
        if pr.kind == "timeline:undo":
            snap = snapshots.get(pr.project_id)
            if snap is None or canonical_hash(snap["data"]) != pr.change["snapshot_hash"]:
                raise PlanError("the undo snapshot is no longer available", "Propose the undo again or use the desktop app's undo.")
            return copy.deepcopy(snap["data"])
        _apply_timeline_ops(data, pr.change["ops"])
        return data

    @tool
    async def timeline_apply_edit(project_id: int, approval_id: str, expected_hash: str) -> dict[str, Any]:
        """Apply the exact edit (or undo) proposed by timeline_propose_edit / timeline_propose_undo. Rejected
        (ARRANGEMENT_CONFLICT, reason STALE_REVISION) when the project changed since the proposal."""
        return await _tl_write(("timeline:edit", "timeline:undo"), _int_id(project_id, "project_id"), approval_id, expected_hash, _do_edit)

    @tool
    async def timeline_propose_undo(project_id: int) -> dict[str, Any]:
        """Propose restoring the project data as it was before the last MCP edit (approve with timeline_apply_edit).
        Refused when the project changed after that edit."""
        pid = _int_id(project_id, "project_id")
        snap = snapshots.get(str(pid))
        if snap is None:
            return structured("NOT_FOUND", "no MCP edit to undo for this project in this session", None, False,
                              "Undo history is kept in memory only; use the desktop app's own undo.")
        p = await _project(pid)
        if _proj_rev(p) != snap["after_revision"]:
            return structured("ARRANGEMENT_CONFLICT", "the project changed after the last MCP edit", {"reason": "STALE_REVISION"},
                              False, "Undo would overwrite newer work; use the desktop app's undo.")
        return issue("timeline:undo", str(pid), snap["after_revision"], {"restore_revision": snap["before_revision"],
                     "snapshot_hash": canonical_hash(snap["data"])}, {"action": "restore previous project data",
                     "restores_revision": snap["before_revision"]}, "timeline_apply_edit")

    # ======================= MCP-008 analysis / stems / MIDI ========================================================
    def _stem_names(st: dict[str, Any]) -> list[str]:
        return sorted((st.get("stems") or {}).keys())

    @tool
    async def analysis_status(track_id: int) -> dict[str, Any]:
        """Stem-separation and MIDI-transcription state of one track, with the artifacts that really exist (names and
        endpoints only; no paths, no audio)."""
        tid = _int_id(track_id, "track_id")
        st = await api.get(f"/api/tracks/{tid}/stems/status")
        try:
            mi = await api.get(f"/api/tracks/{tid}/midi/status")
        except ApiError as exc:
            if exc.status not in (404, 409):
                raise
            mi = {"sources": {}, "urls": {}, "available": []}
        stems = _stem_names(st)
        return {"ok": True, "track_id": tid, "stems": {"status": st.get("status"), "error": clean_text(str(st.get("error") or ""), 200) or None,
                "artifacts": [{"name": n, "endpoint": f"GET /api/tracks/{tid}/stems/{n}"} for n in stems]},
                "midi": {"sources": redact(mi.get("sources") or {}), "available_sources": mi.get("available") or [],
                         "artifacts": [{"source": s, "endpoint": f"GET /api/tracks/{tid}/midi/{s}"} for s in sorted((mi.get("urls") or {}))]},
                "licence_flags": {"demucs": LICENCE_FLAGS["demucs"]}}

    @tool
    async def analysis_propose(track_id: int, kind: str, source: str = "mix", force: bool = False,
                               acknowledge_internal_use_only: bool = False) -> dict[str, Any]:
        """Propose a stem-separation (kind=stems) or MIDI-transcription (kind=midi, source=mix|vocals|drums|bass|other) job.
        Nothing starts until analysis_apply. Stems use Demucs weights whose licence is unresolved (B016): internal
        qualification only, so acknowledge_internal_use_only=true is required."""
        tid = _int_id(track_id, "track_id")
        if kind not in ANALYSIS_KINDS:
            raise PlanError(f"kind must be one of {list(ANALYSIS_KINDS)}")
        if kind == "midi" and source not in MIDI_SOURCES:
            raise PlanError(f"source must be one of {list(MIDI_SOURCES)}")
        if not isinstance(force, bool):
            raise PlanError("force must be true or false")
        if kind == "stems" and not acknowledge_internal_use_only:
            return {"ok": False, "status": "licence_acknowledgement_required", "licence": LICENCE_FLAGS["demucs"],
                    "error": {"code": "POLICY_VIOLATION", "message": "Demucs weights licence is unresolved (B016): internal use only",
                              "hint": "Repeat with acknowledge_internal_use_only=true if this is internal qualification work."}}
        t = next((x for x in await tracks() if x.get("id") == tid), None)
        if t is None:
            return structured("NOT_FOUND", "track not found", None, False, "Use an id from library_search.")
        req = ({"method": "POST", "path": f"/api/tracks/{tid}/stems" + ("?force=true" if force else ""), "json": None} if kind == "stems" else
               {"method": "POST", "path": f"/api/tracks/{tid}/midi/{source}" + ("?force=true" if force else ""), "json": None})
        summary = {"action": f"{kind} for track {tid}", "source": source if kind == "midi" else None, "force": force,
                   "uses_gpu": True, "gpu_gate": "one heavy job at a time; refused while another job is queued/running",
                   "licence": LICENCE_FLAGS["demucs"] if kind == "stems" else None,
                   "ai_output": kind == "midi", "output_is_derived_from_track_model": t.get("model")}
        return issue(f"analysis:{kind}", f"track:{tid}", _track_rev(t), {"track_id": tid, "kind": kind, "request": req}, summary, "analysis_apply")

    @tool
    async def analysis_apply(track_id: int, approval_id: str, expected_hash: str) -> dict[str, Any]:
        """Start the exact job proposed by analysis_propose. Refused with GPU_BUSY (approval stays valid) while another
        job is queued or running. Poll with analysis_status."""
        tid = _int_id(track_id, "track_id")
        scope = f"track:{tid}"
        pr = approvals.peek(approval_id, scope, tuple(f"analysis:{k}" for k in ANALYSIS_KINDS))
        busy = await gpu_busy()
        if busy["busy"]:
            approvals.record(scope, "refused_gpu_busy", pr.kind, pr.revision_id, pr.change_hash)
            return structured("GPU_BUSY", "a heavy GPU job is already queued or running (one at a time)", busy, True,
                              "Wait for it (job_status) and apply again; the approval is still valid.")
        t = next((x for x in await tracks() if x.get("id") == tid), None)
        if t is None:
            raise ApiError("NOT_FOUND", "track not found", "Use an id from library_search.", 404)
        pr = approvals.consume(approval_id, scope, expected_hash, _track_rev(t), tuple(f"analysis:{k}" for k in ANALYSIS_KINDS))
        req = pr.change["request"]
        try:
            res = await api.request(req["method"], req["path"], headers=ACTOR)
        except ApiError as exc:
            approvals.record(scope, "failed", pr.kind, pr.revision_id, pr.change_hash, approval_id, error=exc.code)
            raise
        approvals.record(scope, "applied", pr.kind, pr.revision_id, pr.change_hash, approval_id)
        return {"ok": True, "applied": True, "kind": pr.kind, "track_id": tid, "change_hash": pr.change_hash,
                "backend_status": redact({k: v for k, v in (res or {}).items() if k in ("status", "error", "sources")}),
                "next_step": "Poll analysis_status; artifacts are listed only once the backend has produced them."}

    @tool
    async def analysis_cancel(track_id: int, kind: str, source: str = "mix") -> dict[str, Any]:
        """Cancel a running stem or MIDI job of one track (stopping work needs no approval)."""
        tid = _int_id(track_id, "track_id")
        if kind not in ANALYSIS_KINDS:
            raise PlanError(f"kind must be one of {list(ANALYSIS_KINDS)}")
        if kind == "midi" and source not in MIDI_SOURCES:
            raise PlanError(f"source must be one of {list(MIDI_SOURCES)}")
        path = f"/api/tracks/{tid}/stems/cancel" if kind == "stems" else f"/api/tracks/{tid}/midi/{source}/cancel"
        return {"ok": True, "cancelled": True, "kind": kind, "backend": redact(await api.post(path, headers=ACTOR))}

    # ======================= MCP-010 capability report + resource provenance ========================================
    async def _report() -> dict[str, Any]:
        feats = redact(await api.get("/api/system/features"))
        eng = (await api.get("/api/engines")).get("engines") or {}
        gaps: list[str] = []
        sm120: dict[str, Any] = {"state": "NOT_AVAILABLE", "reason": "backend exposes no GPU/sm_120 probe route"}
        gen: dict[str, Any] = {"state": "NOT_AVAILABLE"}
        try:
            vs = await api.get("/api/video-score/status")
            gen = redact(vs.get("generation") or gen)
            gen["gpu_gate"] = redact(vs.get("gpu_gate"))
        except ApiError:
            gaps.append("GET /api/video-score/status unavailable")
        try:
            res = redact(await api.get("/api/system/resources"))
        except ApiError:
            res = {}
        engines = {n: {"status": e.get("status"), "ready": e.get("ready"), "on_disk_bytes": e.get("on_disk"),
                       "engine_version": None, "model_revision": None,
                       "licence": LICENCE_FLAGS.get(n), "ai_output": n in AI_OUTPUT_MODELS}
                   for n, e in eng.items()}
        if "demucs" in engines:
            engines["demucs"]["licence"] = LICENCE_FLAGS["demucs"]
        gaps += ["engine versions and model revisions are not exposed by the backend",
                 "no sm_120/CUDA probe route; the probe is recorded in qa/ evidence, not served"]
        return {"ok": True, "report": {
            "engines": engines, "features": feats, "resources": res, "generation_adapter": gen, "sm_120_probe": sm120,
            "licence_flags": LICENCE_FLAGS, "release_blockers": [k for k, v in LICENCE_FLAGS.items() if v.get("release_blocker")],
            "gpu_job_concurrency": "one heavy job at a time (backend queue)", "network_egress": False,
            "ai_output_policy": "tracks from yue2/ace_step/stable_audio/ace_music/cover are AI output; editor/upload are not; "
                                "a labelled stub adapter's output is never AI",
            "provenance": "static policy table (MCP-owned) + live backend state; fields marked NOT_AVAILABLE are not measured here",
            "gaps": gaps}}

    @tool
    async def capability_report() -> dict[str, Any]:
        """Engine readiness, licence flags (Demucs weights B016, YuE2 company use blocked), ai_output policy, sm_120 probe state
        and honest gaps. Redacted: no paths, no secrets."""
        return await _report()

    async def _prov_for(tid: int) -> dict[str, Any]:
        t = next((x for x in await tracks() if x.get("id") == tid), None)
        if t is None:
            return structured("NOT_FOUND", "track not found", None, False, "Use an id from library_search.")
        return {"ok": True, "track_id": tid, **_prov(t)}

    @tool
    async def resource_provenance(track_id: int) -> dict[str, Any]:
        """Provenance of one track: model, ai_output flag, origin, applicable licence flags, creation time (safe metadata only)."""
        return await _prov_for(_int_id(track_id, "track_id"))

    @mcp.resource("l23://provenance/tracks/{id}", mime_type="application/json")
    async def provenance_resource(id: str) -> str:
        """Provenance of one track."""
        import json
        if not id.isdigit():
            return json.dumps(structured("INVALID_INPUT", "track id must be a number"))
        try:
            return json.dumps(await _prov_for(int(id)))
        except ApiError as exc:
            return json.dumps(exc.as_dict())

    @mcp.resource("l23://capability-report", mime_type="application/json")
    async def capability_report_resource() -> str:
        """Capability, licence and provenance report (redacted)."""
        import json
        try:
            return json.dumps(await _report())
        except ApiError as exc:
            return json.dumps(exc.as_dict())
