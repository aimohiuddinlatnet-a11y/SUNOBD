"""L23 Music Studio MCP server (stdio). stdout carries the protocol only; logs go to stderr.

Design rules (docs/MCP_DESIGN.md): talks only to the loopback backend API; no shell/subprocess tool, no path
parameters, nothing that grants consent, edits model files or reads audio bytes; results are ids and short
summaries, redacted and paginated.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any, Callable

from mcp.server import MCPServer

from . import __version__
from .api import Api, ApiError
from .config import Config
from .plans import APPROVAL_TASKS, ENGINES, TASKS, PlanError, PlanStore, build_spec, needs_approval
from .redact import clean_text, preview, redact
from .approvals import ApprovalStore
from .assistant_inbox_tools import register_assistant_inbox_tools
from .arrange_tools import register_arrange_tools
from .studio_tools import register_studio_tools
from .strict_args import install_strict_arguments
from .video_tools import register_video_tools

log = logging.getLogger("l23_mcp")
MAX_LIMIT = 50
IDEM_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
ACTIVE = ("queued", "running")


def _page(items: list[Any], limit: int, cursor: str | None) -> tuple[list[Any], str | None]:
    limit = max(1, min(int(limit), MAX_LIMIT))
    try:
        start = max(0, int(cursor)) if cursor else 0
    except ValueError:
        raise ApiError("INVALID_INPUT", "cursor is not valid", "Pass the next_cursor value from the previous page.")
    end = start + limit
    return items[start:end], (str(end) if end < len(items) else None)


def _cursor_offset(cursor: str | None) -> int:
    try:
        return max(0, int(cursor)) if cursor else 0
    except ValueError:
        raise ApiError("INVALID_INPUT", "cursor is not valid", "Pass the next_cursor value from the previous page.")


def _track(t: dict[str, Any]) -> dict[str, Any]:
    return {"id": t.get("id"), "model": t.get("model"), "title": clean_text(str(t.get("title") or ""), 120),
            "created_at": t.get("created_at"), "duration_ms": t.get("duration_ms"),
            "favorite": bool(t.get("favorite")), "tags": [clean_text(str(x), 40) for x in (t.get("tags") or [])[:10]],
            "lyrics_preview": preview(t.get("lyrics"))}


def _job(j: dict[str, Any]) -> dict[str, Any]:
    save = j.get("save") if isinstance(j.get("save"), dict) else {}
    return {"id": j.get("id"), "engine": j.get("engine"), "status": j.get("status"),
            "stage": clean_text(str(j.get("stage") or ""), 120), "progress": j.get("progress"),
            "error": clean_text(str(j["error"]), 300) if j.get("error") else None,
            "title": clean_text(str(j.get("title") or ""), 120), "takes": j.get("takes"),
            "project_id": save.get("project_id"), "track_ids": [t.get("id") for t in (j.get("tracks") or [])][:50],
            "created_at": j.get("created_at"), "started_at": j.get("started_at"), "finished_at": j.get("finished_at")}


def _fail(exc: ApiError | PlanError) -> dict[str, Any]:
    if isinstance(exc, ApiError):
        return exc.as_dict()
    return {"ok": False, "error": {"code": "INVALID_INPUT", "message": exc.message, "hint": exc.hint}}


def build_server(api: Api, store: PlanStore | None = None, approvals: ApprovalStore | None = None) -> MCPServer:
    store = store or PlanStore()
    mcp = MCPServer("l23-music-studio", version=__version__, instructions=(
        "Drives the local L23 Music Studio backend. Typical flow: engines_list -> plan_job -> submit_job -> job_status "
        "-> job_artifacts. Voice use, training and export are never submitted from here: they return "
        "needs_desktop_approval and must be approved in the desktop app. Results are ids and short summaries only."))

    def guarded(fn: Callable[..., Any]):
        async def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            try:
                return await fn(*a, **kw)
            except (ApiError, PlanError) as exc:
                return _fail(exc)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return wrapper

    async def _capabilities() -> dict[str, Any]:
        feats = await api.get("/api/system/features")
        res = await api.get("/api/system/resources")
        return {"ok": True, "server": {"name": "l23-music-studio", "version": __version__},
                "tasks": list(TASKS), "engines_submittable": list(ENGINES),
                "needs_desktop_approval": list(APPROVAL_TASKS), "gpu_job_concurrency": "one job at a time (backend queue)",
                "features": redact(feats), "resources": redact(res)}

    async def _job_status(job_id: int) -> dict[str, Any]:
        return {"ok": True, "job": _job(await api.get(f"/api/jobs/{int(job_id)}"))}

    @mcp.tool()
    @guarded
    async def system_capabilities() -> dict[str, Any]:
        """Installed optional features and current memory/GPU resource snapshot of the local backend (redacted)."""
        return await _capabilities()

    @mcp.tool()
    @guarded
    async def engines_list() -> dict[str, Any]:
        """List generation engines with status, readiness and disk use (no paths)."""
        snap = await api.get("/api/engines")
        engines = {}
        for name, e in (snap.get("engines") or {}).items():
            engines[name] = {"status": e.get("status"), "ready": e.get("ready"), "on_disk_bytes": e.get("on_disk"),
                             "submittable": name in ENGINES}
        return {"ok": True, "engines": engines, "downloading": redact(snap.get("downloading") or [])}

    @mcp.tool()
    @guarded
    async def library_search(query: str = "", limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
        """Search the library: every word of the query must match a title, tag, model or lyrics text (server-side,
        /api/library/search). Returns ids and short previews, paginated; pass next_cursor back to go on."""
        snap = await api.get("/api/library/search", params={
            "q": query.strip()[:200], "limit": max(1, min(int(limit), MAX_LIMIT)), "offset": _cursor_offset(cursor)})
        nxt = snap.get("next_offset")
        return {"ok": True, "total": snap.get("total", 0), "tracks": [_track(t) for t in (snap.get("data") or [])],
                "next_cursor": None if nxt is None else str(nxt)}

    @mcp.tool()
    @guarded
    async def projects_list(limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
        """List timeline projects (id, name, timestamps), paginated."""
        data = (await api.get("/api/projects")).get("data") or []
        page, nxt = _page(data, limit, cursor)
        return {"ok": True, "total": len(data), "next_cursor": nxt,
                "projects": [{"id": p.get("id"), "name": clean_text(str(p.get("name") or ""), 120),
                              "created_at": p.get("created_at"), "updated_at": p.get("updated_at")} for p in page]}

    @mcp.tool()
    @guarded
    async def plan_job(task: str, project_id: int | None = None, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        """Create a short-lived local plan (10 min) for a job; nothing is submitted.

        task: generate | voice_render | train | export. For generate, parameters = {engine: yue2|ace_step|stable_audio|
        ace_music, request: {engine-specific fields such as prompt/lyrics}, takes: 1-64, title}. Cover / reference (ace_step
        only): add source_track_id (a track of this library made in this app) and source_use = cover | reference. Paths, files, URLs,
        models and consent fields are refused. voice_render/train/export (or any voice or transfer parameter) produce
        a plan that needs_desktop_approval and can never be submitted from here."""
        params = parameters or {}
        if task not in TASKS:
            raise PlanError(f"task must be one of {list(TASKS)}")
        if not isinstance(params, dict):
            raise PlanError("parameters must be an object")
        if project_id is not None and (isinstance(project_id, bool) or project_id < 1):
            raise PlanError("project_id must be a positive integer")
        warnings: list[str] = []
        resources: dict[str, Any] = {"gpu_job_concurrency": "one at a time"}
        approval = needs_approval(task, params)
        spec = None
        if task == "generate" and not approval:
            spec = build_spec(params, project_id)
        elif task == "generate":
            if params.get("engine") not in ENGINES:
                raise PlanError(f"parameters.engine must be one of {list(ENGINES)}")
        if project_id is not None:
            await api.get(f"/api/projects/{project_id}")  # 404 -> actionable NOT_FOUND
        # rights dry-run (/api/l23/jobs/check): nothing recorded or executed
        check_body: dict[str, Any] = {}
        if project_id is not None:
            check_body["project_id"] = str(project_id)
        vp = params.get("voice_profile_id")
        rights: dict[str, Any] = {"checked": False}
        if vp:
            check_body.update(voice_profile_id=str(vp), purpose=str(params.get("purpose") or "render"),
                              commercial=bool(params.get("commercial", False)))
        try:
            chk = await api.post("/api/l23/jobs/check", json_body=check_body)
            rights = redact(chk.get("rights") or rights)
        except ApiError as exc:
            if not vp:
                raise
            rights = {"checked": True, "ok": False, "code": exc.code, "message": exc.message}
            warnings.append(f"rights pre-check failed: {exc.code}")
        if task == "generate":
            engines = (await api.get("/api/engines")).get("engines") or {}
            e = engines.get(params.get("engine")) or {}
            resources.update(engine=params.get("engine"), engine_status=e.get("status"), engine_ready=e.get("ready"),
                             takes=(params.get("takes", 1) if isinstance(params.get("takes", 1), int) else None))
            if e.get("ready") is False:
                warnings.append("engine is not installed/ready; the job would fail until it is installed")
            jobs = (await api.get("/api/jobs")).get("jobs") or []
            resources["jobs_ahead"] = sum(1 for j in jobs if j.get("status") in ACTIVE)
            if resources["jobs_ahead"]:
                warnings.append(f"{resources['jobs_ahead']} job(s) already queued or running; this one waits its turn")
        plan = store.add(task, project_id, spec, approval, warnings, resources)
        out = {"ok": True, "plan_id": plan.plan_id, "status": "needs_desktop_approval" if approval else "planned",
               "task": task, "request_hash": plan.request_hash, "expires_in_s": int(store.ttl),
               "estimated_resources": resources, "rights": rights, "warnings": warnings}
        if approval:
            out["approval_reason"] = approval
            out["next_step"] = "Open the L23 Music Studio desktop app and approve there; this server will not submit it."
        return out

    @mcp.tool()
    @guarded
    async def submit_job(plan_id: str, idempotency_key: str, expected_hash: str | None = None) -> dict[str, Any]:
        """Submit a planned job via POST /api/jobs with an Idempotency-Key (8-128 chars of A-Z a-z 0-9 . _ : -).
        Refused if the plan expired, its hash no longer matches (or expected_hash differs), or it needs desktop approval."""
        if not IDEM_RE.match(idempotency_key or ""):
            raise PlanError("idempotency_key must be 8-128 characters of letters, digits and . _ : -")
        plan = store.get(plan_id)
        if plan is None:
            return {"ok": False, "status": "plan_expired_or_unknown",
                    "error": {"code": "PLAN_EXPIRED", "message": "The plan is unknown or expired (plans last 10 minutes).",
                              "hint": "Call plan_job again."}}
        if plan.approval_reason or plan.spec is None:
            return {"ok": False, "status": "needs_desktop_approval", "plan_id": plan.plan_id,
                    "approval_reason": plan.approval_reason,
                    "next_step": "Approve in the L23 Music Studio desktop app. Nothing was submitted."}
        if plan.current_hash() != plan.request_hash or (expected_hash and expected_hash != plan.request_hash):
            return {"ok": False, "status": "hash_mismatch",
                    "error": {"code": "PLAN_HASH_MISMATCH", "message": "The plan no longer matches its recorded request hash.",
                              "hint": "Call plan_job again and submit the new plan."}}
        if plan.submitted_key and plan.submitted_key != idempotency_key:
            raise PlanError("this plan was already submitted with a different idempotency_key",
                            "Reuse the original key to replay, or plan a new job.")
        files = None
        src_rights = ((plan.spec.get("batch") or [{}])[0].get("request") or {}).get("source_rights")
        if isinstance(src_rights, dict) and src_rights.get("track_id"):
            # cover / reference: the library track's audio goes from the backend back to the backend (loopback, in-process
            # bytes, never returned to the caller); the backend verifies the rights declaration against the track
            audio = await api.get(f"/api/tracks/{int(src_rights['track_id'])}/audio", raw=True)
            ext = "wav" if audio[:4] == b"RIFF" else "flac" if audio[:4] == b"fLaC" else "mp3"
            files = {"audio": (f"track-{int(src_rights['track_id'])}.{ext}", audio, "application/octet-stream")}
        res = await api.post("/api/jobs", data={"spec": json.dumps(plan.spec)}, files=files,
                             headers={"Idempotency-Key": idempotency_key})
        jobs = [_job(j) for j in (res.get("jobs") or [])]
        plan.submitted_key, plan.job_ids = idempotency_key, [j["id"] for j in jobs]
        return {"ok": True, "status": "submitted", "plan_id": plan.plan_id, "job_ids": plan.job_ids, "jobs": jobs}

    @mcp.tool()
    @guarded
    async def job_status(job_id: int) -> dict[str, Any]:
        """Status, stage, progress and short error text of one job."""
        return await _job_status(job_id)

    @mcp.tool()
    @guarded
    async def job_cancel(job_id: int) -> dict[str, Any]:
        """Cancel a queued or running job (the backend ends queued jobs directly and asks running ones to stop)."""
        return {"ok": True, "job": _job(await api.post(f"/api/jobs/{int(job_id)}/cancel"))}

    @mcp.tool()
    @guarded
    async def job_artifacts(job_id: int) -> dict[str, Any]:
        """Tracks produced by a job: ids, safe metadata and the download endpoint name (no file paths, no audio)."""
        j = await api.get(f"/api/jobs/{int(job_id)}")
        arts = [{**_track(t), "download_endpoint": "GET /api/tracks/{track_id}/download",
                 "has_stems": bool(t.get("stems")), "has_midi": bool(t.get("midi"))} for t in (j.get("tracks") or [])[:50]]
        return {"ok": True, "job_id": j.get("id"), "status": j.get("status"), "artifacts": arts}

    @mcp.tool()
    @guarded
    async def job_list(project_id: int | None = None, limit: int = 20, cursor: str | None = None) -> dict[str, Any]:
        """Queued/running jobs plus those finished in the last 24 h (newest first), optionally for one project."""
        jobs = (await api.get("/api/jobs")).get("jobs") or []
        if project_id is not None:
            jobs = [j for j in jobs if isinstance(j.get("save"), dict) and j["save"].get("project_id") == project_id]
        page, nxt = _page(jobs, limit, cursor)
        return {"ok": True, "total": len(jobs), "jobs": [_job(j) for j in page], "next_cursor": nxt}

    # ---- resources
    @mcp.resource("l23://capabilities", mime_type="application/json")
    async def capabilities_resource() -> str:
        """Server limits and backend capabilities (redacted)."""
        try:
            return json.dumps(await _capabilities())
        except ApiError as exc:
            return json.dumps(exc.as_dict())

    @mcp.resource("l23://jobs/{id}/status", mime_type="application/json")
    async def job_status_resource(id: str) -> str:
        """Status of one job."""
        try:
            if not id.isdigit():
                raise ApiError("INVALID_INPUT", "job id must be a number", "Use l23://jobs/<number>/status")
            return json.dumps(await _job_status(int(id)))
        except ApiError as exc:
            return json.dumps(exc.as_dict())

    # ---- prompts (text templates only)
    @mcp.prompt()
    def jazz_cover(style: str = "late-night jazz trio", mood: str = "warm, smoky") -> str:
        """Brief for a jazz-style cover idea."""
        return (f"Plan a jazz cover in the style of {style}, mood: {mood}. Use engines_list to pick a ready engine, "
                "then plan_job (task=generate) with a concise style prompt (tempo, instrumentation, feel) and lyrics "
                "kept short. Show me the plan and warnings before calling submit_job.")

    @mcp.prompt()
    def ad_cue(product: str, duration_s: int = 30, mood: str = "upbeat") -> str:
        """Brief for a short advertising music cue."""
        return (f"Create a {duration_s}-second {mood} music cue for an advertisement for {product}. Instrumental, clear "
                "intro, a lift at the midpoint, clean ending. Plan with plan_job (task=generate, 1-2 takes), confirm "
                "the plan with me, then submit_job and follow job_status until done. Mention that commercial use of "
                "any voice needs desktop approval.")

    @mcp.prompt()
    def bengali_lyric_draft(theme: str, form: str = "gaan", lines: int = 8) -> str:
        """Brief for drafting Bengali lyrics (text only)."""
        return (f"Draft {lines} lines of Bengali song lyrics ({form}) on the theme: {theme}. Write in Bengali script, "
                "keep a consistent meter and rhyme scheme, and add a one-line English gloss per line. Offer 2 variants. "
                "Do not submit anything; I will review the draft first.")

    register_video_tools(mcp, api, store, guarded)  # WP-09: 14 vs_* video-score tools
    approvals = approvals or ApprovalStore()
    register_arrange_tools(mcp, api, approvals)  # WP-25C: 12 arrange/correct tools
    register_studio_tools(mcp, api, approvals)  # MCP-004/006/007/008/009/010: general music tools
    register_assistant_inbox_tools(mcp, api)  # the user's own Claude client queues editor plans; the user confirms in the editor
    install_strict_arguments(mcp)  # D-C7: unknown parameters and wrong types are typed errors, checked before any call
    return mcp


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config.from_env()
    log.info("l23-mcp %s starting; backend=%s token=%s", __version__, cfg.base_url, "set" if cfg.token else "unset")
    build_server(Api(cfg)).run("stdio")


if __name__ == "__main__":
    main()
