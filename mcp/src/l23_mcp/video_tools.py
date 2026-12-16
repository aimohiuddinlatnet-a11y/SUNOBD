"""MCP tools for the Cinematic Score Studio (docs/VID_ARCHITECTURE.md section 11, WP-09).

Thin, ids-only wrappers over the loopback REST router `/api/video-score` (source/backend/app/video_score/router.py).
Rules enforced here (and tested in tests/test_video_tools.py):

* Parameters are ids, enums, numbers and short free text only. No file path, URL, shell, model or consent/attestation
  parameter exists, and the free-form `ops` of vs_edit_cuesheet are scanned for such keys and path-like values.
* Nothing here records, grants or revokes an attestation. When the backend has no valid attestation for the asset (or
  it answers RIGHTS_REQUIRED / CONSENT_REVOKED) the tool returns status `needs_desktop_approval` and does nothing else.
* Sensitive calls (vs_generate, vs_regenerate_cue, full vs_render, vs_export) are plan -> confirm: the first call
  returns a plan with a sha256 request hash (nothing is queued); the second call must carry plan_id, the exact
  expected_hash and an Idempotency-Key, which is forwarded to the backend. Same key replays, a second key is refused.
* Results are scrubbed: no prompts, lyrics, VLM summaries, dialogue text, absolute paths, thumbnail/proxy locations
  or tokens. Typed backend error codes are passed through unchanged.
"""
from __future__ import annotations

import re
from typing import Any, Awaitable, Callable

from .api import Api, ApiError
from .plans import PlanError, PlanStore, canonical_hash
from .redact import SECRET_KEY_RE, clean_text

ID_RE = re.compile(r"^[0-9a-f]{32}$")  # backend store.new_id()
CUE_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
IDEM_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
BASE = "/api/video-score"
APPROVAL_CODES = {"RIGHTS_REQUIRED", "CONSENT_REVOKED"}
MODES = ("emotional", "scene_sync", "precision")
SCOPES = ("all", "stale", "cues")
QUALITIES = ("draft", "standard", "high")
REGEN_TASKS = ("text2music", "repaint", "cover")
AUDIO_FORMATS = ("wav", "flac", "mp3")
INTERCHANGE = ("json", "csv", "edl", "fcpxml", "otio")
VIDEO_MODES = ("copy_video_replace_audio",)  # reencode is deferred in the backend
VIDEO_MIXES = ("music_only", "dialogue_plus_music")
MAX_LIST = 200

TOOL_NAMES = ("vs_import_video", "vs_analyze", "vs_get_scenes", "vs_create_project", "vs_draft_cuesheet",
              "vs_edit_cuesheet", "vs_generate", "vs_regenerate_cue", "vs_render", "vs_get_sync_report", "vs_export",
              "vs_undo", "vs_redo", "vs_status")

# output scrub -----------------------------------------------------------------------------------------------------
_DROP_KEY = re.compile(r"(?i)(^|_)(prompt|prompts|negative_prompt|prompt_override|lyrics|lyric|vlm_summary|summary|"
                       r"transcript|text|caption|description)($|_)")
_PATH_KEY = re.compile(r"(?i)((^|_)(path|paths|dir|dirs|root|roots|folder|filename|file_name|cwd|home|uri|url)($|_))")
_PATHLIKE = re.compile(r"(?i)(^[a-z]:[\\/]|^\\\\|^/(home|users|mnt|tmp|var|etc|root|data)/|^file://|^https?://)")
# input scrub: keys that would carry a path, URL, model, command, credential or consent/attestation
_BAD_IN_KEY = re.compile(r"(?i)(path|(^|_)files?($|_)|(^|_)dir($|_)|directory|folder|(^|_)(url|uri)($|_)|lora|"
                         r"checkpoint|weights|ref_audio|reference_audio|allow_reference|token|secret|password|shell|"
                         r"(^|_)cmd($|_)|command|(^|_)exec|(^|_)script($|_)|consent|grant|attest|licen[sc]e|owns|approve)")


def scrub(obj: Any, depth: int = 0) -> Any:
    """Recursive output scrub for video-score payloads."""
    if depth > 8:
        return "[truncated]"
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _DROP_KEY.search(ks) or _PATH_KEY.search(ks) or SECRET_KEY_RE.search(ks):
                continue
            out[ks] = scrub(v, depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        items = [scrub(v, depth + 1) for v in list(obj)[:MAX_LIST]]
        if len(obj) > MAX_LIST:
            items.append(f"[+{len(obj) - MAX_LIST} more]")
        return items
    if isinstance(obj, str):
        return "[path]" if _PATHLIKE.search(obj.strip()) else clean_text(obj)
    return obj


_EMBEDDED_PATH = re.compile(r"(?i)(https?://|file://|\\\\[^\s]|\b[a-z]:[\\/])")


def _scan_input(obj: Any, where: str = "ops", depth: int = 0) -> None:
    if depth > 6:
        raise PlanError(f"{where} is nested too deeply")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _BAD_IN_KEY.search(str(k)):
                raise PlanError(f"field '{k}' is not accepted over MCP (paths, files, URLs, models, credentials and "
                                "consent cannot be passed through this server)",
                                "Use the desktop app for anything that needs a file, a model or a consent.")
            _scan_input(v, f"{where}.{k}", depth + 1)
    elif isinstance(obj, list):
        if len(obj) > 500:
            raise PlanError(f"{where} has too many items")
        for v in obj:
            _scan_input(v, where, depth + 1)
    elif isinstance(obj, str) and (_PATHLIKE.search(obj.strip()) or _EMBEDDED_PATH.search(obj)):
        raise PlanError(f"{where} looks like a path or URL; paths and URLs are not accepted over MCP")


def _id(value: Any, what: str) -> str:
    if not isinstance(value, str) or not ID_RE.match(value):
        raise PlanError(f"{what} must be a 32-character lowercase hex id", "Use an id returned by a previous call.")
    return value


def _cue(value: Any) -> str:
    if not isinstance(value, str) or not CUE_RE.match(value):
        raise PlanError("cue_id is malformed", "Use a cue id from vs_status or vs_draft_cuesheet.")
    return value


def _enum(value: Any, allowed: tuple[str, ...], what: str) -> str:
    if value not in allowed:
        raise PlanError(f"{what} must be one of {list(allowed)}")
    return value


def _idem(key: str | None, required: bool) -> str | None:
    if key is None or key == "":
        if required:
            raise PlanError("idempotency_key is required (8-128 characters of letters, digits and . _ : -)")
        return None
    if not IDEM_RE.match(key):
        raise PlanError("idempotency_key must be 8-128 characters of letters, digits and . _ : -")
    return key


def _hdr(key: str | None) -> dict[str, str] | None:
    return {"Idempotency-Key": key} if key else None


def _approval(reason: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "status": "needs_desktop_approval", "approval_reason": reason,
            "next_step": "Open the L23 Music Studio desktop app and record or review the rights attestation there; "
                         "this server cannot grant it. Nothing was queued.", **extra}


def _job(j: dict[str, Any]) -> dict[str, Any]:
    err = j.get("error")
    return {"id": j.get("id"), "type": j.get("type"), "status": j.get("status"), "stage": clean_text(str(j.get("stage") or ""), 120),
            "progress": j.get("progress"), "project_id": j.get("project_id"), "asset_id": j.get("asset_id"),
            "error": ({"code": err.get("code"), "message": clean_text(str(err.get("message") or ""), 200)}
                      if isinstance(err, dict) else None),
            "result": scrub(j.get("result")), "created_at": j.get("created_at"),
            "started_at": j.get("started_at"), "finished_at": j.get("finished_at")}


def _jobs_out(res: dict[str, Any]) -> dict[str, Any]:
    js = [_job(j) for j in (res.get("jobs") or [])]
    out = {"ok": True, "status": "submitted", "job_ids": [j["id"] for j in js], "jobs": js,
           "replayed": bool(res.get("replayed"))}
    return out


def _revision(res: dict[str, Any]) -> dict[str, Any]:
    out = {"ok": True, "revision_id": res.get("revision_id"), "seq": res.get("seq"), "can_undo": res.get("can_undo"),
           "can_redo": res.get("can_redo"), "cuesheet": scrub(res.get("cuesheet")),
           "target_curve": _curve(res.get("target_curve"))}
    if res.get("report") is not None:
        out["report"] = scrub(res["report"])
    return out


def _curve(c: Any) -> Any:
    if isinstance(c, dict):
        vals = c.get("values")
        return {"sample_hz": c.get("sample_hz"), "n_samples": len(vals) if isinstance(vals, list) else None}
    return None


def register_video_tools(mcp: Any, api: Api, store: PlanStore, guarded: Callable[[Callable[..., Any]], Any]) -> None:
    """Register the 14 vs_* tools on an MCPServer. `guarded` converts ApiError/PlanError into {ok:false,error}."""

    def tool(fn: Callable[..., Awaitable[dict[str, Any]]]):
        async def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            try:
                return await fn(*a, **kw)
            except ApiError as exc:
                if exc.code in APPROVAL_CODES:  # rights gate: report only, never grant
                    return _approval(f"{exc.code}: {exc.message}", error={"code": exc.code, "message": exc.message,
                                                                           "hint": exc.hint})
                raise
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return mcp.tool()(guarded(wrapper))

    async def attested(asset_id: str) -> bool:
        """True only if the backend already holds a valid (not revoked, owns_or_licensed) attestation for the asset."""
        a = (await api.get(f"{BASE}/assets/{asset_id}")).get("asset") or {}
        aid = a.get("rights_attestation_id")
        if not aid:
            return False
        att = (await api.get(f"{BASE}/attestations/{aid}")).get("attestation") or {}
        return bool(att.get("owns_or_licensed")) and not att.get("revoked_at")

    async def sensitive(task: str, project_id: str, method: str, path: str, body: dict[str, Any],
                        summary: dict[str, Any], plan_id: str | None, expected_hash: str | None,
                        idempotency_key: str | None, single: bool = False) -> dict[str, Any]:
        spec = {"method": method, "path": path, "body": body}
        if not plan_id:  # ---- step 1: plan only
            proj = (await api.get(f"{BASE}/projects/{project_id}")).get("project") or {}
            if not await attested(proj.get("video_id") or ""):
                return _approval("the backend holds no valid rights attestation for this project's video",
                                 task=task, project_id=project_id)
            plan = store.add(task, project_id, spec, None, [], summary)  # type: ignore[arg-type]
            return {"ok": True, "status": "planned", "plan_id": plan.plan_id, "task": task, "project_id": project_id,
                    "request_hash": plan.request_hash, "expires_in_s": int(store.ttl), "summary": summary,
                    "next_step": f"Call {task} again with plan_id, expected_hash=request_hash and an idempotency_key."}
        # ---- step 2: execute the bound plan
        key = _idem(idempotency_key, True)
        if not expected_hash:
            raise PlanError("expected_hash (the plan's request_hash) is required to confirm")
        plan = store.get(plan_id)
        if plan is None or plan.task != task or plan.project_id != project_id:
            return {"ok": False, "status": "plan_expired_or_unknown",
                    "error": {"code": "PLAN_EXPIRED", "message": "The plan is unknown, expired or for another tool/project.",
                              "hint": f"Call {task} without plan_id to plan again."}}
        if plan.current_hash() != plan.request_hash or expected_hash != plan.request_hash:
            return {"ok": False, "status": "hash_mismatch",
                    "error": {"code": "PLAN_HASH_MISMATCH", "message": "The plan no longer matches the confirmed hash.",
                              "hint": f"Call {task} again to get a fresh plan."}}
        if plan.submitted_key and plan.submitted_key != key:
            raise PlanError("this plan was already submitted with a different idempotency_key",
                            "Reuse the original key to replay, or plan again.")
        res = await api.request(plan.spec["method"], plan.spec["path"], json_body=plan.spec["body"], headers=_hdr(key))
        plan.submitted_key = key
        out = _jobs_out(res)
        plan.job_ids = out["job_ids"]
        out["plan_id"] = plan.plan_id
        return out

    async def confirm(task: str, project_id: str, plan_id: str, expected_hash: str | None,
                      idempotency_key: str | None) -> dict[str, Any]:
        """Confirm step: the request comes from the stored plan, so the arguments are not sent again."""
        return await sensitive(task, project_id, "", "", {}, {}, plan_id, expected_hash, idempotency_key)

    # 1 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_import_video(asset_id: str | None = None) -> dict[str, Any]:
        """Report on imported videos. Import itself (upload or media-root reference) needs a rights attestation and is
        done only in the desktop app: without asset_id this returns needs_desktop_approval plus the existing asset ids;
        with asset_id it returns that asset's status and whether a valid attestation is on record. Takes no path."""
        if asset_id is not None:
            aid = _id(asset_id, "asset_id")
            a = (await api.get(f"{BASE}/assets/{aid}")).get("asset") or {}
            return {"ok": True, "asset": _asset(a), "attestation_valid": await attested(aid)}
        items = (await api.get(f"{BASE}/assets")).get("items") or []
        roots = (await api.get(f"{BASE}/media-roots")).get("roots") or []
        return _approval("importing a video records a rights attestation, which only the desktop app can do",
                         assets=[_asset(a) for a in items[:MAX_LIST]], media_root_count=len(roots))

    def _asset(a: dict[str, Any]) -> dict[str, Any]:
        keep = ("id", "status", "created_at", "container", "video_codec", "width", "height", "fps_num", "fps_den",
                "frame_count", "duration_us", "vfr", "audio_present", "audio_codec", "sample_rate", "channels",
                "rotation", "has_proxy", "has_audio_extract")
        d = {k: a.get(k) for k in keep if k in a}
        d["has_attestation"] = bool(a.get("rights_attestation_id"))
        return d

    # 2 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_analyze(asset_id: str, idempotency_key: str, vlm: bool = False, scene_threshold: float | None = None,
                         min_scene_len_frames: int | None = None, vlm_frames_per_scene: int = 1) -> dict[str, Any]:
        """Queue local scene analysis (and optionally the local VLM pass) for an imported asset. Returns job ids; poll
        with vs_status. Needs a valid attestation already on record, else needs_desktop_approval."""
        aid = _id(asset_id, "asset_id")
        body: dict[str, Any] = {"vlm": bool(vlm), "vlm_frames_per_scene": int(vlm_frames_per_scene)}
        if scene_threshold is not None:
            body["scene_threshold"] = float(scene_threshold)
        if min_scene_len_frames is not None:
            body["min_scene_len_frames"] = int(min_scene_len_frames)
        res = await api.post(f"{BASE}/assets/{aid}/analyze", json_body=body, headers=_hdr(_idem(idempotency_key, True)))
        return _jobs_out(res)

    # 3 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_get_scenes(asset_id: str) -> dict[str, Any]:
        """Detected scenes of an analysed asset: ids, frame/time bounds, boundary type, motion/brightness numbers, the
        intensity-curve size and dialogue-region timings. No thumbnails, paths or VLM text."""
        res = await api.get(f"{BASE}/assets/{_id(asset_id, 'asset_id')}/scenes")
        return {"ok": True, "asset_id": asset_id, "scenes": scrub(res.get("scenes")), "visual_curve": _curve(res.get("visual_curve")),
                "dialogue_regions": scrub([{k: r.get(k) for k in ("start_us", "end_us", "kind") if k in r}
                                           for r in (res.get("dialogue_regions") or []) if isinstance(r, dict)]),
                "heuristic": bool(res.get("heuristic"))}

    # 4 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_create_project(asset_id: str, name: str, mode: str = "emotional",
                                idempotency_key: str | None = None) -> dict[str, Any]:
        """Create a score project for an asset (mode: emotional | scene_sync | precision). Returns the project id and
        its first revision."""
        aid = _id(asset_id, "asset_id")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200:
            raise PlanError("name must be 1-200 characters")
        _scan_input({"name": name}, "name")
        res = await api.post(f"{BASE}/projects", json_body={"asset_id": aid, "name": name.strip(),
                                                            "mode": _enum(mode, MODES, "mode")},
                             headers=_hdr(_idem(idempotency_key, False)))
        p = res.get("project") or {}
        return {"ok": True, "project": _project(p)}

    def _project(p: dict[str, Any]) -> dict[str, Any]:
        sheet = p.get("cuesheet") or {}
        cues = sheet.get("cues") or []
        return {"id": p.get("id"), "name": clean_text(str(p.get("name") or ""), 120), "asset_id": p.get("video_id"),
                "mode": p.get("mode"), "revision_id": p.get("revision_id"), "seq": p.get("seq"),
                "can_undo": p.get("can_undo"), "can_redo": p.get("can_redo"), "cue_count": len(cues),
                "hit_count": len(sheet.get("hit_points") or []),
                "cues": [{"id": c.get("id"), "title": clean_text(str(c.get("title") or ""), 80), "role": c.get("role"),
                          "start_us": c.get("start_us"), "end_us": c.get("end_us"), "locked": c.get("locked"),
                          "gen_status": c.get("gen_status"), "take_id": c.get("take_id"), "take_ids": c.get("take_ids")}
                         for c in cues[:MAX_LIST] if isinstance(c, dict)],
                "created_at": p.get("created_at"), "updated_at": p.get("updated_at")}

    # 5 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_draft_cuesheet(project_id: str, prompt: str = "", idempotency_key: str | None = None) -> dict[str, Any]:
        """Draft the cue sheet deterministically from the analysis (no LLM). `prompt` is optional short creative text
        (max 2000 chars; no paths/URLs). Returns the new revision, cue ids and a draft report (prompts are not echoed)."""
        pid = _id(project_id, "project_id")
        if not isinstance(prompt, str) or len(prompt) > 2000:
            raise PlanError("prompt must be at most 2000 characters")
        _scan_input({"prompt": prompt}, "prompt")
        res = await api.post(f"{BASE}/projects/{pid}/cuesheet/draft", json_body={"prompt": prompt, "use_llm": False},
                             headers=_hdr(_idem(idempotency_key, False)))
        return _revision(res)

    # 6 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_edit_cuesheet(project_id: str, base_revision_id: str, ops: list[dict[str, Any]],
                               idempotency_key: str | None = None) -> dict[str, Any]:
        """Apply edit operations (backend op vocabulary, e.g. cue/hit/settings updates) on top of base_revision_id. A
        stale base revision is rejected by the backend with its typed error. Ops may not contain paths, URLs, files,
        models, credentials or consent/attestation fields."""
        pid = _id(project_id, "project_id")
        rid = _id(base_revision_id, "base_revision_id")
        if not isinstance(ops, list) or not 1 <= len(ops) <= 500 or not all(isinstance(o, dict) for o in ops):
            raise PlanError("ops must be a list of 1-500 operation objects")
        _scan_input(ops)
        res = await api.request("PUT", f"{BASE}/projects/{pid}/cuesheet", json_body={"base_revision_id": rid, "ops": ops},
                                headers=_hdr(_idem(idempotency_key, False)))
        return _revision(res)

    # 7 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_generate(project_id: str, scope: str = "all", cue_ids: list[str] | None = None, variants: int = 1,
                          plan_id: str | None = None, expected_hash: str | None = None,
                          idempotency_key: str | None = None) -> dict[str, Any]:
        """Generate music for cues (scope: all | stale | cues). Two steps: call without plan_id to get a plan and its
        request_hash (nothing queued); call again with plan_id, expected_hash and idempotency_key to queue it. Returns
        needs_desktop_approval unless the backend already holds a valid attestation for the video."""
        pid = _id(project_id, "project_id")
        if plan_id:
            return await confirm("vs_generate", pid, plan_id, expected_hash, idempotency_key)
        _enum(scope, SCOPES, "scope")
        if isinstance(variants, bool) or not isinstance(variants, int) or not 1 <= variants <= 4:
            raise PlanError("variants must be 1-4")
        ids = [_cue(c) for c in cue_ids] if cue_ids else None
        if scope == "cues" and not ids:
            raise PlanError("scope 'cues' needs cue_ids")
        body: dict[str, Any] = {"scope": scope, "variants": variants}
        if ids:
            body["cue_ids"] = ids
        return await sensitive("vs_generate", pid, "POST", f"{BASE}/projects/{pid}/generate", body,
                               {"scope": scope, "cue_count": len(ids) if ids else None, "variants": variants,
                                "gpu_job_concurrency": "one heavy job at a time"},
                               plan_id, expected_hash, idempotency_key)

    # 8 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_regenerate_cue(project_id: str, cue_id: str, seed: int | None = None, task: str = "text2music",
                                force: bool = False, prompt_override: str | None = None, plan_id: str | None = None,
                                expected_hash: str | None = None, idempotency_key: str | None = None) -> dict[str, Any]:
        """Regenerate one cue (task: text2music | repaint | cover; optional seed and short prompt_override up to 480
        chars). Same plan/confirm flow as vs_generate; needs_desktop_approval without a valid attestation."""
        pid, cid = _id(project_id, "project_id"), _cue(cue_id)
        if plan_id:
            return await confirm("vs_regenerate_cue", pid, plan_id, expected_hash, idempotency_key)
        body: dict[str, Any] = {"task": _enum(task, REGEN_TASKS, "task"), "force": bool(force)}
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2 ** 31 - 1:
                raise PlanError("seed must be a whole number from 0 to 2147483647")
            body["seed"] = seed
        if prompt_override is not None:
            if not isinstance(prompt_override, str) or len(prompt_override) > 480:
                raise PlanError("prompt_override must be at most 480 characters")
            _scan_input({"prompt_override": prompt_override}, "prompt_override")
            body["prompt_override"] = prompt_override
        return await sensitive("vs_regenerate_cue", pid, "POST", f"{BASE}/projects/{pid}/cues/{cid}/regenerate", body,
                               {"cue_id": cid, "task": task, "seed": seed, "has_prompt_override": prompt_override is not None,
                                "gpu_job_concurrency": "one heavy job at a time"},
                               plan_id, expected_hash, idempotency_key)

    # 9 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_render(project_id: str, preview: bool = True, quality: str = "standard", plan_id: str | None = None,
                        expected_hash: str | None = None, idempotency_key: str | None = None) -> dict[str, Any]:
        """Render the sync mix. preview=true queues a preview directly (idempotency_key required). preview=false is a
        full render that counts as export use: it needs the plan/confirm flow and an attestation already on record."""
        pid = _id(project_id, "project_id")
        if plan_id and preview:
            raise PlanError("plan_id belongs to a full render: pass preview=false when confirming")
        if plan_id:
            return await confirm("vs_render", pid, plan_id, expected_hash, idempotency_key)
        _enum(quality, QUALITIES, "quality")
        body = {"preview": bool(preview), "quality": quality}
        if preview:
            res = await api.post(f"{BASE}/projects/{pid}/render", json_body=body, headers=_hdr(_idem(idempotency_key, True)))
            return _jobs_out(res)
        return await sensitive("vs_render", pid, "POST", f"{BASE}/projects/{pid}/render", body,
                               {"preview": False, "quality": quality}, plan_id, expected_hash, idempotency_key)

    # 10 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_get_sync_report(project_id: str) -> dict[str, Any]:
        """Sync report (hit errors, ducking, drift) of the latest preview or render. No audio, no paths."""
        res = await api.get(f"{BASE}/projects/{_id(project_id, 'project_id')}/sync-report")
        return {"ok": True, "artifact_id": res.get("artifact_id"), "report": scrub(res.get("report"))}

    # 11 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_export(project_id: str, formats: list[str] | None = None, stems: bool = False,
                        video_mode: str | None = None, video_mix: str = "music_only",
                        interchange: list[str] | None = None, ai_tag: bool = True, plan_id: str | None = None,
                        expected_hash: str | None = None, idempotency_key: str | None = None) -> dict[str, Any]:
        """Queue an export (audio formats wav|flac|mp3, stems, muxed video via video_mode=copy_video_replace_audio,
        interchange json|csv|edl|fcpxml|otio). Plan/confirm flow; needs_desktop_approval without a valid attestation.
        Files stay in the app; the result is job and artifact ids only (no download, no paths)."""
        pid = _id(project_id, "project_id")
        if plan_id:
            return await confirm("vs_export", pid, plan_id, expected_hash, idempotency_key)
        fm = [_enum(f, AUDIO_FORMATS, "formats[]") for f in (formats or [])]
        ic = [_enum(f, INTERCHANGE, "interchange[]") for f in (interchange or [])]
        body: dict[str, Any] = {"formats": fm, "stems": bool(stems), "interchange": ic, "ai_tag": bool(ai_tag)}
        if video_mode is not None:
            body["video"] = {"mode": _enum(video_mode, VIDEO_MODES, "video_mode"), "mix": _enum(video_mix, VIDEO_MIXES, "video_mix")}
        if not (fm or stems or ic or video_mode):
            raise PlanError("nothing to export: give formats, stems, interchange or video_mode")
        return await sensitive("vs_export", pid, "POST", f"{BASE}/projects/{pid}/export", body,
                               {"formats": fm, "stems": bool(stems), "interchange": ic, "video": video_mode,
                                "ai_tag": bool(ai_tag)}, plan_id, expected_hash, idempotency_key)

    # 12, 13 -----------------------------------------------------------------------------------------------------
    @tool
    async def vs_undo(project_id: str) -> dict[str, Any]:
        """Move the project to the previous cue-sheet revision (history is kept)."""
        return _revision(await api.post(f"{BASE}/projects/{_id(project_id, 'project_id')}/undo"))

    @tool
    async def vs_redo(project_id: str) -> dict[str, Any]:
        """Move the project to the next cue-sheet revision after an undo."""
        return _revision(await api.post(f"{BASE}/projects/{_id(project_id, 'project_id')}/redo"))

    # 14 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_status(job_id: str | None = None, project_id: str | None = None, asset_id: str | None = None) -> dict[str, Any]:
        """Status lookup. job_id -> that job; project_id -> project summary (cues, take ids, revision flags) plus its
        recent jobs; asset_id -> asset summary plus its jobs; no argument -> backend status (queue, adapter, ffmpeg,
        media-root count), project ids and asset ids."""
        out: dict[str, Any] = {"ok": True}
        if job_id is not None:
            out["job"] = _job((await api.get(f"{BASE}/jobs/{_id(job_id, 'job_id')}")).get("job") or {})
        if project_id is not None:
            pid = _id(project_id, "project_id")
            out["project"] = _project((await api.get(f"{BASE}/projects/{pid}")).get("project") or {})
            out["jobs"] = [_job(j) for j in ((await api.get(f"{BASE}/jobs", params={"project_id": pid, "limit": 20})).get("items") or [])]
        if asset_id is not None:
            aid = _id(asset_id, "asset_id")
            out["asset"] = _asset((await api.get(f"{BASE}/assets/{aid}")).get("asset") or {})
            if project_id is None:
                out["jobs"] = [_job(j) for j in ((await api.get(f"{BASE}/jobs", params={"asset_id": aid, "limit": 20})).get("items") or [])]
        if job_id is None and project_id is None and asset_id is None:
            out["backend"] = scrub(await api.get(f"{BASE}/status"))
            out["projects"] = [{"id": p.get("id"), "name": clean_text(str(p.get("name") or ""), 120), "asset_id": p.get("video_id"),
                                "mode": p.get("mode")} for p in ((await api.get(f"{BASE}/projects")).get("items") or [])[:MAX_LIST]]
            out["assets"] = [_asset(a) for a in ((await api.get(f"{BASE}/assets")).get("items") or [])[:MAX_LIST]]
        return out
