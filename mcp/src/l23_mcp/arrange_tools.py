"""MCP arrange / correct tools for the Cinematic Score Studio (WP-25C, docs/VID_MCP_TOOLS.md).

Thin, ids-only wrappers over the loopback REST router (`/api/video-score`, docs/VID_ARRANGEMENT_API.md). Rules:

* Every mutating tool is PROPOSE -> APPROVE. Called without `approval_id` it changes nothing and returns a proposal
  (server-generated one-time `approval_id`, `change_hash`, expiry, summary, cost estimate). Called with `approval_id` and
  the exact `expected_hash` it executes that exact change (see approvals.py for binding, expiry and single use).
* Rights/authorization are the backend's: the tool pre-checks the attestation only to answer `needs_desktop_approval`
  early, the REST route re-checks (RIGHTS_REQUIRED / CONSENT_REVOKED) and is the authority. Nothing grants consent.
* No path, URL, shell, model or consent parameter exists; ids and enums are validated before any HTTP call.
* The one-heavy-job gate and the per-duration GPU budget are the backend's; here a busy GPU refuses the apply BEFORE
  the approval is consumed (GPU_BUSY, retryable) and budgets can only be tightened.
* Errors: `{ok:false, error:{code, message, details, retryable, hint}}`, codes reused from the backend (INVALID_INPUT,
  RIGHTS_REQUIRED, ARRANGEMENT_CONFLICT, GPU_BUDGET_EXCEEDED, GPU_BUSY, POLICY_VIOLATION, ...).
* Mutations carry `meta: {actor: "mcp", change_hash}` inside the revision op payload (cue-sheet edits) and are
  journaled (`vs_change_log`); jobs are tagged with the `X-L23-Actor: mcp` header (see docs for the backend gap).
"""
from __future__ import annotations

import re
from typing import Any, Awaitable, Callable

from .api import Api, ApiError
from .approvals import ApprovalError, ApprovalStore, Proposal
from .plans import PlanError, canonical_hash
from .redact import clean_text
from .video_tools import (AUDIO_FORMATS, BASE, CUE_RE, INTERCHANGE, VIDEO_MIXES, VIDEO_MODES, APPROVAL_CODES, _enum,
                          _id, _jobs_out, _revision, _scan_input, scrub)

ARRANGE_TOOL_NAMES = ("vs_arrange_plan", "vs_arrange", "vs_get_arrangement", "vs_list_unresolved_hits",
                      "vs_propose_alternatives", "vs_correct_hit", "vs_adjust_intensity", "vs_adjust_tempo",
                      "vs_preview_change", "vs_apply_change", "vs_export_soundtrack", "vs_change_log")
GENERATE_MODES = ("missing", "all", "none")
STRATEGIES = ("auto", "warp", "bar_edit", "accent", "repaint")
HIT_CLASSES = ("mandatory", "preferred", "optional")
NOT_HONOURED = ("UNRESOLVED", "PLACED_NOT_VERIFIED")
RETRYABLE = {"GPU_BUSY", "BACKEND_TIMEOUT", "BACKEND_UNREACHABLE", "ENGINE_TIMEOUT", "ENGINE_UNAVAILABLE"}
KINDS = ("arrange", "correct_hit", "adjust_intensity", "adjust_tempo", "export")
# per-duration caps of docs/VID_ARRANGEMENT_API.md section 2 (a request may only tighten them)
BUDGET_CAPS = ((30, 12, 420), (60, 18, 660), (180, 40, 1500))
ACTOR_HEADER = {"X-L23-Actor": "mcp"}
# which correction strategies each mode allows (docs/VID_ARRANGEMENT_API.md section 1)
MODE_STRATEGIES = {"emotional": ("auto", "warp"), "scene_sync": STRATEGIES, "precision": STRATEGIES}
STRATEGY_COST = {
    "warp": {"gpu_calls": 0, "cost": "cpu", "note": "time-stretch within the mode's limit (6 % Scene Sync, 8 % Precision)"},
    "bar_edit": {"gpu_calls": 0, "cost": "cpu", "note": "whole-bar insert/remove, at most 2 bars per cue, needs an editable grid"},
    "accent": {"gpu_calls": 0, "cost": "cpu", "note": "synthetic, labelled accent layer; verified against the mix"},
    "repaint": {"gpu_calls": 1, "cost": "gpu", "note": "last resort; only when the capability probe verified repaint; GPU budget applies"},
    "auto": {"gpu_calls": 1, "cost": "gpu_possible", "note": "ladder from the cheapest step; may reach repaint in Precision"},
}
STEP_OF = {"warp": "WARP", "bar_edit": "BAR_EDIT", "accent": "ACCENT", "repaint": "REPAINT"}


def structured(code: str, message: str, details: dict[str, Any] | None = None, retryable: bool | None = None,
               hint: str = "") -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": clean_text(message, 300),
                                   "details": scrub(details or {}),
                                   "retryable": (code in RETRYABLE) if retryable is None else bool(retryable),
                                   "hint": clean_text(hint, 300)}}


def _hit_id(value: Any) -> str:
    if not isinstance(value, str) or not CUE_RE.match(value):
        raise PlanError("hit_id is malformed", "Use a hit id from vs_list_unresolved_hits.")
    return value


def _unit(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise PlanError(f"{what} must be a number from 0 to 1")
    return float(value)


def _int_range(value: Any, what: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise PlanError(f"{what} must be a whole number from {lo} to {hi}")
    return value


def budget_cap(duration_us: int | None) -> dict[str, Any]:
    secs = (duration_us or 0) / 1e6
    for limit, calls, wall in BUDGET_CAPS:
        if secs <= limit:
            return {"max_calls": calls, "max_wall_s": wall}
    return {"max_calls": BUDGET_CAPS[-1][1], "max_wall_s": BUDGET_CAPS[-1][2], "beyond_documented_range": True}


def register_arrange_tools(mcp: Any, api: Api, approvals: ApprovalStore) -> None:
    """Register the 12 arrange/correct tools on an MCPServer."""

    def tool(fn: Callable[..., Awaitable[dict[str, Any]]]):
        async def wrapper(*a: Any, **kw: Any) -> dict[str, Any]:
            try:
                return await fn(*a, **kw)
            except ApprovalError as exc:
                return structured(exc.code, exc.message, exc.details, exc.retryable, exc.hint)
            except PlanError as exc:
                return structured("INVALID_INPUT", exc.message, None, False, exc.hint)
            except ApiError as exc:
                if exc.code in APPROVAL_CODES:  # rights gate: report only, never grant
                    out = structured(exc.code, exc.message, exc.details, False, exc.hint)
                    out.update(status="needs_desktop_approval", approval_reason=f"{exc.code}: {exc.message}",
                               next_step="Open the L23 Music Studio desktop app and review the rights attestation; "
                                         "this server cannot grant it. Nothing was queued or changed.")
                    return out
                return structured(exc.code, exc.message, exc.details, None, exc.hint)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return mcp.tool()(wrapper)

    # -- shared reads ----------------------------------------------------------------------------------------------
    async def project_of(pid: str) -> dict[str, Any]:
        return (await api.get(f"{BASE}/projects/{pid}")).get("project") or {}

    async def attested(asset_id: str) -> bool:
        a = (await api.get(f"{BASE}/assets/{asset_id}")).get("asset") or {}
        aid = a.get("rights_attestation_id")
        if not aid:
            return False
        att = (await api.get(f"{BASE}/attestations/{aid}")).get("attestation") or {}
        return bool(att.get("owns_or_licensed")) and not att.get("revoked_at")

    async def need_rights(p: dict[str, Any], task: str) -> dict[str, Any] | None:
        if await attested(p.get("video_id") or ""):
            return None
        return {"ok": False, "status": "needs_desktop_approval", "task": task, "project_id": p.get("id"),
                "approval_reason": "the backend holds no valid rights attestation for this project's video",
                "error": {"code": "RIGHTS_REQUIRED", "message": "no valid rights attestation on record",
                          "details": {}, "retryable": False,
                          "hint": "Review the rights attestation in the desktop app; this server cannot grant it."},
                "next_step": "Open the L23 Music Studio desktop app and record or review the rights attestation. "
                             "Nothing was proposed, queued or changed."}

    async def gpu_state() -> dict[str, Any]:
        st = await api.get(f"{BASE}/status")
        gate = st.get("gpu_gate") or {}
        running = (st.get("queue") or {}).get("running") or 0
        busy = bool(gate.get("held")) or (isinstance(running, int) and running > 0)
        return {"busy": busy, "gpu_gate_held": bool(gate.get("held")), "jobs_running": running,
                "policy": "one heavy GPU job at a time (backend gate)"}

    async def arrangement_of(pid: str, arrangement_id: str | None = None) -> dict[str, Any] | None:
        try:
            params = {"arrangement_id": arrangement_id} if arrangement_id else None
            return await api.get(f"{BASE}/projects/{pid}/arrangement", params=params)
        except ApiError as exc:
            if exc.status == 404 and arrangement_id is None:
                return None            # "no arrangement yet"
            raise

    def issue(kind: str, p: dict[str, Any], change: dict[str, Any], summary: dict[str, Any],
              gpu: dict[str, Any] | None = None) -> dict[str, Any]:
        pr = approvals.propose(kind, p["id"], p.get("revision_id") or "", change, summary)
        out = {"ok": True, "status": "proposed", "applied": False, "kind": kind, "project_id": p["id"],
               "approval_id": pr.approval_id, "change_hash": pr.change_hash, "revision_id": pr.revision_id,
               "expires_in_s": int(approvals.ttl), "summary": summary,
               "next_step": "Review the summary (vs_preview_change shows it again). To execute, call the same tool with "
                            "approval_id and expected_hash=change_hash, or vs_apply_change. Nothing has been changed."}
        if gpu is not None:
            out["gpu"] = gpu
        return out

    # -- execution -------------------------------------------------------------------------------------------------
    async def run(kind: str, pid: str, approval_id: Any, expected_hash: Any,
                  tool_kinds: tuple[str, ...] | None) -> dict[str, Any]:
        pid = _id(pid, "project_id")
        pr = approvals.peek(approval_id, pid, tool_kinds)                 # shape/forgery/expiry before any HTTP
        p = await project_of(pid)
        miss = await need_rights(p, pr.kind)
        if miss is not None:
            approvals.record(pid, "refused_rights", pr.kind, p.get("revision_id"), pr.change_hash)
            return miss
        gpu = None
        if pr.kind in ("arrange", "correct_hit") and pr.change.get("uses_gpu"):
            gpu = await gpu_state()
            if gpu["busy"]:
                approvals.record(pid, "refused_gpu_busy", pr.kind, p.get("revision_id"), pr.change_hash)
                return structured("GPU_BUSY", "a heavy GPU job is already running (one at a time)", gpu, True,
                                  "Wait for the running job (vs_status), then apply again; the approval is still valid.")
        # consume: validate + single-use mark with no await in between (revision re-checked on the fresh project)
        pr = approvals.consume(approval_id, pid, expected_hash, p.get("revision_id") or "", tool_kinds)
        spec = pr.change["request"]
        headers = {**ACTOR_HEADER, "Idempotency-Key": "mcp-" + canonical_hash(approval_id)[:40]} if spec.get("jobs") else dict(ACTOR_HEADER)
        body = spec["body"]
        if spec["method"] == "PUT":       # cue-sheet edit: stamp the actor into the revision op payload
            body = {**body, "ops": [{**o, "meta": {"actor": "mcp", "change_hash": pr.change_hash}} for o in body["ops"]]}
        try:
            res = await api.request(spec["method"], spec["path"], json_body=body, headers=headers)
        except ApiError as exc:
            approvals.record(pid, "failed", pr.kind, pr.revision_id, pr.change_hash, approval_id, error=exc.code)
            raise
        if spec.get("jobs"):
            out = _jobs_out(res)
            approvals.record(pid, "applied", pr.kind, pr.revision_id, pr.change_hash, approval_id, job_ids=out["job_ids"])
        else:
            out = _revision(res)
            out["previous_revision_id"] = pr.revision_id
            out["undo"] = {"tool": "vs_undo", "args": {"project_id": pid},
                           "note": "restores previous_revision_id (history is kept; vs_redo reverses it)"}
            approvals.record(pid, "applied", pr.kind, pr.revision_id, pr.change_hash, approval_id,
                             new_revision_id=out.get("revision_id"))
        out.update(kind=pr.kind, applied=True, change_hash=pr.change_hash, actor="mcp")
        if gpu is not None:
            out["gpu"] = gpu
        return out

    # 1 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_arrange_plan(project_id: str) -> dict[str, Any]:
        """Read-only, CPU-only preflight of the arrangement (beat/bar grid per cue, typed conflicts with alternatives,
        whether the plan is feasible for the GPU). Starts no job, calls no engine, changes nothing."""
        pid = _id(project_id, "project_id")
        pre = (await api.post(f"{BASE}/projects/{pid}/arrangement/plan")).get("preflight") or {}
        return {"ok": True, "applied": False, "project_id": pid, "ok_for_gpu": pre.get("ok_for_gpu"),
                "blocking_conflicts": scrub(pre.get("blocking_conflicts")), "conflicts": scrub(pre.get("conflicts")),
                "cues": scrub([{k: c.get(k) for k in ("cue_id", "ok_for_gpu", "gen_bpm", "meter", "feasible",
                                                      "blocking_conflicts") if k in c}
                               for c in (pre.get("cues") or []) if isinstance(c, dict)])}

    # 2 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_arrange(project_id: str, generate: str = "missing", accents: bool = False, ai_accents: bool = False,
                         repaint: bool = False, require_feasible: bool = False, seed: int | None = None,
                         max_gpu_calls: int | None = None, max_gpu_wall_s: int | None = None,
                         approval_id: str | None = None, expected_hash: str | None = None) -> dict[str, Any]:
        """Start the arrangement job (vs.arrange: grid, per-hit correction ladder, final-render verification). Propose ->
        approve: without approval_id it only returns a proposal (cost estimate, preflight, GPU state) with a one-time
        approval_id; with approval_id and expected_hash=change_hash it queues the job. GPU budget can only be tightened
        (max_gpu_calls, max_gpu_wall_s). Needs a valid rights attestation already on record."""
        pid = _id(project_id, "project_id")
        if approval_id is not None:
            return await run("arrange", pid, approval_id, expected_hash, ("arrange",))
        body: dict[str, Any] = {"generate": _enum(generate, GENERATE_MODES, "generate"), "accents": bool(accents),
                                "ai_accents": bool(ai_accents), "repaint": bool(repaint),
                                "require_feasible": bool(require_feasible)}
        if seed is not None:
            body["seed"] = _int_range(seed, "seed", 0, 2 ** 31 - 1)
        gb: dict[str, Any] = {}
        if max_gpu_calls is not None:
            gb["max_calls"] = _int_range(max_gpu_calls, "max_gpu_calls", 0, 200)
        if max_gpu_wall_s is not None:
            gb["max_wall_s"] = _int_range(max_gpu_wall_s, "max_gpu_wall_s", 0, 7200)
        if gb:
            body["gpu_budget"] = gb
        p = await project_of(pid)
        miss = await need_rights(p, "vs_arrange")
        if miss:
            return miss
        mode = p.get("mode")
        if mode == "emotional" and (body["accents"] or body["ai_accents"] or body["repaint"]):
            raise ApprovalError("POLICY_VIOLATION", "Emotional mode never uses accents, bar edits or repaint",
                                {"reason": "MODE_FORBIDS_OPTION", "mode": mode}, False, "Switch the project to Scene Sync or Precision.")
        pre = (await api.post(f"{BASE}/projects/{pid}/arrangement/plan")).get("preflight") or {}
        if body["require_feasible"] and not pre.get("ok_for_gpu"):
            raise ApprovalError("ARRANGEMENT_CONFLICT", "preflight has blocking conflicts",
                                {"blocking_conflicts": pre.get("blocking_conflicts")}, False,
                                "Use vs_propose_alternatives / apply an alternative, or drop require_feasible.")
        gpu = await gpu_state()
        cap = budget_cap((p.get("cuesheet") or {}).get("duration_us"))
        uses_gpu = body["generate"] != "none" or mode == "precision" or body["repaint"]
        eff = {"max_calls": min(gb.get("max_calls", cap["max_calls"]), cap["max_calls"]),
               "max_wall_s": min(gb.get("max_wall_s", cap["max_wall_s"]), cap["max_wall_s"])}
        summary = {"mode": mode, "options": {k: v for k, v in body.items() if k != "gpu_budget"},
                   "preflight_ok_for_gpu": pre.get("ok_for_gpu"),
                   "blocking_conflict_ids": [c.get("id") for c in pre.get("blocking_conflicts") or [] if isinstance(c, dict)],
                   "cost_estimate": {"uses_gpu": uses_gpu, "gpu_budget_effective": eff, "budget_caps": cap,
                                     "basis": "upper bounds from the per-duration caps, not a measured prediction"},
                   "creates_revision": "arrangement record (cue sheet unchanged); previous arrangement is kept",
                   "gpu_job_concurrency": "one heavy job at a time"}
        request = {"method": "POST", "path": f"{BASE}/projects/{pid}/arrange", "body": body, "jobs": True}
        return issue("arrange", p, {"request": request, "uses_gpu": uses_gpu}, summary, gpu)

    # 3 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_get_arrangement(project_id: str, arrangement_id: str | None = None,
                                 include_hits: bool = False) -> dict[str, Any]:
        """Latest (or the given) arrangement: status, mode, aggregates (mandatory coverage, errors), GPU use, labels
        (FIXTURE / AI), export gate, and counts per hit status; include_hits adds one compact row per hit. No audio, no
        paths. ok with arranged=false when there is none yet."""
        pid = _id(project_id, "project_id")
        aid = _id(arrangement_id, "arrangement_id") if arrangement_id else None
        res = await arrangement_of(pid, aid)
        if res is None:
            return {"ok": True, "arranged": False, "project_id": pid,
                    "next_step": "vs_arrange_plan, then vs_arrange (propose -> approve)."}
        arr = res.get("arrangement") or {}
        rep = arr.get("report") or {}
        hits = [h for h in rep.get("hits") or [] if isinstance(h, dict)]
        counts: dict[str, int] = {}
        for h in hits:
            counts[str(h.get("status"))] = counts.get(str(h.get("status")), 0) + 1
        gate = res.get("export_gate") or {}
        out: dict[str, Any] = {
            "ok": True, "arranged": True, "project_id": pid,
            "arrangement": {k: arr.get(k) for k in ("arrangement_id", "revision_id", "current", "stale", "kind", "status",
                                                    "mode", "created_at", "parent_id", "job_id")},
            "aggregates": scrub(rep.get("aggregates")), "gpu": scrub(rep.get("gpu")), "labels": scrub(rep.get("labels")),
            "chance_level": scrub(rep.get("chance_level")), "continuity": scrub(rep.get("continuity")),
            "hit_status_counts": counts,
            "export_gate": {"applied": gate.get("applied"), "blocked": gate.get("blocked"),
                            "unresolved_mandatory": scrub(gate.get("unresolved_mandatory"))}}
        if include_hits:
            out["hits"] = [_hit_row(h) for h in hits[:200]]
        return out

    # 4 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_list_unresolved_hits(project_id: str, hit_class: str | None = None,
                                      include_accepted: bool = False) -> dict[str, Any]:
        """Hit points the arrangement did not honour: id, class, status (UNRESOLVED, PLACED_NOT_VERIFIED), typed reason,
        measured error vs tolerance, attempts made and alternatives. Mandatory first. Read-only."""
        pid = _id(project_id, "project_id")
        if hit_class is not None:
            _enum(hit_class, HIT_CLASSES, "hit_class")
        res = await arrangement_of(pid)
        if res is None:
            return {"ok": True, "arranged": False, "project_id": pid, "unresolved": [], "count": 0}
        rep = (res.get("arrangement") or {}).get("report") or {}
        want = NOT_HONOURED + (("USER_ACCEPTED_UNRESOLVED",) if include_accepted else ())
        rows = [_hit_row(h, full=True) for h in rep.get("hits") or [] if isinstance(h, dict) and h.get("status") in want
                and (hit_class is None or h.get("hit_class") == hit_class)]
        rows.sort(key=lambda r: (HIT_CLASSES.index(r["hit_class"]) if r["hit_class"] in HIT_CLASSES else 9, r["target_us"] or 0))
        return {"ok": True, "arranged": True, "project_id": pid, "count": len(rows), "unresolved": rows,
                "arrangement_current": (res.get("arrangement") or {}).get("current"),
                "export_blocked": (res.get("export_gate") or {}).get("blocked")}

    # 5 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_propose_alternatives(project_id: str, hit_id: str | None = None) -> dict[str, Any]:
        """Read-only. For one unresolved hit (or every unresolved hit): the correction strategies the project's mode
        allows, with cost estimates (GPU calls, CPU/GPU), which were already tried, plus the backend's own alternatives
        (reclassify, move hit, accept unresolved...). Applying one is vs_correct_hit (propose -> approve)."""
        pid = _id(project_id, "project_id")
        hid = _hit_id(hit_id) if hit_id is not None else None
        res = await arrangement_of(pid)
        if res is None:
            return {"ok": True, "arranged": False, "project_id": pid, "proposals": [],
                    "next_step": "Run vs_arrange first."}
        p = await project_of(pid)
        mode = p.get("mode") or "emotional"
        cap = budget_cap((p.get("cuesheet") or {}).get("duration_us"))
        per_call = round(cap["max_wall_s"] / max(1, cap["max_calls"]))
        rep = (res.get("arrangement") or {}).get("report") or {}
        hits = [h for h in rep.get("hits") or [] if isinstance(h, dict)]
        if hid is not None and hid not in {h.get("hit_id") for h in hits}:
            raise ApprovalError("INVALID_INPUT", "unknown hit id", {"hit_id": hid}, False, "Use vs_list_unresolved_hits.")
        targets = [h for h in hits if (h.get("hit_id") == hid if hid else h.get("status") in NOT_HONOURED)]
        out = []
        for h in targets:
            tried = {a.get("step") for a in h.get("attempts") or [] if isinstance(a, dict)}
            options = []
            for s in ("warp", "bar_edit", "accent", "repaint", "auto"):
                allowed = s in MODE_STRATEGIES.get(mode, ())
                cost = dict(STRATEGY_COST[s])
                if cost["gpu_calls"]:
                    cost["est_wall_s_per_call"] = per_call
                    cost["basis"] = "budget cap / call cap; an upper-bound estimate, not measured"
                options.append({"strategy": s, "available": allowed,
                                "unavailable_reason": None if allowed else f"not allowed in {mode} mode",
                                "already_tried": STEP_OF.get(s) in tried, "cost": cost,
                                "apply_with": {"tool": "vs_correct_hit", "args": {"project_id": pid, "hit_id": h.get("hit_id"),
                                                                                   "strategy": s}}})
            out.append({**_hit_row(h, full=True), "strategies": options,
                        "accept_unresolved_possible": h.get("hit_class") == "mandatory",
                        "accept_note": "export with explicit accept_unresolved + author (vs_export_soundtrack); the hit stays counted as not honoured"})
        return {"ok": True, "arranged": True, "project_id": pid, "mode": mode, "gpu_budget_caps": cap, "proposals": out,
                "applied": False}

    # 6 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_correct_hit(project_id: str, hit_id: str | None = None, strategy: str = "auto",
                             approval_id: str | None = None, expected_hash: str | None = None) -> dict[str, Any]:
        """Regenerate / correct ONE hit with a ladder pass (strategy: auto | warp | bar_edit | accent | repaint; Emotional
        only auto/warp). Propose -> approve: without approval_id returns a proposal; with approval_id and
        expected_hash it queues the vs.correct_hit job. Other cues are untouched. Needs an arrangement on the current
        revision and a valid rights attestation."""
        pid = _id(project_id, "project_id")
        if approval_id is not None:
            return await run("correct_hit", pid, approval_id, expected_hash, ("correct_hit",))
        hid = _hit_id(hit_id)
        _enum(strategy, STRATEGIES, "strategy")
        p = await project_of(pid)
        miss = await need_rights(p, "vs_correct_hit")
        if miss:
            return miss
        mode = p.get("mode")
        if strategy not in MODE_STRATEGIES.get(mode, STRATEGIES):
            raise ApprovalError("POLICY_VIOLATION", f"strategy {strategy} is not allowed in {mode} mode",
                                {"reason": "MODE_FORBIDS_STRATEGY", "allowed": list(MODE_STRATEGIES.get(mode, ()))}, False,
                                "Switch to Scene Sync or Precision, or use auto/warp.")
        if hid not in {h.get("id") for h in (p.get("cuesheet") or {}).get("hit_points") or []}:
            raise ApprovalError("INVALID_INPUT", "unknown hit id", {"hit_id": hid}, False, "Use vs_list_unresolved_hits.")
        res = await arrangement_of(pid)
        arr = (res or {}).get("arrangement") or {}
        if res is None or not arr.get("current"):
            raise ApprovalError("INVALID_INPUT", "no arrangement verified on the current revision", {}, False,
                                "Run vs_arrange first (propose -> approve).")
        gpu = await gpu_state()
        uses_gpu = STRATEGY_COST[strategy]["gpu_calls"] > 0
        summary = {"hit_id": hid, "strategy": strategy, "mode": mode, "cost_estimate": STRATEGY_COST[strategy],
                   "gpu_budget_caps": budget_cap((p.get("cuesheet") or {}).get("duration_us")),
                   "result": "a new arrangement (kind=correct, parent=current); other cues untouched; the previous one is kept",
                   "gpu_job_concurrency": "one heavy job at a time"}
        request = {"method": "POST", "path": f"{BASE}/projects/{pid}/hits/{hid}/correct", "body": {"strategy": strategy},
                   "jobs": True}
        return issue("correct_hit", p, {"request": request, "uses_gpu": uses_gpu}, summary, gpu)

    # 7, 8 -------------------------------------------------------------------------------------------------------
    async def _cue_edit(kind: str, pid: str, cue_id: str, fields: dict[str, Any], what: dict[str, Any],
                        extra: dict[str, Any]) -> dict[str, Any]:
        p = await project_of(pid)
        cue = next((c for c in (p.get("cuesheet") or {}).get("cues") or [] if c.get("id") == cue_id), None)
        if cue is None:
            raise ApprovalError("INVALID_INPUT", "unknown cue id", {"cue_id": cue_id}, False, "Use a cue id from vs_status.")
        if cue.get("locked"):
            raise ApprovalError("POLICY_VIOLATION", "the cue is locked", {"reason": "CUE_LOCKED", "cue_id": cue_id}, False,
                                "Unlock the cue in the desktop app first.")
        before = {k: cue.get(k) for k in fields}
        body = {"base_revision_id": p.get("revision_id"),
                "ops": [{"op": "cue.update", "cue_id": cue_id, "fields": fields}]}
        request = {"method": "PUT", "path": f"{BASE}/projects/{pid}/cuesheet", "body": body, "jobs": False}
        summary = {"cue_id": cue_id, "before": before, "after": fields, **what,
                   "creates_revision": "one new cue-sheet revision (undo with vs_undo)",
                   "arrangement_effect": "the existing arrangement becomes stale on the new revision; re-run vs_arrange",
                   "has_takes": bool(cue.get("take_ids") or cue.get("take_id")), **extra}
        return issue(kind, p, {"request": request, "uses_gpu": False}, summary)

    @tool
    async def vs_adjust_intensity(project_id: str, cue_id: str | None = None, intensity_start: float | None = None,
                                  intensity_end: float | None = None, delta: float | None = None,
                                  approval_id: str | None = None, expected_hash: str | None = None) -> dict[str, Any]:
        """Propose a musical-intensity change for one cue: absolute intensity_start/intensity_end (0..1) or a delta
        (-1..1 added to both, clamped). Creates a PROPOSED revision only; apply with approval_id + expected_hash (or
        vs_apply_change). Locked cues are refused. Does not regenerate audio by itself."""
        pid = _id(project_id, "project_id")
        if approval_id is not None:
            return await run("adjust_intensity", pid, approval_id, expected_hash, ("adjust_intensity",))
        if not isinstance(cue_id, str) or not CUE_RE.match(cue_id):
            raise PlanError("cue_id is malformed", "Use a cue id from vs_status.")
        if delta is None and intensity_start is None and intensity_end is None:
            raise PlanError("give intensity_start/intensity_end or delta")
        if delta is not None and (intensity_start is not None or intensity_end is not None):
            raise PlanError("give either delta or absolute intensities, not both")
        fields: dict[str, Any] = {}
        if delta is not None:
            if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not -1.0 <= float(delta) <= 1.0:
                raise PlanError("delta must be a number from -1 to 1")
            p0 = await project_of(pid)
            cue = next((c for c in (p0.get("cuesheet") or {}).get("cues") or [] if c.get("id") == cue_id), None)
            if cue is None:
                raise ApprovalError("INVALID_INPUT", "unknown cue id", {"cue_id": cue_id}, False, "Use a cue id from vs_status.")
            for k in ("intensity_start", "intensity_end"):
                fields[k] = round(min(1.0, max(0.0, float(cue.get(k, 0.5)) + float(delta))), 4)
        else:
            if intensity_start is not None:
                fields["intensity_start"] = _unit(intensity_start, "intensity_start")
            if intensity_end is not None:
                fields["intensity_end"] = _unit(intensity_end, "intensity_end")
        return await _cue_edit("adjust_intensity", pid, cue_id, fields, {"change": "intensity"}, {})

    @tool
    async def vs_adjust_tempo(project_id: str, cue_id: str | None = None, tempo_bpm: float | None = None,
                              approval_id: str | None = None, expected_hash: str | None = None) -> dict[str, Any]:
        """Propose a target tempo (30-300 bpm) for one cue. Creates a PROPOSED revision only; apply with approval_id +
        expected_hash. Existing takes keep their audio: regenerate or re-arrange the cue afterwards for the new grid.
        Locked cues are refused."""
        pid = _id(project_id, "project_id")
        if approval_id is not None:
            return await run("adjust_tempo", pid, approval_id, expected_hash, ("adjust_tempo",))
        if not isinstance(cue_id, str) or not CUE_RE.match(cue_id):
            raise PlanError("cue_id is malformed", "Use a cue id from vs_status.")
        if isinstance(tempo_bpm, bool) or not isinstance(tempo_bpm, (int, float)) or not 30.0 <= float(tempo_bpm) <= 300.0:
            raise PlanError("tempo_bpm must be a number from 30 to 300")
        return await _cue_edit("adjust_tempo", pid, cue_id, {"tempo_bpm": float(tempo_bpm)}, {"change": "tempo"},
                               {"requires_regeneration_for_audio": True})

    # 9 ----------------------------------------------------------------------------------------------------------
    @tool
    async def vs_preview_change(project_id: str, approval_id: str) -> dict[str, Any]:
        """Read-only. Show what an open proposal would do (before/after values, job options, cost, export gate) and
        whether it is still valid (not expired/used, still on the current revision, GPU idle). Changes nothing. It does
        NOT render audio: a rendered preview of an unapplied revision needs backend support (see docs/VID_MCP_TOOLS.md)."""
        pid = _id(project_id, "project_id")
        pr = approvals.peek(approval_id, pid)
        p = await project_of(pid)
        current = p.get("revision_id")
        gpu = await gpu_state() if pr.change.get("uses_gpu") else None
        out = {"ok": True, "applied": False, "preview_kind": "metadata", "kind": pr.kind, "project_id": pid,
               "change_hash": pr.change_hash, "proposed_on_revision": pr.revision_id, "current_revision": current,
               "still_valid": current == pr.revision_id and not (gpu or {}).get("busy"),
               "stale": current != pr.revision_id, "expires_in_s": max(0, int(pr.expires_at - approvals.clock())),
               "summary": pr.summary, "audio_preview_rendered": False}
        if gpu is not None:
            out["gpu"] = gpu
        if pr.kind == "arrange":
            pre = (await api.post(f"{BASE}/projects/{pid}/arrangement/plan")).get("preflight") or {}
            out["preflight"] = {"ok_for_gpu": pre.get("ok_for_gpu"),
                                "blocking_conflict_ids": [c.get("id") for c in pre.get("blocking_conflicts") or [] if isinstance(c, dict)]}
        return out

    # 10 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_apply_change(project_id: str, approval_id: str, expected_hash: str) -> dict[str, Any]:
        """Apply an open proposal of any kind (arrange, correct_hit, adjust_intensity, adjust_tempo, export). Requires the
        server-issued approval_id and expected_hash=change_hash of that exact proposal; single use; refused when expired,
        forged, for another project/revision, or when the GPU is busy (approval kept). Rights are re-checked by the backend."""
        return await run("", project_id, approval_id, expected_hash, None)

    # 11 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_export_soundtrack(project_id: str, formats: list[str] | None = None, stems: bool = False,
                                   video_mode: str | None = None, video_mix: str = "music_only",
                                   interchange: list[str] | None = None, ai_tag: bool = True,
                                   accept_unresolved: bool = False, author: str | None = None,
                                   approval_id: str | None = None, expected_hash: str | None = None) -> dict[str, Any]:
        """Export the soundtrack (wav|flac|mp3, stems, muxed video with video_mode=copy_video_replace_audio,
        interchange json|csv|edl|fcpxml|otio). The export gate is respected: unresolved mandatory hits give
        ARRANGEMENT_CONFLICT (409) with the list. accept_unresolved=true needs an author (audited, bound to the exact
        hit ids, hits stay counted as not honoured). Propose -> approve like the other mutating tools. Files stay in the app."""
        pid = _id(project_id, "project_id")
        if approval_id is not None:
            return await run("export", pid, approval_id, expected_hash, ("export",))
        fm = [_enum(f, AUDIO_FORMATS, "formats[]") for f in (formats or [])]
        ic = [_enum(f, INTERCHANGE, "interchange[]") for f in (interchange or [])]
        if not (fm or stems or ic or video_mode):
            raise PlanError("nothing to export: give formats, stems, interchange or video_mode")
        body: dict[str, Any] = {"formats": fm, "stems": bool(stems), "interchange": ic, "ai_tag": bool(ai_tag),
                                "accept_unresolved": False}
        if video_mode is not None:
            body["video"] = {"mode": _enum(video_mode, VIDEO_MODES, "video_mode"), "mix": _enum(video_mix, VIDEO_MIXES, "video_mix")}
        if accept_unresolved:
            if not isinstance(author, str) or not 1 <= len(author.strip()) <= 60:
                raise PlanError("accept_unresolved needs an author (1-60 characters) for the audit trail")
            _scan_input({"author": author}, "author")
        p = await project_of(pid)
        miss = await need_rights(p, "vs_export_soundtrack")
        if miss:
            return miss
        res = await arrangement_of(pid)
        gate = (res or {}).get("export_gate") or {}
        unresolved = [u.get("hit_id") for u in gate.get("unresolved_mandatory") or [] if isinstance(u, dict)]
        if gate.get("blocked"):
            if not accept_unresolved:
                raise ApprovalError("ARRANGEMENT_CONFLICT", "unresolved mandatory hits block export",
                                    {"arrangement_id": gate.get("arrangement_id"),
                                     "unresolved_mandatory": gate.get("unresolved_mandatory")}, False,
                                    "Correct the hits (vs_propose_alternatives, vs_correct_hit), re-arrange, or export with "
                                    "accept_unresolved=true and an author.")
            body["accept_unresolved"] = sorted(unresolved)        # bound to the exact ids, never a blanket True
            body["author"] = "mcp:" + author.strip()               # type: ignore[union-attr]
        elif accept_unresolved:
            body["author"] = "mcp:" + author.strip()               # type: ignore[union-attr]
        request = {"method": "POST", "path": f"{BASE}/projects/{pid}/export", "body": body, "jobs": True}
        summary = {"formats": fm, "stems": bool(stems), "interchange": ic, "video": video_mode, "ai_tag": bool(ai_tag),
                   "export_gate": {"applied": gate.get("applied"), "blocked": bool(gate.get("blocked"))},
                   "accepting_unresolved_hit_ids": sorted(unresolved) if gate.get("blocked") else [],
                   "audit": "vs.arrangement.accept_unresolved row (actor, author, hit ids)" if gate.get("blocked") else None}
        return issue("export", p, {"request": request, "uses_gpu": False}, summary)

    # 12 ---------------------------------------------------------------------------------------------------------
    @tool
    async def vs_change_log(project_id: str, limit: int = 30) -> dict[str, Any]:
        """Journal of what this MCP server proposed, applied, failed or refused for the project (actor mcp, ids and
        hashes only; the approval id itself is never shown). Read-only; in-memory, cleared on restart. The backend
        revision log holds the same change_hash in the op meta of cue-sheet edits."""
        pid = _id(project_id, "project_id")
        return {"ok": True, "project_id": pid, "entries": approvals.entries(pid, _int_range(limit, "limit", 1, 200))}


def _hit_row(h: dict[str, Any], full: bool = False) -> dict[str, Any]:
    row = {"hit_id": h.get("hit_id"), "cue_id": h.get("cue_id"), "hit_class": h.get("hit_class"), "kind": h.get("kind"),
           "target_us": h.get("target_us"), "status": h.get("status"), "method": h.get("method"),
           "reason_code": h.get("reason_code"), "error_ms": h.get("error_ms"), "tolerance_ms": h.get("tolerance_ms")}
    if full:
        row.update(measured_us=h.get("measured_us"), event_confidence=h.get("event_confidence"),
                   nearest_event_ms=h.get("nearest_event_ms"),
                   mix_confirmation=scrub({k: (h.get("mix_confirmation") or {}).get(k) for k in ("confirmed", "reason", "step_db")}),
                   attempts=[{"step": a.get("step"), "result": a.get("result"), "reason": a.get("reason")}
                             for a in (h.get("attempts") or [])[:8] if isinstance(a, dict)],
                   alternatives=scrub((h.get("alternatives") or [])[:6]))
    return scrub(row)
