"""The editor assistant's inbox: where a PLAN written by the user's own, externally connected Claude client (Claude
Desktop / Claude Code through the MCP server in source/mcp) waits for the human in the editor.

What this module is, and is not:

* It never calls any language model and never applies anything. Natural-language interpretation happens in the
  USER'S connected Claude client, outside this app. The client submits a plan of whitelisted operations (the very set
  of frontend/src/audio/mixPro/assistantOps.ts, copied into assistant_ops_spec.json; a frontend test fails on drift).
* The editor (the Vue app) polls the inbox, validates the plan again, builds the same dry-run preview with a hash bound
  to the project revision and applies it ONLY after the human presses Confirm. There is no route here that applies a
  plan, so a direct API call or an MCP tool can queue a plan but can never change a project.
* Nothing is persisted: plans, the editor context and the dedup memory live in this process only and are dropped on a
  restart. Audit entries (submit / resolve) go to the L23 audit chain.
* The X-L23-Actor header is a label, not authentication (the server is loopback-only and has no login). The editor-only
  routes refuse a request that says it is the MCP server so a well-behaved client cannot use them by mistake; the real
  guarantee is structural (nothing here applies anything, the UI needs a click).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

SPEC_PATH = Path(__file__).with_name("assistant_ops_spec.json")
SPEC: dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

MAX_BODY_BYTES = 32 * 1024            # a submitted plan, serialised
MAX_SUMMARY = 300
MAX_PENDING = 10
MAX_GENERATE_PER_PLAN = 1
MAX_HISTORY = 200
PLAN_TTL_S = 10 * 60                  # the same ten minutes as the editor's own plans
LISTEN_TTL_S = 20.0                   # the editor must have polled this recently for a plan to be accepted
CONTEXT_MAX_BYTES = 128 * 1024
CONTEXT_MAX_LANES, CONTEXT_MAX_CLIPS, CONTEXT_MAX_BUSES = 64, 600, 8
RESOLUTIONS = ("applied", "rejected", "cancelled", "stale", "invalid", "expired")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
PLAN_ID = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
PATHLIKE = re.compile(r"(?i)(https?://|\bfile:|[A-Za-z]:[\\/]|\\\\|(?<![\w.:])/(?:home|Users|Volumes|mnt|tmp|var|opt|etc|root|data)/)")
_ID = re.compile(SPEC["id_pattern"])


class InboxError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, hint: str = "") -> None:
        super().__init__(message)
        self.code, self.message, self.status, self.hint = code, message, status, hint


def _canonical(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def ops_hash(ops: list[dict[str, Any]]) -> str:
    return hashlib.sha256(_canonical(ops).encode("utf-8")).hexdigest()


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _clean_field(op: str, f: str, v: Any) -> Any:
    rule = SPEC["fields"][f]
    kind = rule["kind"]

    def bad(why: str) -> InboxError:
        return InboxError("INVALID_OP", f"{op}: {f} {why}", 400)

    if kind == "id":
        if not isinstance(v, str) or not _ID.match(v):
            raise bad("must be an id")
        return v
    if kind == "idOrNull":
        if v is None:
            return None
        if not isinstance(v, str) or not _ID.match(v):
            raise bad("must be an id or null")
        return v
    if kind == "name":
        if not isinstance(v, str):
            raise bad("must be text")
        s = re.sub(r"[\x00-\x1f]", "", v).strip()
        if not s or len(s) > 60:
            raise bad("must be 1 to 60 characters")
        if PATHLIKE.search(s):
            raise bad("looks like a path or URL, which is not accepted")
        return s
    if kind == "prompt":
        if not isinstance(v, str):
            raise bad("must be text")
        s = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f]", " ", v)).strip()
        mx = rule.get("max", 400)
        if not s or len(s) > mx:
            raise bad(f"must be 1 to {mx} characters")
        if PATHLIKE.search(s):
            raise bad("looks like a path or URL, which is not accepted")
        return s
    if kind == "bool":
        if not isinstance(v, bool):
            raise bad("must be true or false")
        return v
    if kind == "num":
        if not _num(v) or v < rule["lo"] or v > rule["hi"]:
            raise bad(f"must be a number from {rule['lo']} to {rule['hi']}")
        return v
    if kind == "enum":
        if not isinstance(v, str) or v not in rule["values"]:
            raise bad("must be one of " + ", ".join(rule["values"]))
        return v
    if kind == "order":
        stages = SPEC["insert_stages"]
        if not isinstance(v, list) or sorted(v) != sorted(stages) or not all(isinstance(x, str) for x in v):
            raise bad("must list each of " + ", ".join(stages) + " once")
        return v
    raise bad("has an unknown rule")


def validate_ops(raw: Any) -> list[dict[str, Any]]:
    """The whitelist check (same rules as assistantOps.validateOps): only known operations, exactly their fields, every
    value typed and in range. Raises InboxError(INVALID_OP)."""
    mx = SPEC["max_ops"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= mx:
        raise InboxError("INVALID_OP", f"a plan has 1 to {mx} operations", 400)
    out: list[dict[str, Any]] = []
    for r in raw:
        if not isinstance(r, dict) or not isinstance(r.get("op"), str):
            raise InboxError("INVALID_OP", 'each operation is an object with an "op" name', 400)
        name = r["op"]
        if name not in SPEC["ops"]:
            raise InboxError("INVALID_OP", f'operation "{name[:40]}" is not supported (supported: {", ".join(SPEC["ops"])})', 400)
        req, opt = SPEC["ops"][name]["required"], SPEC["ops"][name]["optional"]
        extra = [k for k in r if k != "op" and k not in req and k not in opt]
        if extra:
            raise InboxError("INVALID_OP", f"{name} does not accept {', '.join(sorted(str(e)[:30] for e in extra))}", 400)
        o: dict[str, Any] = {"op": name}
        for f in req:
            if f not in r:
                raise InboxError("INVALID_OP", f"{name} needs {f}", 400)
            o[f] = _clean_field(name, f, r[f])
        for f in opt:
            if f in r:
                o[f] = _clean_field(name, f, r[f])
        out.append(o)
    if sum(1 for o in out if o["op"] == "generate_clip") > MAX_GENERATE_PER_PLAN:
        raise InboxError("INVALID_OP", f"a plan has at most {MAX_GENERATE_PER_PLAN} generate_clip (one GPU job at a time)", 400)
    return out


def _summary(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise InboxError("INVALID_INPUT", "summary must be text", 400)
    s = re.sub(r"[\x00-\x1f]", " ", raw).strip()
    if len(s) > MAX_SUMMARY:
        raise InboxError("TOO_LARGE", f"summary is at most {MAX_SUMMARY} characters", 413)
    if PATHLIKE.search(s):
        raise InboxError("INVALID_INPUT", "summary must not contain paths or URLs", 400)
    return s


class Inbox:
    def __init__(self, clock=time.time) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.plans: dict[str, dict[str, Any]] = {}
            self.by_client_id: dict[str, str] = {}
            self.resolved_keys: set[tuple[str, str]] = set()   # (ops_hash, base_revision) of resolved plans: replay guard
            self.context: dict[str, Any] | None = None
            self.listening: dict[str, Any] = {"accepting": False, "seen": 0.0}

    # -- editor side ----------------------------------------------------------------------------------------------
    def heartbeat(self, accepting: bool) -> None:
        with self._lock:
            self.listening = {"accepting": bool(accepting), "seen": self._clock()}
            if not accepting:
                self.context = None

    def is_listening(self) -> bool:
        return bool(self.listening["accepting"]) and self._clock() - self.listening["seen"] <= LISTEN_TTL_S

    def set_context(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise InboxError("INVALID_INPUT", "the context must be an object", 400)
        if len(_canonical(body).encode("utf-8")) > CONTEXT_MAX_BYTES:
            raise InboxError("TOO_LARGE", "the editor context is too large", 413)
        rev = body.get("revision")
        if not isinstance(rev, str) or not HEX64.match(rev):
            raise InboxError("INVALID_INPUT", "revision must be a 64-character lowercase hex hash", 400)
        share = bool(body.get("share_outline"))
        ctx: dict[str, Any] = {"revision": rev, "share_outline": share, "bpm": None, "lanes": [], "buses": [],
                               "lane_count": 0, "clip_count": 0, "updated_at": self._clock()}
        bpm = body.get("bpm")
        if _num(bpm):
            ctx["bpm"] = float(bpm)
        lanes = body.get("lanes") if isinstance(body.get("lanes"), list) else []
        if len(lanes) > CONTEXT_MAX_LANES:
            raise InboxError("TOO_LARGE", "too many lanes", 413)
        n_clips = 0
        for ln in lanes:
            if not isinstance(ln, dict) or not isinstance(ln.get("id"), str) or not _ID.match(ln["id"]):
                continue
            clips = []
            for c in (ln.get("clips") if isinstance(ln.get("clips"), list) else []):
                if isinstance(c, dict) and isinstance(c.get("id"), str) and _ID.match(c["id"]):
                    n_clips += 1
                    clips.append({"id": c["id"], "label": _label(c.get("label")),
                                  "start": float(c["start"]) if _num(c.get("start")) else None,
                                  "end": float(c["end"]) if _num(c.get("end")) else None})
            ctx["lanes"].append({"id": ln["id"], "name": _label(ln.get("name")), "clips": clips})
        if n_clips > CONTEXT_MAX_CLIPS:
            raise InboxError("TOO_LARGE", "too many clips", 413)
        # when the outline is not shared the editor sends lanes without clips: its own clip_count (a plain integer) is what is reported
        reported = body.get("clip_count")
        if isinstance(reported, int) and not isinstance(reported, bool) and n_clips <= reported <= 100_000:
            n_clips = reported
        ctx["lane_count"], ctx["clip_count"] = len(ctx["lanes"]), n_clips
        for b in (body.get("buses") if isinstance(body.get("buses"), list) else [])[:CONTEXT_MAX_BUSES]:
            if isinstance(b, dict) and isinstance(b.get("id"), str) and _ID.match(b["id"]):
                ctx["buses"].append({"id": b["id"], "name": _label(b.get("name"))})
        with self._lock:
            self.listening = {"accepting": True, "seen": self._clock()}
            self.context = ctx
        return ctx

    def visible_context(self) -> dict[str, Any]:
        """What the connected Claude client may read: the revision and counts always; lane / clip / bus names and ids only
        when the user switched the outline sharing on in the editor."""
        with self._lock:
            ctx, live = self.context, self.is_listening()
        if not live or ctx is None:
            return {"editor_listening": False}
        out: dict[str, Any] = {"editor_listening": True, "revision": ctx["revision"], "bpm": ctx["bpm"],
                               "lane_count": ctx["lane_count"], "clip_count": ctx["clip_count"], "outline_shared": ctx["share_outline"]}
        if ctx["share_outline"]:
            out["lanes"], out["buses"] = ctx["lanes"], ctx["buses"]
        return out

    def pending_for_editor(self) -> list[dict[str, Any]]:
        now = self._clock()
        with self._lock:
            self._expire(now)
            rows = [self._public(p, include_ops=True) for p in self.plans.values() if p["state"] in ("queued", "delivered")]
            for p in self.plans.values():
                if p["state"] == "queued":
                    p["state"], p["delivered_at"] = "delivered", now
        return rows

    def resolve(self, plan_id: str, state: str, reason: str) -> dict[str, Any]:
        if state not in RESOLUTIONS:
            raise InboxError("INVALID_INPUT", f"state must be one of {', '.join(RESOLUTIONS)}", 400)
        with self._lock:
            p = self.plans.get(plan_id)
            if p is None:
                raise InboxError("NOT_FOUND", "no such plan", 404)
            if p["state"] not in ("queued", "delivered"):
                raise InboxError("ALREADY_RESOLVED", f"this plan is already {p['state']}", 409)
            p["state"], p["reason"], p["resolved_at"] = state, re.sub(r"[\x00-\x1f]", " ", reason)[:200], self._clock()
            self.resolved_keys.add((p["ops_hash"], p["base_revision"] or ""))
            return self._public(p, include_ops=False)

    # -- client side (MCP) ---------------------------------------------------------------------------------------
    def submit(self, body: Any, raw_len: int | None = None, actor: str = "api") -> tuple[dict[str, Any], bool]:
        """Queues a plan. Returns (public view, created). Refusals: TOO_LARGE, INVALID_OP, INVALID_INPUT,
        EDITOR_NOT_LISTENING, NO_EDITOR_CONTEXT / STALE_REVISION (base_revision), REPLAYED, QUEUE_FULL."""
        if not isinstance(body, dict):
            raise InboxError("INVALID_INPUT", "the body must be an object", 400)
        size = raw_len if raw_len is not None else len(_canonical(body).encode("utf-8"))
        if size > MAX_BODY_BYTES:
            raise InboxError("TOO_LARGE", f"a plan is at most {MAX_BODY_BYTES // 1024} KiB", 413)
        unknown = [k for k in body if k not in ("client_plan_id", "ops", "summary", "base_revision")]
        if unknown:
            raise InboxError("INVALID_INPUT", f"unknown field(s): {', '.join(sorted(str(u)[:30] for u in unknown))}", 400)
        cid = body.get("client_plan_id")
        if not isinstance(cid, str) or not PLAN_ID.match(cid):
            raise InboxError("INVALID_INPUT", "client_plan_id is required (8-128 characters: letters, digits . _ : -)", 400)
        ops = validate_ops(body.get("ops"))
        summary = _summary(body.get("summary"))
        base = body.get("base_revision")
        if base is not None and (not isinstance(base, str) or not HEX64.match(base)):
            raise InboxError("INVALID_INPUT", "base_revision must be the 64-character revision from assistant_editor_state", 400)
        h = ops_hash(ops)
        with self._lock:
            now = self._clock()
            self._expire(now)
            prev_id = self.by_client_id.get(cid)
            if prev_id is not None and prev_id in self.plans:
                prev = self.plans[prev_id]
                if prev["state"] in ("queued", "delivered") and prev["ops_hash"] == h and prev["base_revision"] == base:
                    return self._public(prev, include_ops=False), False        # the same call again: idempotent
                raise InboxError("REPLAYED", "this client_plan_id was already used; every plan needs a fresh id", 409,
                                 "Read the editor state again and submit a new plan.")
            if base is not None and (h, base) in self.resolved_keys:
                raise InboxError("REPLAYED", "a plan with these operations on this revision was already decided", 409,
                                 "Read the editor state again; the project has moved on.")
            if not self.is_listening():
                raise InboxError("EDITOR_NOT_LISTENING", "no editor is accepting plans from a Claude client right now", 409,
                                 "In the editor open the Assistant and switch on 'Accept plans from my Claude client'.")
            if base is not None:
                if self.context is None:
                    raise InboxError("NO_EDITOR_CONTEXT", "the editor has not reported its revision yet", 409)
                if base != self.context["revision"]:
                    raise InboxError("STALE_REVISION", "the project changed since you read its revision", 409,
                                     "Call assistant_editor_state again and plan against the new revision.")
            if sum(1 for p in self.plans.values() if p["state"] in ("queued", "delivered")) >= MAX_PENDING:
                raise InboxError("QUEUE_FULL", f"at most {MAX_PENDING} plans wait for the user", 429, "Wait for the user to decide.")
            pid = "ib_" + secrets.token_hex(8)
            plan = {"id": pid, "client_plan_id": cid, "ops": ops, "ops_hash": h, "summary": summary, "base_revision": base,
                    "state": "queued", "reason": "", "created_at": now, "expires_at": now + PLAN_TTL_S, "delivered_at": None,
                    "resolved_at": None, "actor": "mcp" if actor == "mcp" else "api"}
            self.plans[pid] = plan
            self.by_client_id[cid] = pid
            while len(self.plans) > MAX_HISTORY:
                old = next(iter(self.plans))
                self.by_client_id.pop(self.plans[old]["client_plan_id"], None)
                del self.plans[old]
            return self._public(plan, include_ops=False), True

    def status(self, plan_id: str) -> dict[str, Any]:
        with self._lock:
            self._expire(self._clock())
            p = self.plans.get(plan_id)
            if p is None:
                raise InboxError("NOT_FOUND", "no such plan (plans are kept in memory only)", 404)
            return self._public(p, include_ops=False)

    # -- internals --------------------------------------------------------------------------------------------------
    def _expire(self, now: float) -> None:
        for p in self.plans.values():
            if p["state"] in ("queued", "delivered") and now > p["expires_at"]:
                p["state"], p["reason"], p["resolved_at"] = "expired", "nobody decided in time", now

    @staticmethod
    def _public(p: dict[str, Any], include_ops: bool) -> dict[str, Any]:
        out = {"id": p["id"], "client_plan_id": p["client_plan_id"], "state": p["state"], "summary": p["summary"],
               "operation_count": len(p["ops"]), "ops_hash": p["ops_hash"], "base_revision": p["base_revision"],
               "reason": p["reason"], "created_at": p["created_at"], "expires_at": p["expires_at"], "actor": p["actor"]}
        if include_ops:
            out["ops"] = p["ops"]
        return out


def _label(v: Any) -> str:
    s = re.sub(r"[\x00-\x1f]", "", v).strip()[:60] if isinstance(v, str) else ""
    return "" if PATHLIKE.search(s) else s


inbox = Inbox()
