"""Local plan records: validation, hashing and expiry. Plans live in memory only and never touch disk."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable

PLAN_TTL_S = 600
MAX_PLANS = 200
ENGINES = ("yue2", "ace_step", "stable_audio", "ace_music")  # backend gen_queue.ENGINES
MAX_TAKES = 64  # routes_jobs.MAX_TAKES
MAX_REQUEST_BYTES = 20_000
GENERATE = "generate"
APPROVAL_TASKS = ("voice_render", "train", "export")
TASKS = (GENERATE, *APPROVAL_TASKS)

# keys that could carry a filesystem path, URL, model file, command or credential: refused anywhere in parameters
_FORBIDDEN_KEY = re.compile(
    r"(?i)(path|(^|_)files?($|_)|(^|_)dir($|_)|directory|folder|(^|_)(url|uri)($|_)|lora|checkpoint|weights|"
    r"(^|_)samples?($|_)|reference|ref_audio|token|secret|password|shell|cmd|command|exec|script|consent|grant|"
    r"rights|attest|holder|(^|_)(src|ctx|init|context|source|input)_?audio)")
_ALLOWED_KEYS = {"audio_format"}
SOURCE_USES = ("cover", "reference")
SOURCE_TASK_TYPES = ("cover", "repaint", "lego", "extract", "complete")
_VOICE_KEYS = {"voice_profile_id", "voice_profile", "voice", "purpose", "commercial"}
_TRANSFER_KEY = re.compile(r"(?i)(export|upload|transfer|publish|share|send)")
_PATHLIKE_VALUE = re.compile(r"(?i)(^[a-z]:[\\/]|^\\\\|^/(home|users|mnt|tmp|var|etc|root)/|^file://|^https?://)")


class PlanError(ValueError):
    def __init__(self, message: str, hint: str = "Adjust the parameters and plan again."):
        super().__init__(message)
        self.message, self.hint = message, hint


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _scan(obj: Any, where: str = "parameters", depth: int = 0) -> None:
    if depth > 6:
        raise PlanError(f"{where} is nested too deeply")
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if ks not in _ALLOWED_KEYS and _FORBIDDEN_KEY.search(ks):
                raise PlanError(f"parameter '{ks}' is not accepted over MCP (paths, files, URLs, models, credentials and "
                                "consent cannot be passed through this server)",
                                "Use the desktop app for anything that needs a file, a model or a consent.")
            _scan(v, f"{where}.{ks}", depth + 1)
    elif isinstance(obj, list):
        if len(obj) > 100:
            raise PlanError(f"{where} has too many items")
        for v in obj:
            _scan(v, where, depth + 1)
    elif isinstance(obj, str) and _PATHLIKE_VALUE.search(obj.strip()):
        raise PlanError(f"{where} looks like a path or URL; paths and URLs are not accepted over MCP")


def needs_approval(task: str, params: dict[str, Any]) -> str | None:
    """Reason the task must be approved in the desktop app, or None."""
    if task == "voice_render":
        return "voice use needs a reviewed consent and approval in the desktop app"
    if task == "train":
        return "training needs rights confirmation and approval in the desktop app"
    if task == "export":
        return "external transfer / export needs approval in the desktop app"
    if params.get("voice_profile_id") or params.get("voice_profile") or params.get("voice"):
        return "voice use needs a reviewed consent and approval in the desktop app"
    for k, v in params.items():
        if _TRANSFER_KEY.search(str(k)) and v:
            return "external transfer needs approval in the desktop app"
    return None


def build_spec(params: dict[str, Any], project_id: int | None) -> dict[str, Any]:
    """Mirror of the backend's POST /api/jobs spec rules (routes_jobs._parse_spec) for a single batch entry."""
    if not isinstance(params, dict):
        raise PlanError("parameters must be an object")
    engine = params.get("engine")
    if engine not in ENGINES:
        raise PlanError(f"parameters.engine must be one of {list(ENGINES)}")
    request = params.get("request", {})
    if not isinstance(request, dict):
        raise PlanError("parameters.request must be an object")
    src_id = params.get("source_track_id")
    src_use = params.get("source_use")
    if src_id is not None or src_use is not None:
        if engine != "ace_step":
            raise PlanError("source_track_id / source_use are only supported for engine ace_step")
        if isinstance(src_id, bool) or not isinstance(src_id, int) or src_id < 1:
            raise PlanError("parameters.source_track_id must be a library track id")
        if src_use not in SOURCE_USES:
            raise PlanError(f"parameters.source_use must be one of {list(SOURCE_USES)}")
    elif engine == "ace_step" and str(request.get("task_type") or "text2music").lower() in SOURCE_TASK_TYPES:
        raise PlanError("this task needs source audio; give parameters.source_track_id (a library track) and source_use. "
                        "Paths, uploads and URLs are not accepted over MCP.")
    takes = params.get("takes", 1)
    if isinstance(takes, bool) or not isinstance(takes, int) or not 1 <= takes <= MAX_TAKES:
        raise PlanError(f"parameters.takes must be a whole number from 1 to {MAX_TAKES}")
    title = params.get("title", "")
    if not isinstance(title, str) or len(title) > 200:
        raise PlanError("parameters.title must be a string of at most 200 characters")
    if engine == "ace_step" and request.get("audio_format") not in (None, "wav", "mp3", "flac"):
        raise PlanError("request.audio_format must be wav, mp3 or flac")
    if engine == "yue2" and request.get("continue_from") is not None:
        cf = request["continue_from"]
        if isinstance(cf, bool) or not isinstance(cf, int) or cf < 1:
            raise PlanError("request.continue_from must be a track id")
    if len(json.dumps(request)) > MAX_REQUEST_BYTES:
        raise PlanError("request is too large")
    _scan({k: v for k, v in params.items() if k != "request"})
    _scan(request, "parameters.request")
    if src_id is not None:
        request = dict(request)
        if src_use == "cover":
            request["task_type"] = "cover"
        elif str(request.get("task_type") or "text2music").lower() != "text2music":
            raise PlanError("source_use=reference makes a new song in the style of the track: request.task_type must be text2music")
        # server-side declaration: only a track made in this app can be declared own_generated; the backend re-checks it and
        # refuses uploaded/external tracks (MCP can never attest rights)
        request["source_rights"] = {"basis": "own_generated", "track_id": src_id}
    save: dict[str, Any] = {"title": title}
    if project_id is not None:
        save["project_id"] = project_id  # backend ignores unknown save keys; job_list filters on it
    return {"engine": engine, "batch": [{"request": request, "takes": takes, "save": save}]}


@dataclass
class Plan:
    plan_id: str
    task: str
    project_id: int | None
    spec: dict[str, Any] | None
    request_hash: str
    expires_at: float
    approval_reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    submitted_key: str | None = None
    job_ids: list[int] = field(default_factory=list)

    def current_hash(self) -> str:
        return canonical_hash({"task": self.task, "project_id": self.project_id, "spec": self.spec})


class PlanStore:
    def __init__(self, clock: Callable[[], float] = time.time, ttl: float = PLAN_TTL_S):
        self.clock, self.ttl = clock, ttl
        self._plans: dict[str, Plan] = {}

    def _gc(self) -> None:
        now = self.clock()
        for pid in [p for p, pl in self._plans.items() if pl.expires_at <= now]:
            del self._plans[pid]
        while len(self._plans) >= MAX_PLANS:
            del self._plans[next(iter(self._plans))]

    def add(self, task: str, project_id: int | None, spec: dict[str, Any] | None, approval_reason: str | None,
            warnings: list[str], resources: dict[str, Any]) -> Plan:
        self._gc()
        plan = Plan("plan_" + secrets.token_hex(8), task, project_id, spec, "", self.clock() + self.ttl,
                    approval_reason, warnings, resources)
        plan.request_hash = plan.current_hash()
        self._plans[plan.plan_id] = plan
        return plan

    def get(self, plan_id: str) -> Plan | None:
        """None when unknown or expired (expired plans are dropped)."""
        pl = self._plans.get(plan_id)
        if pl is None:
            return None
        if pl.expires_at <= self.clock():
            del self._plans[plan_id]
            return None
        return pl
