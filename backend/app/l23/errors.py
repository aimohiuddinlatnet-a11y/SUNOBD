"""Typed L23 error codes, redaction of sensitive values for logs/audit, and the FastAPI handler.

Wire shape of every L23 error: {"schema_version": 1, "error": {"code", "message", "hint"}}.
"""
from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Any

SCHEMA_VERSION = 1


class ErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    RIGHTS_REQUIRED = "RIGHTS_REQUIRED"
    CONSENT_REVOKED = "CONSENT_REVOKED"
    MODEL_MISSING = "MODEL_MISSING"
    MODEL_LICENSE_BLOCKED = "MODEL_LICENSE_BLOCKED"
    UNSUPPORTED_TASK = "UNSUPPORTED_TASK"
    GPU_INCOMPATIBLE = "GPU_INCOMPATIBLE"
    INSUFFICIENT_VRAM = "INSUFFICIENT_VRAM"
    DISK_FULL = "DISK_FULL"
    ENGINE_TIMEOUT = "ENGINE_TIMEOUT"
    ENGINE_CRASH = "ENGINE_CRASH"
    QC_FAILED = "QC_FAILED"
    CANCELED = "CANCELED"
    # Cinematic Score Studio (docs/VID_ARCHITECTURE.md section 5), appended
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    ANALYSIS_FAILED = "ANALYSIS_FAILED"
    GPU_BUSY = "GPU_BUSY"
    SYNC_UNREACHABLE = "SYNC_UNREACHABLE"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    # Cinematic Score Studio arrangement (docs/VID_ARRANGEMENT_API.md), appended
    ARRANGEMENT_CONFLICT = "ARRANGEMENT_CONFLICT"
    GPU_BUDGET_EXCEEDED = "GPU_BUDGET_EXCEEDED"
    # Voice module (docs/VOICE_STATUS.md): the voice runtime, its pinned checkout or its approved weights are absent
    NOT_AVAILABLE = "NOT_AVAILABLE"
    # Generation audit D (typed refusals instead of silent fallbacks)
    MODEL_TASK_UNSUPPORTED = "MODEL_TASK_UNSUPPORTED"
    LORA_UNAVAILABLE = "LORA_UNAVAILABLE"
    GPU_DEVICE_INVALID = "GPU_DEVICE_INVALID"
    FFMPEG_MISSING = "FFMPEG_MISSING"
    OFFLINE_MODE = "OFFLINE_MODE"
    MODEL_INTEGRITY = "MODEL_INTEGRITY"


HTTP_STATUS = {
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.RIGHTS_REQUIRED: 403,
    ErrorCode.CONSENT_REVOKED: 403,
    ErrorCode.MODEL_MISSING: 409,
    ErrorCode.MODEL_LICENSE_BLOCKED: 403,
    ErrorCode.UNSUPPORTED_TASK: 422,
    ErrorCode.GPU_INCOMPATIBLE: 409,
    ErrorCode.INSUFFICIENT_VRAM: 409,
    ErrorCode.DISK_FULL: 507,
    ErrorCode.ENGINE_TIMEOUT: 504,
    ErrorCode.ENGINE_CRASH: 502,
    ErrorCode.QC_FAILED: 422,
    ErrorCode.CANCELED: 409,
    ErrorCode.UNSUPPORTED_MEDIA: 415,
    ErrorCode.ANALYSIS_FAILED: 422,
    ErrorCode.GPU_BUSY: 409,
    ErrorCode.SYNC_UNREACHABLE: 422,
    ErrorCode.POLICY_VIOLATION: 422,
    ErrorCode.ARRANGEMENT_CONFLICT: 409,
    ErrorCode.GPU_BUDGET_EXCEEDED: 409,
    ErrorCode.NOT_AVAILABLE: 409,
    ErrorCode.MODEL_TASK_UNSUPPORTED: 422,
    ErrorCode.LORA_UNAVAILABLE: 503,
    ErrorCode.GPU_DEVICE_INVALID: 409,
    ErrorCode.FFMPEG_MISSING: 503,
    ErrorCode.OFFLINE_MODE: 409,
    ErrorCode.MODEL_INTEGRITY: 422,
}

DEFAULT_HINTS = {
    ErrorCode.INVALID_INPUT: "Check the request fields and try again.",
    ErrorCode.RIGHTS_REQUIRED: "Record a consent and have a reviewer approve it for this purpose and project.",
    ErrorCode.CONSENT_REVOKED: "The consent was revoked or has expired; a new reviewed consent is needed.",
    ErrorCode.MODEL_MISSING: "Install the model from the Engines page, then retry.",
    ErrorCode.MODEL_LICENSE_BLOCKED: "The model license does not allow this use; pick another model.",
    ErrorCode.UNSUPPORTED_TASK: "This engine cannot run that task; choose a supported task.",
    ErrorCode.GPU_INCOMPATIBLE: "This GPU is not supported by the selected engine or precision.",
    ErrorCode.INSUFFICIENT_VRAM: "Free GPU memory or choose a lighter model or shorter duration.",
    ErrorCode.DISK_FULL: "Free disk space on the data drive, then retry.",
    ErrorCode.ENGINE_TIMEOUT: "The engine did not answer in time; retry, or restart the engine.",
    ErrorCode.ENGINE_CRASH: "The engine stopped unexpectedly; check the engine log and retry.",
    ErrorCode.QC_FAILED: "The output failed its quality check; adjust inputs and retry.",
    ErrorCode.CANCELED: "The job was canceled.",
    ErrorCode.UNSUPPORTED_MEDIA: "Use a supported video file (checked by content, not by extension).",
    ErrorCode.ANALYSIS_FAILED: "The analysis step failed; retry, or try another file or fewer options.",
    ErrorCode.GPU_BUSY: "Another GPU job is running; wait for it to finish, then retry.",
    ErrorCode.SYNC_UNREACHABLE: "The cue cannot reach its hit points within the stretch budget; regenerate it at a closer tempo.",
    ErrorCode.POLICY_VIOLATION: "The warp breaks the stretch/slew policy (scoring_config); nothing was rendered. Use a mode with a wider limit or fewer hit points, or regenerate at a closer tempo.",
    ErrorCode.ARRANGEMENT_CONFLICT: "Unresolved mandatory hits or blocking preflight conflicts: correct the hits, apply an alternative, or export with accept_unresolved (audited).",
    ErrorCode.GPU_BUDGET_EXCEEDED: "The arrangement's GPU budget (calls / wall time) is used up; tighten the request, correct fewer hits, or re-run later.",
    ErrorCode.NOT_AVAILABLE: "The voice runtime or its approved model weights are not installed; see docs/VOICE_MODEL_APPROVAL_REQUEST.md. No audio was produced.",
    ErrorCode.MODEL_TASK_UNSUPPORTED: "Pick a model that supports this task (the message lists them), or a task the selected model supports. Nothing was generated.",
    ErrorCode.LORA_UNAVAILABLE: "The LoRA could not be loaded or unloaded on ACE-Step; restart the engine from the Models page and retry. Nothing was generated with the LoRA.",
    ErrorCode.GPU_DEVICE_INVALID: "Set the engine's device to a GPU index or GPU-<uuid> that nvidia-smi lists (or clear the setting), then restart the engine.",
    ErrorCode.FFMPEG_MISSING: "Install ffmpeg, put its bin folder on PATH or set FFMPEG_BIN_DIR, then retry. WAV needs no ffmpeg.",
    ErrorCode.OFFLINE_MODE: "Offline mode blocks network access. Turn it off in Settings if you want this download or login.",
    ErrorCode.MODEL_INTEGRITY: "A downloaded model file failed its size or sha256 check and was discarded; nothing was installed. Retry, or roll back to the previous version.",
}

# --- redaction -------------------------------------------------------------------------------------------------
REDACTED = "[REDACTED]"
_SENSITIVE_KEYS = re.compile(
    r"(lyric|token|secret|password|passwd|authorization|api[_-]?key|audio_path|ref_path|file_path|"
    r"(^|_)path$|(^|_)paths$|recording|cookie|vlm_summary|transcript|(^|_)prompt$)", re.I)
_LYRIC_KEYS = re.compile(r"lyric", re.I)
_PATTERNS = [
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}"), r"\1 [REDACTED-TOKEN]"),
    (re.compile(r"\b(hf_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|xox[a-z]-[A-Za-z0-9-]{8,})"),
     "[REDACTED-TOKEN]"),
    (re.compile(r"(?i)\b(token|api[_-]?key|secret|password)\s*[=:]\s*\S+"), r"\1=[REDACTED-TOKEN]"),
    (re.compile(r"\b[A-Za-z]:[\\/][^\s\"'<>|]*"), "[REDACTED-PATH]"),
    (re.compile(r"\\\\[^\s\"'<>|\\]+\\[^\s\"'<>|]*"), "[REDACTED-PATH]"),
    (re.compile(r"(?<![\w.:])/(?:home|Users|root|mnt|var|tmp|etc|opt|data|media)/[^\s\"'<>|]*"), "[REDACTED-PATH]"),
]


def redact_text(text: str) -> str:
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


def redact(value: Any, _key: str = "") -> Any:
    """Return a copy of value with paths, lyrics and tokens removed (dict keys decide, strings are pattern-scrubbed)."""
    if _key and _SENSITIVE_KEYS.search(_key):
        if _LYRIC_KEYS.search(_key):
            return "[REDACTED-LYRICS]"
        return REDACTED
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, _key) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


class RedactingFilter(logging.Filter):
    """Attach to a logger/handler to scrub paths and tokens from messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_text(record.getMessage())
            record.args = ()
        except Exception:
            pass
        return True


class L23Error(Exception):
    """An error with a stable code, a user message and an actionable hint. Messages are redacted on creation."""

    def __init__(self, code: ErrorCode, message: str = "", hint: str | None = None, status: int | None = None):
        self.code = ErrorCode(code)
        self.message = redact_text(message or self.code.value)
        self.hint = redact_text(hint if hint is not None else DEFAULT_HINTS[self.code])
        self.status = status or HTTP_STATUS[self.code]
        super().__init__(f"{self.code.value}: {self.message}")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION,
                "error": {"code": self.code.value, "message": self.message, "hint": self.hint}}


def install_error_handlers(app) -> None:
    """Register the L23Error handler, and map request-validation errors under /api/l23 to INVALID_INPUT."""
    from fastapi.exception_handlers import request_validation_exception_handler
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    async def _l23(request, exc: L23Error):
        return JSONResponse(exc.to_dict(), status_code=exc.status)

    async def _validation(request, exc: RequestValidationError):
        if request.url.path.startswith("/api/l23"):
            fields = ", ".join(".".join(str(p) for p in e.get("loc", ())[1:]) or "body" for e in exc.errors())
            err = L23Error(ErrorCode.INVALID_INPUT, f"invalid fields: {fields}")
            return JSONResponse(err.to_dict(), status_code=err.status)
        return await request_validation_exception_handler(request, exc)

    app.add_exception_handler(L23Error, _l23)
    app.add_exception_handler(RequestValidationError, _validation)
