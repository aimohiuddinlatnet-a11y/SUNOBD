"""Output hygiene: nothing private leaves the MCP server (paths, tokens, lyrics bodies, sample paths)."""
from __future__ import annotations

import re
from typing import Any

PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\s\"'<>|]*|\\\\[^\s\"'<>|]+|(?<![\w.:])/(?:home|Users|Volumes|mnt|tmp|var|opt|etc|root|data)/[^\s\"'<>|]*)")
TOKEN_RE = re.compile(r"(?i)(bearer\s+[A-Za-z0-9._~+/=-]{8,}|hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}|x-l23-token\s*[:=]\s*\S+)")
SECRET_KEY_RE = re.compile(r"(?i)(token|secret|password|authorization|api[_-]?key|credential)")
PATH_KEY_RE = re.compile(r"(?i)(path|dir|folder|sample|ref_audio|reference_audio|filename|file_name|cwd|home)")
LYRIC_KEYS = {"lyrics", "lyric", "caption_lyrics"}
MAX_STR = 300
LYRIC_PREVIEW = 120
MAX_ITEMS = 25
MAX_DEPTH = 5


def clean_text(s: str, limit: int = MAX_STR) -> str:
    s = TOKEN_RE.sub("[redacted]", s)
    s = PATH_RE.sub("[path]", s)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def preview(s: Any, limit: int = LYRIC_PREVIEW) -> str:
    return clean_text(str(s or "").replace("\n", " / "), limit)


def redact(obj: Any, _depth: int = 0) -> Any:
    """Recursively redact: secret-keyed and path-keyed values dropped, lyrics cut to a preview,
    path/token patterns scrubbed from strings, long lists/strings truncated."""
    if _depth > MAX_DEPTH:
        return "[truncated]"
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= MAX_ITEMS * 2:
                out["_truncated_keys"] = len(obj) - i
                break
            ks = str(k)
            if SECRET_KEY_RE.search(ks) or PATH_KEY_RE.search(ks):
                out[ks] = "[redacted]"
            elif ks.lower() in LYRIC_KEYS and isinstance(v, str):
                out[ks + "_preview"] = preview(v)
            else:
                out[ks] = redact(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        items = [redact(v, _depth + 1) for v in list(obj)[:MAX_ITEMS]]
        if len(obj) > MAX_ITEMS:
            items.append(f"[+{len(obj) - MAX_ITEMS} more]")
        return items
    if isinstance(obj, str):
        return clean_text(obj)
    return obj
