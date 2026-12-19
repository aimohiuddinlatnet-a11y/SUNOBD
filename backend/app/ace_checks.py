"""Checks on ACE-Step jobs that the engine would otherwise accept silently (audit D-003, D-004).

* Task support (D-003): a DiT runs only the task types it was trained for. turbo does not do lego / extract / complete;
  sent anyway it returned cover-like audio with no label. The table is the one measured on the RTX 5090 (qa/audit/
  D_defects.md, model_inventory). A model that is not in the table is not checked here.
* Vocal language (D-004): describe mode ignored the requested vocal language (an English request gave Mandarin). The
  language is now written into the describe request, and each take's lyrics are checked against the script of the
  requested language. A mismatch is recorded on the take (params.language_check and params.warnings), never hidden.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any, Optional

from .l23.errors import ErrorCode, L23Error

BASIC_TASKS = frozenset({"text2music", "repaint", "cover", "cover-nofsq"})
TASKS_BY_MODEL: dict[str, frozenset] = {
    "acestep-v15-turbo": BASIC_TASKS,
    "acestep-v15-xl-sft": BASIC_TASKS | {"extract", "lego", "complete"},
    # base DiT (installed + hash-verified 2026-12-18): extract / lego / complete ran on the RTX 5090 through the app
    # (qa/evidence/5090/audit/batchV_acebase/, audit batch V U15)
    "acestep-v15-base": BASIC_TASKS | {"extract", "lego", "complete"},
}


def models_for_task(task: str) -> list[str]:
    return [m for m, tasks in TASKS_BY_MODEL.items() if task in tasks]


def require_task(task: Optional[str], model: Optional[str]) -> None:
    """Raises MODEL_TASK_UNSUPPORTED (naming the models that do support the task) when `model` cannot run `task`."""
    task = (task.strip() if isinstance(task, str) else "") or "text2music"
    if not isinstance(model, str) or model not in TASKS_BY_MODEL or task in TASKS_BY_MODEL[model]:
        return
    supported = models_for_task(task)
    named = ", ".join(supported) if supported else "none of the models this app knows"
    raise L23Error(ErrorCode.MODEL_TASK_UNSUPPORTED,
                   f"task '{task}' is not supported by {model}; supported by: {named}")


LANGUAGE_NAMES = {
    "en": "English", "bn": "Bangla (Bengali)", "zh": "Mandarin Chinese", "ja": "Japanese", "ko": "Korean",
    "hi": "Hindi", "ru": "Russian", "uk": "Ukrainian", "ar": "Arabic", "th": "Thai", "es": "Spanish",
    "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
}
_LATIN_LANGS = ("en", "es", "fr", "de", "it", "pt", "nl", "sv", "pl", "tr", "id", "vi", "ro", "cs", "da", "fi", "no")
SCRIPTS_BY_LANG: dict[str, frozenset] = {
    "bn": frozenset({"BENGALI"}), "hi": frozenset({"DEVANAGARI"}), "zh": frozenset({"CJK"}),
    "ja": frozenset({"CJK", "HIRAGANA", "KATAKANA"}), "ko": frozenset({"HANGUL"}),
    "ru": frozenset({"CYRILLIC"}), "uk": frozenset({"CYRILLIC"}), "ar": frozenset({"ARABIC"}),
    "th": frozenset({"THAI"}),
    **{lang: frozenset({"LATIN"}) for lang in _LATIN_LANGS},
}
MIN_LETTERS = 20      # fewer letters than this (instrumental, a title only) are not judged
MATCH_SHARE = 0.6     # share of letters in the requested language's script


def _lang(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    lang = value.strip().lower().replace("_", "-").split("-", 1)[0]
    return "" if lang in ("", "auto", "unknown", "none") else lang


def _script(ch: str) -> Optional[str]:
    if not ch.isalpha():
        return None
    head = unicodedata.name(ch, "").split(" ", 1)[0]
    return head or None


def language_check(lyrics: str, language: Any) -> Optional[dict]:
    """None when no language was requested. Otherwise {requested, checked, letters, dominant_script, match}: `checked`
    is False when there are too few letters to judge."""
    lang = _lang(language)
    if not lang or not isinstance(lyrics, str) or not lyrics.strip():
        return None
    counts = Counter(s for s in (_script(c) for c in lyrics) if s)
    total = sum(counts.values())
    expected = SCRIPTS_BY_LANG.get(lang)
    if expected is None or total < MIN_LETTERS:
        return {"requested": lang, "checked": False, "letters": total, "match": None}
    share = sum(counts[s] for s in expected) / total
    return {"requested": lang, "checked": True, "letters": total, "match": share >= MATCH_SHARE,
            "expected_share": round(share, 3), "dominant_script": counts.most_common(1)[0][0]}


def describe_language_hint(request: dict) -> dict:
    """The describe request with the requested vocal language written into its query (the engine's describe path
    ignored the vocal_language field). Returns the request unchanged when there is nothing to add."""
    lang = _lang(request.get("vocal_language"))
    query = request.get("sample_query")
    if not lang or not isinstance(query, str) or not query.strip():
        return request
    name = LANGUAGE_NAMES.get(lang, lang)
    if name.lower() in query.lower():
        return request
    return {**request, "sample_query": f"{query.rstrip()}\nThe vocals are in {name}."}


def take_warnings(check: Optional[dict]) -> list[str]:
    if check and check.get("checked") and check.get("match") is False:
        name = LANGUAGE_NAMES.get(check["requested"], check["requested"])
        return [f"vocal_language_mismatch: {name} was requested but the lyrics are mostly in "
                f"{check['dominant_script'].lower()} script"]
    return []


# ---------------------------------------------------------------- GEN-007: "what to avoid"
NO_INPUT = "NO USER INPUT"  # ACE-Step's own "nothing" for lm_negative_prompt


def exclusion_guidance(request: dict) -> Optional[dict]:
    """Where a 'what to avoid' text goes in an ACE-Step job, and how far it can be relied on. None when the request has none.

    The only ACE-Step control is `lm_negative_prompt`, an input of the 5Hz language model's guidance: it acts only when the
    LM writes the audio codes (`thinking`) with an LM guidance scale above 1. The DiT itself has no negative prompt (a
    `negative_prompt` field is Stable Audio's and is ignored here). Even when it acts it is soft guidance: measured on the
    RTX 5090 an excluded 'drums' stayed audible in 2 of 3 takes (qa/evidence/5090/audit/batchU_gen/stem_ratios.json), so the
    take is flagged, never promised as excluded."""
    text = request.get("lm_negative_prompt")
    text = text.strip() if isinstance(text, str) else ""
    if text == NO_INPUT:
        text = ""
    other = request.get("negative_prompt")
    other = other.strip() if isinstance(other, str) else ""
    if not text and not other:
        return None
    thinking = request.get("thinking") is True
    cfg = request.get("lm_cfg_scale")
    cfg = 2.5 if cfg is None else cfg
    cfg_ok = isinstance(cfg, (int, float)) and not isinstance(cfg, bool) and cfg > 1.0
    mapped = bool(text)
    acts = bool(mapped and thinking and cfg_ok)
    if acts:
        status, why = "soft_guidance", "sent as lm_negative_prompt; it steers the language model's plan and does not guarantee absence"
    elif mapped and not thinking:
        status, why = "not_applied", "lm_negative_prompt only acts when thinking (the language model writes the codes) is on; it is off, so nothing was excluded"
    elif mapped:
        status, why = "not_applied", "lm_negative_prompt needs an LM guidance scale above 1; it is not, so nothing was excluded"
    else:
        status, why = "not_mapped", "a negative_prompt is not an ACE-Step control (only lm_negative_prompt is); it was ignored by the engine"
    return {"text": text or other, "engine_param": "lm_negative_prompt" if mapped else None, "status": status, "acts": acts,
            "guarantee": False, "thinking": thinking, "lm_cfg_scale": cfg if mapped else None, "note": why}


def exclusion_warnings(g: Optional[dict]) -> list[str]:
    if not g:
        return []
    if g["status"] == "soft_guidance":
        return [f"exclusion_soft_guidance: '{g['text'][:80]}' was sent as lm_negative_prompt; it is a hint, absence is not guaranteed"]
    return [f"exclusion_{g['status']}: '{g['text'][:80]}' - {g['note']}"]
