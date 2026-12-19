"""Optional LLM assist for the cue-sheet draft (VID-034): the app's own local prompt assistant (app/assistant.py, an Apache-2.0
Qwen model run by external/prompt-assistant), reached over loopback only.

Contract (cuesheet._apply_llm validates everything again): the callable gets {"mode", "cues": [...]} and returns a list of
{"idx", "title"?, "prompt_hint"?}. Any failure inside it makes the draft fall back to the deterministic one and the report says
"fallback_deterministic" (never silent). A request that cannot even start (assistant or model not installed, GPU busy) is refused
with a typed error instead of quietly drafting without the LLM. What is sent: the cue roles, times, intensities and the user's
brief; never audio, video frames, paths or file names.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable

from .. import assistant
from ..l23.errors import ErrorCode, L23Error

REQUEST_TIMEOUT_S = 300.0


async def ensure_ready() -> None:
    """Start the assistant (needs its environment and the chosen model on disk) or raise a typed error."""
    try:
        await assistant.server.ensure_running()
    except FileNotFoundError as exc:
        raise L23Error(ErrorCode.MODEL_MISSING, str(exc), status=409,
                       hint="Install the prompt assistant model from the Models page (user-triggered download), or send use_llm=false.") from exc
    except assistant.GpuBusy as exc:
        raise L23Error(ErrorCode.GPU_BUSY, str(exc), status=409, hint="Wait for the running take or set the assistant to the CPU.") from exc
    except Exception as exc:  # noqa: BLE001 - surfaced as a typed error, never a silent deterministic draft
        raise L23Error(ErrorCode.ENGINE_CRASH, f"the prompt assistant did not start: {exc}", status=503) from exc


def make_llm(brief: str, info: dict[str, Any], seed: int = 7) -> Callable[[dict], list]:
    """The callable for draft_cuesheet(llm=...). `info` is filled with the model, device, token count and time of the reply."""

    def llm(ctx: dict) -> list:
        cues = [{"idx": c["idx"], "role": c["role"], "start_s": round(c["start_us"] / 1e6, 2), "end_s": round(c["end_us"] / 1e6, 2),
                 "intensity": round((c["intensity"][0] + c["intensity"][1]) / 2, 2)} for c in ctx["cues"]]
        idea = json.dumps({"mode": ctx["mode"], "brief": (brief or "")[:300], "cues": cues}, ensure_ascii=False)
        body = json.dumps({"task": "cue-sheet", "idea": idea, "seed": seed}).encode("utf-8")
        req = urllib.request.Request(f"{assistant.BASE_URL}/v1/write", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:  # loopback assistant only (egress guard allows it)
            res = json.load(r)
        info.update({"model": res.get("model"), "device": res.get("device"), "tokens": res.get("tokens"), "took_ms": res.get("took_ms")})
        assistant.server.touch()
        return res["fields"]["cues"]

    return llm
