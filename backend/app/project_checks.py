"""Validation of an editor project before it is stored (LIB-003, audit D-C10): the shape is the frontend's, so only the
parts that would break loading or the database are checked: name, JSON-ness, size, depth and the top-level containers."""
from __future__ import annotations

import json
from typing import Any

MAX_NAME = 200
MAX_BYTES = 25 * 1024 * 1024
MAX_DEPTH = 40


class ProjectInvalid(ValueError):
    pass


def _depth(obj: Any, d: int = 0) -> int:
    if d > MAX_DEPTH:
        return d
    if isinstance(obj, dict):
        return max([_depth(v, d + 1) for v in obj.values()] or [d])
    if isinstance(obj, list):
        return max([_depth(v, d + 1) for v in obj] or [d])
    return d


def validate_project(name: Any, data: Any) -> tuple[str, dict]:
    if name is None:
        name = "Untitled project"
    if not isinstance(name, str) or not name.strip():
        raise ProjectInvalid("the project needs a name")
    name = " ".join(name.split())
    if len(name) > MAX_NAME:
        raise ProjectInvalid(f"the project name is longer than {MAX_NAME} characters")
    if not isinstance(data, dict):
        raise ProjectInvalid("the project data must be an object")
    try:
        text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProjectInvalid(f"the project data is not valid JSON ({exc})") from exc
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ProjectInvalid(f"the project is larger than {MAX_BYTES // (1024 * 1024)} MB")
    if _depth(data) > MAX_DEPTH:
        raise ProjectInvalid("the project data is nested too deeply")
    lanes = data.get("lanes")
    if "lanes" in data and not isinstance(lanes, list):
        raise ProjectInvalid("lanes must be a list")
    for i, lane in enumerate(lanes or []):
        if not isinstance(lane, dict):
            raise ProjectInvalid(f"lane {i + 1} is not an object")
        if "clips" in lane and not isinstance(lane["clips"], list):
            raise ProjectInvalid(f"lane {i + 1}: clips must be a list")
        for j, clip in enumerate(lane.get("clips") or []):
            if not isinstance(clip, dict):
                raise ProjectInvalid(f"lane {i + 1}, clip {j + 1} is not an object")
    bpm = data.get("bpm")
    if bpm is not None and (isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 1 <= bpm <= 999):
        raise ProjectInvalid("bpm must be a number from 1 to 999")
    return name, data
