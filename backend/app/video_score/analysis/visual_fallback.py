"""OpenCV-only fallback: mood/energy from brightness, colour and motion statistics. No model, no GPU."""
from __future__ import annotations

from typing import Any

from app.l23.errors import ErrorCode, L23Error
from app.video_score.analysis.vlm import SCENE_ID_RE, validate_scene

SOURCE = "opencv-heuristic"


def _stats(paths: list[str]) -> tuple[float, float, float, float]:
    import cv2
    import numpy as np
    prev, bright, sat, warm, motion = None, [], [], [], []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (160, 90))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        bright.append(float(hsv[..., 2].mean()) / 255.0)
        sat.append(float(hsv[..., 1].mean()) / 255.0)
        warm.append(float((img[..., 2].astype(float) - img[..., 0].astype(float)).mean()) / 255.0)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            motion.append(float(np.abs(g - prev).mean()) / 255.0)
        prev = g
    if not bright:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "no readable frames")
    m = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
    return m(bright), m(sat), m(warm), m(motion)


def analyze_scene(scene_id: str, frames: list[str]) -> dict:
    if not SCENE_ID_RE.match(str(scene_id)):
        raise L23Error(ErrorCode.INVALID_INPUT, "invalid scene_id")
    b, s, w, mo = _stats([str(f) for f in frames])
    energy = min(1.0, 0.6 * min(1.0, mo * 8) + 0.25 * s + 0.15 * b)
    tension = min(1.0, 0.5 * (1 - b) + 0.3 * min(1.0, mo * 8) + 0.2 * s)
    moods: list[str] = []
    if b < 0.25:
        moods.append("dark")
    if mo > 0.12:
        moods.append("energetic")
    elif mo < 0.02:
        moods.append("calm")
    if w > 0.08:
        moods.append("warm")
    if tension > 0.6:
        moods.append("tense")
    if not moods:
        moods.append("calm")
    obj = {"summary": "Estimated from brightness, colour and motion statistics only.", "mood": moods,
           "energy": energy, "tension": tension, "shot_type": "other", "has_people": False}
    out = validate_scene(str(scene_id), obj, SOURCE)
    out["stub"] = False
    return out


def analyze_scenes(scenes: list[dict]) -> dict[str, Any]:
    res = [analyze_scene(s["scene_id"], s["frames"]) for s in scenes]
    return {"stub": False, "source": SOURCE, "scenes": res, "rejected": []}
