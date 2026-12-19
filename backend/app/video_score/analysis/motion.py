"""WP-03 motion, brightness/contrast/colour statistics, camera-motion heuristic and scene thumbnails (OpenCV, CPU).

One sequential decode pass over the clip (frames downscaled to ``width`` = 320 px):

* per frame: mean luma (0..1), luma contrast (std, 0..1), colour energy (mean HSV saturation, 0..1), duplicate flag;
* optical flow: Farneback between adjacent frames, sampled at most ``flow_hz`` (default 2) pairs per second.
  Magnitude is expressed in image widths per second (``|flow| * fps / width``) so it is resolution independent;
* thumbnails: the frame at the scene midpoint, JPEG, at most 320x180, named ``scene_{idx:04d}.jpg`` inside the given
  output directory only (the directory is created; nothing is written elsewhere). ``thumbs.json`` in that directory
  records, per file, the exact frame index and the SHA-256 of the raw BGR pixels the JPEG was made from.

Normalised motion (0..1): ``m / (m + MOTION_REF)`` with ``MOTION_REF = 0.15`` image widths per second (a clear pan).
Camera-motion class is a HEURISTIC on global flow statistics, labelled ``camera_motion_heuristic``:
static (low magnitude), pan (consistent global translation), zoom (consistent radial divergence), shake (high
magnitude with inconsistent direction), other. It is not a trained classifier and says nothing about content.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

from ..media import MediaError, confine
from .scenes import SceneResult, iter_frames

MOTION_REF = 0.15            # image widths / s that maps to 0.5 normalised motion
STATIC_MAG = 0.02            # below this mean flow magnitude (widths/s) the camera is "static"
THUMB_MAX_W, THUMB_MAX_H = 640, 640   # frames are decoded at 320 px width, so thumbs are 320 px wide (portrait: taller)
THUMB_CANDIDATES = 5       # frames examined around the scene midpoint; the sharpest (Laplacian variance) is kept
SLOW_DUP_RANGE = (0.3, 0.7)  # duplicated-frame fraction typical of 2x slow motion (every frame shown twice)
SLOW_ALTERNATION = 0.7       # share of duplicates isolated between non-duplicates (static content gives long runs)


def norm_motion(m: float) -> float:
    m = max(0.0, float(m))
    return m / (m + MOTION_REF)


@dataclass
class SceneMotion:
    idx: int
    start_frame: int
    end_frame: int
    motion_mean: float = 0.0       # normalised 0..1
    motion_peak: float = 0.0       # normalised 0..1
    motion_raw_mean: float = 0.0   # image widths per second
    brightness_mean: float = 0.0   # 0..1
    brightness_delta: float = 0.0  # mean |frame-to-frame luma change| inside the scene, 0..1
    contrast_mean: float = 0.0
    colour_energy_mean: float = 0.0
    duplicate_frame_ratio: float = 0.0
    slow_motion_like: bool = False
    camera_motion: str = "static"  # static | pan | zoom | shake | other  (heuristic)
    camera_motion_heuristic: bool = True
    thumb_path: Optional[str] = None
    thumb_frame: Optional[int] = None      # decoded display-order index of the thumbnail frame (inside the scene)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MotionResult:
    fps: float
    width: int
    luma: list[float]                      # per frame 0..1
    contrast: list[float]
    colour: list[float]
    duplicate: list[bool]
    flow_t_frame: list[int]                # frame index (second frame of the pair) of each flow sample
    flow_mag: list[float]                  # widths/s
    flow_mean_vec: list[tuple[float, float]]
    flow_div: list[float]
    scenes: list[SceneMotion] = field(default_factory=list)


def classify_camera(mags: list[float], vecs: list[tuple[float, float]], divs: list[float], fps: float) -> str:
    """Heuristic camera-motion class from global flow statistics of one scene (see module docstring)."""
    if not mags:
        return "static"
    m = float(np.mean(mags))
    if m < STATIC_MAG:
        return "static"
    v = np.asarray(vecs, dtype=np.float64) * fps  # px/s-ish, direction only matters
    vm = np.linalg.norm(v, axis=1)
    consistency = float(np.linalg.norm(v.mean(0)) / max(1e-9, vm.mean())) if len(v) else 0.0
    d = np.asarray(divs, dtype=np.float64)
    zoom_c = abs(float(d.mean())) / max(1e-9, float(np.abs(d).mean())) if len(d) else 0.0
    zoom_strength = abs(float(d.mean())) * fps
    if len(v) >= 3 and consistency < 0.35 and m > 3 * STATIC_MAG and float(vm.mean()) >= 2.0 * zoom_strength:
        return "shake"
    if zoom_c > 0.7 and zoom_strength > 0.5 * STATIC_MAG and consistency < 0.7:
        return "zoom"
    if consistency >= 0.6:
        return "pan"
    return "other" if len(v) >= 1 else "static"


def analyze_motion(path, scenes: SceneResult, thumb_dir=None, *, width: int = 320, flow_hz: float = 2.0,
                   roots=None, cancel=None, progress=None) -> MotionResult:
    """Run the single motion pass and aggregate per scene. ``thumb_dir`` None skips thumbnails."""
    import cv2
    fps = scenes.fps
    ranges = scenes.scene_ranges()
    if thumb_dir is not None:
        tdir = Path(thumb_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        tdir = tdir.resolve()
    cand: dict[int, list[int]] = {}      # frame index -> scene idx that may use it as a thumbnail
    mid_of: dict[int, int] = {}
    for r in ranges:
        a0, b0 = r["start_frame"], max(r["start_frame"] + 1, r["end_frame"])
        mid = min(max(a0, (a0 + b0 - 1) // 2), b0 - 1)
        mid_of[r["idx"]] = mid
        span = max(1, b0 - a0)
        offs = {int(round(j * 0.1 * span)) for j in range(-(THUMB_CANDIDATES // 2), THUMB_CANDIDATES // 2 + 1)}
        for o in sorted(offs):
            cand.setdefault(min(max(a0, mid + o), b0 - 1), []).append(r["idx"])
    best: dict[int, tuple] = {}          # scene idx -> (sharpness, -distance to mid, frame index, frame)
    luma, contrast, colour, dup = [], [], [], []
    ft, fm, fv, fd = [], [], [], []
    thumbs: dict[int, str] = {}
    prev_gray = None
    stride = max(1, int(round(fps / max(0.1, flow_hz))))
    gx = gy = None
    total = max(1, scenes.frame_count)
    for i, f in iter_frames(path, width, roots=roots, cancel=cancel):
        if progress is not None and i % 25 == 0:
            progress(min(1.0, i / total))
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = gray.astype(np.float32) / 255.0
        luma.append(float(g.mean()))
        contrast.append(float(g.std()))
        colour.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean() / 255.0))
        dup.append(prev_gray is not None and float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean()) < 0.6)
        if i in cand and thumb_dir is not None:
            sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            for si in cand[i]:
                key = (round(sharp, 3), -abs(i - mid_of[si]))
                if si not in best or key > best[si][:2]:
                    best[si] = (key[0], key[1], i, f.copy())
        if prev_gray is not None and i % stride == 0:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 5, 21, 3, 5, 1.2, 0)
            h, w = gray.shape
            if gx is None:
                gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) - w / 2, np.arange(h, dtype=np.float32) - h / 2)
                gn = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
                rx, ry = gx / gn, gy / gn
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            ft.append(i)
            fm.append(float(mag.mean()) * fps / w)
            fv.append((float(flow[..., 0].mean()) / w, float(flow[..., 1].mean()) / w))
            fd.append(float((flow[..., 0] * rx + flow[..., 1] * ry).mean()) / w)
        prev_gray = gray
    n = len(luma)
    if n == 0:
        raise MediaError("CORRUPT", "no video frames could be decoded")
    thumb_frames: dict[int, int] = {}
    if thumb_dir is not None:
        import hashlib
        import json
        meta = {}
        for si in sorted(best):
            _, _, fi, fr = best[si]
            thumbs[si] = _write_thumb(fr, tdir, si)
            thumb_frames[si] = fi
            meta[Path(thumbs[si]).name] = {"scene_idx": si, "frame": fi, "width": int(fr.shape[1]), "height": int(fr.shape[0]),
                                           "pixel_sha256": hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest()}
        (tdir / "thumbs.json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    res = MotionResult(fps, width, luma, contrast, colour, dup, ft, fm, fv, fd)
    ftarr = np.asarray(ft, dtype=np.int64)
    for r in ranges:
        a, b = r["start_frame"], min(r["end_frame"], n)
        if b <= a:
            b = min(n, a + 1)
        sel = [j for j in range(len(ft)) if a <= ft[j] < b] if len(ft) else []
        mags = [fm[j] for j in sel]
        lseg = luma[a:b]
        dl = np.abs(np.diff(lseg)) if len(lseg) > 1 else np.zeros(1)
        dups = float(np.mean(dup[a:b])) if b > a else 0.0
        sm = SceneMotion(
            idx=r["idx"], start_frame=a, end_frame=r["end_frame"],
            motion_mean=round(float(np.mean([norm_motion(x) for x in mags])) if mags else 0.0, 5),
            motion_peak=round(norm_motion(max(mags)) if mags else 0.0, 5),
            motion_raw_mean=round(float(np.mean(mags)) if mags else 0.0, 5),
            brightness_mean=round(float(np.mean(lseg)), 5), brightness_delta=round(float(dl.mean()), 6),
            contrast_mean=round(float(np.mean(contrast[a:b])), 5), colour_energy_mean=round(float(np.mean(colour[a:b])), 5),
            duplicate_frame_ratio=round(dups, 4), slow_motion_like=_slow_like(dup[a:b]),
            camera_motion=classify_camera(mags, [fv[j] for j in sel], [fd[j] for j in sel], fps),
            thumb_path=thumbs.get(r["idx"]), thumb_frame=thumb_frames.get(r["idx"]))
        res.scenes.append(sm)
    return res


def _slow_like(d: list[bool]) -> bool:
    """Heuristic: frames duplicated in an alternating pattern (2x slow motion), not long runs of static picture."""
    if len(d) < 6:
        return False
    ratio = sum(d) / len(d)
    if not SLOW_DUP_RANGE[0] <= ratio <= SLOW_DUP_RANGE[1]:
        return False
    iso = sum(1 for i in range(1, len(d) - 1) if d[i] and not d[i - 1] and not d[i + 1])
    return iso / max(1, sum(d)) >= SLOW_ALTERNATION


def _write_thumb(frame: np.ndarray, out_dir: Path, scene_idx: int) -> str:
    """Write ``scene_{idx:04d}.jpg`` (<=320x180, aspect kept) strictly inside ``out_dir``."""
    import cv2
    h, w = frame.shape[:2]
    s = min(THUMB_MAX_W / w, THUMB_MAX_H / h, 1.0)
    if s < 1.0:
        frame = cv2.resize(frame, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    name = f"scene_{int(scene_idx):04d}.jpg"
    dest = (out_dir / name).resolve()
    if dest.parent != out_dir.resolve():  # defence in depth: the name is generated, never user supplied
        raise MediaError("UNSAFE_PATH", "thumbnail path escaped the output directory")
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise MediaError("ANALYSIS_FAILED", "thumbnail could not be encoded")
    dest.write_bytes(buf.tobytes())
    return str(dest)
