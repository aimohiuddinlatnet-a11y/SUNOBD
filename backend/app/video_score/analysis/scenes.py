"""WP-03 scene boundary detection (PySceneDetect detectors + a windowed dissolve detector).

Pipeline (one sequential decode pass, frames downscaled to ``analysis_width``, no GPU):

1. Hard cuts: ``scenedetect.ContentDetector`` (HSV frame-to-frame delta, default threshold 27.0) or, optionally,
   ``AdaptiveDetector``. Detector frame numbers are the first frame of the new scene.
2. Fades (through black): ``scenedetect.ThresholdDetector`` (mean luma below ``fade_threshold``, default 12 of 255);
   the reported boundary is the dark-dip centre frame. Content-detector hits within ``fade_zone_s`` of a fade centre
   are fade side effects and are dropped.
3. Dissolves: a windowed difference ``mean|HSV[i+K] - HSV[i-K]|`` with ``K = round(dissolve_window_s * fps / 2)``
   (default 0.4 s window). A local maximum above ``dissolve_threshold`` (default 35) whose whole window contains no
   hard cut or fade is a dissolve centre. This is a custom detector (the stock detectors only look at adjacent
   frames and do not see slow transitions); it uses the same HSV metric as ContentDetector.
4. Boundaries closer than ``min_scene_len_frames`` (default 3) to a stronger kept one are merged away.

Times come from the presentation timestamps of the video packets (``ffprobe``), so variable frame rate clips keep
correct seconds; frame indices are display-order indices. Times are relative to the first presentation timestamp.
Detection is deterministic: no randomness, fixed single-thread-independent arithmetic on decoded pixels.

Classifications are heuristics on pixels: ``cut | fade | dissolve``. A hard cut to or from a black frame looks like a
fade; a dissolve between near-identical shots is missed. Confidence is a monotone score in 0..1, not a probability.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from .. import media
from app.l23.errors import ErrorCode, L23Error

from ..media import MediaError, confine, ffprobe_json
from .probe import MediaProbe, probe_media

MAX_FRAMES = 2_000_000  # safety cap on decoded frames (about 18 h at 30 fps)
CANCEL_EVERY = 4        # frames between cancel polls (a poll is one Event.is_set(); decode of 4 frames is milliseconds)


def check_cancel(cancel) -> None:
    """Raise ``L23Error(CANCELED)`` when ``cancel`` (a ``threading.Event`` or a zero-argument callable) is set.

    Long decode loops call this every few frames so a cancel request ends the analysis within a fraction of a second
    instead of waiting for the next stage boundary (VID-008)."""
    if cancel is None:
        return
    hit = cancel.is_set() if hasattr(cancel, "is_set") else bool(cancel())
    if hit:
        raise L23Error(ErrorCode.CANCELED, "analysis was cancelled")


@dataclass(frozen=True)
class SceneConfig:
    """Documented defaults. All thresholds are on 0..255 pixel scales after downscaling to ``analysis_width``."""
    cut_detector: str = "content"       # "content" (default) or "adaptive"
    cut_threshold: float = 27.0         # ContentDetector threshold (mean HSV delta); Adaptive uses adaptive_threshold
    adaptive_threshold: float = 3.0     # AdaptiveDetector ratio threshold (only for cut_detector="adaptive")
    adaptive_min_content: float = 15.0  # AdaptiveDetector min_content_val
    fade_threshold: float = 12.0        # ThresholdDetector: mean luma (0..255) under which a frame counts as dark
    fade_zone_s: float = 0.4            # content hits this close to a fade centre are dropped as fade artefacts
    dissolve_window_s: float = 0.4      # span of the windowed difference used for dissolves
    dissolve_threshold: float = 35.0    # windowed HSV delta needed for a dissolve centre
    cut_peak_ratio: float = 2.0         # a cut must exceed its immediate neighbours' delta by this factor (rejects
                                        # the noisy tail of a dissolve and flicker); 0 disables
    cut_local_ratio: float = 1.5        # ... and exceed the median delta of the surrounding second by this factor
    min_scene_len_frames: int = 3       # boundaries closer than this to a stronger one are merged away
    analysis_width: int = 320           # downscale width for detection (aspect kept)
    detect_dissolves: bool = True
    detect_fades: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Boundary:
    frame: int          # display-order index of the first frame of the new scene (centre frame for fade/dissolve)
    time_s: float       # presentation time of that frame, seconds from the first frame
    type: str           # cut | fade | dissolve
    confidence: float   # 0..1 monotone score
    score: float        # raw detector score
    heuristic: bool = True
    start_frame: Optional[int] = None   # fades only: first frame of the ramp to black (None for cuts/dissolves)
    end_frame: Optional[int] = None     # fades only: last frame of the ramp back from black

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SceneResult:
    fps: float
    frame_count: int
    pts_s: list[float]
    boundaries: list[Boundary]
    config: SceneConfig
    step_scores: list[float] = field(default_factory=list)   # per-frame HSV delta to the previous frame
    luma: list[float] = field(default_factory=list)          # per-frame mean luma 0..255

    @property
    def duration_s(self) -> float:
        if not self.pts_s:
            return 0.0
        last_dur = (self.pts_s[-1] - self.pts_s[-2]) if len(self.pts_s) > 1 else 1.0 / self.fps
        return float(self.pts_s[-1] + last_dur)

    def scene_ranges(self) -> list[dict]:
        """Scene list ``[{idx,start_frame,end_frame(exclusive),start_s,end_s,boundary_type,boundary_conf}]``."""
        starts = [(0, 0.0, "start", 1.0)] + [(b.frame, b.time_s, b.type, b.confidence) for b in self.boundaries]
        out = []
        for i, (f, t, bt, bc) in enumerate(starts):
            if i + 1 < len(starts):
                ef, et = starts[i + 1][0], starts[i + 1][1]
            else:
                ef, et = self.frame_count, self.duration_s
            out.append({"idx": i, "start_frame": f, "end_frame": ef, "start_s": t, "end_s": et,
                        "boundary_type": bt, "boundary_conf": bc})
        return out


# ----------------------------------------------------------------------------- timestamps + decoding

def video_pts(path, probe: Optional[MediaProbe] = None, roots=None) -> list[float]:
    """Presentation timestamps (seconds, display order, relative to the first) from packet pts."""
    p = confine(path, roots=roots)
    data = ffprobe_json(p, ["-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time", "-of", "json"],
                        timeout=120, max_stdout=64 * 1024 * 1024)
    vals = []
    for k in data.get("packets") or []:
        x = k.get("pts_time", k.get("dts_time"))
        if x in (None, "N/A"):
            continue
        try:
            vals.append(float(x))
        except ValueError:
            continue
    vals.sort()
    if not vals:
        raise MediaError("CORRUPT", "video stream has no decodable packets")
    t0 = vals[0]
    return [v - t0 for v in vals]


def iter_frames(path, width: int = 320, roots=None, cancel=None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(index, BGR uint8 frame downscaled to ``width``)`` in display order (rotation applied by the decoder)."""
    import cv2
    p = confine(path, roots=roots)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise MediaError("CORRUPT", "video could not be opened for analysis")
    try:
        i = 0
        while i < MAX_FRAMES:
            if i % CANCEL_EVERY == 0:
                check_cancel(cancel)
            ok, f = cap.read()
            if not ok or f is None:
                break
            h, w = f.shape[:2]
            if w != width:
                f = cv2.resize(f, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
            yield i, f
            i += 1
    finally:
        cap.release()


def fit_pts(pts: list[float], n: int, fps: float) -> list[float]:
    """Make the pts list exactly ``n`` long (decoder and packet counts can differ by a frame or two)."""
    if len(pts) == n:
        return pts
    if len(pts) > n:
        return pts[:n]
    step = 1.0 / fps if fps > 0 else 0.04
    out = list(pts)
    last = out[-1] if out else -step
    while len(out) < n:
        last += step
        out.append(last)
    return out


# ----------------------------------------------------------------------------- detection

def _hsv_f32(frame: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)


def detect_scenes(path, probe: Optional[MediaProbe] = None, config: Optional[SceneConfig] = None,
                  roots=None, pts: Optional[list[float]] = None, cancel=None, progress=None) -> SceneResult:
    from scenedetect import AdaptiveDetector, ContentDetector, FrameTimecode, ThresholdDetector
    cfg = config or SceneConfig()
    pr = probe or probe_media(path, roots=roots)
    if not pr.has_video:
        raise MediaError("NO_VIDEO", "media has no video stream")
    fps = float(pr.fps_nominal or pr.fps_avg or 25.0)
    if pts is None:
        pts = video_pts(path, pr, roots=roots)
    # nominal fps of a VFR clip is only a carrier for scenedetect; use the median pts delta for window sizes
    if len(pts) > 2:
        med = float(np.median(np.diff(pts)))
        if med > 0:
            fps_eff = 1.0 / med
        else:
            fps_eff = fps
    else:
        fps_eff = fps
    k = max(2, int(round(cfg.dissolve_window_s * fps_eff / 2.0)))
    zone = max(1, int(round(cfg.fade_zone_s * fps_eff)))

    if cfg.cut_detector == "adaptive":
        cut_det = AdaptiveDetector(adaptive_threshold=cfg.adaptive_threshold, min_scene_len=1,
                                   min_content_val=cfg.adaptive_min_content)
    else:
        cut_det = ContentDetector(threshold=cfg.cut_threshold, min_scene_len=1)
    fade_det = ThresholdDetector(threshold=cfg.fade_threshold, min_scene_len=1, fade_bias=0.0)

    cut_frames: list[int] = []
    fade_frames: list[int] = []
    luma: list[float] = []
    step: list[float] = []
    ring: dict[int, np.ndarray] = {}
    wdiff: dict[int, float] = {}
    prev_hsv = None
    n = 0
    total = max(1, len(pts))
    for i, f in iter_frames(path, cfg.analysis_width, roots=roots, cancel=cancel):
        n = i + 1
        if progress is not None and i % 25 == 0:
            progress(min(1.0, i / total))
        tc = FrameTimecode(i, fps)
        cut_frames += [int(x.frame_num) for x in cut_det.process_frame(tc, f)]
        if cfg.detect_fades:
            fade_frames += [int(x.frame_num) for x in fade_det.process_frame(tc, f)]
        hsv = _hsv_f32(f)
        luma.append(float(np.dot(f.reshape(-1, 3).mean(0), (0.114, 0.587, 0.299))))
        step.append(0.0 if prev_hsv is None else float(np.abs(hsv - prev_hsv).mean()))
        prev_hsv = hsv
        if cfg.detect_dissolves:
            ring[i] = hsv
            c = i - k
            if c >= k:
                wdiff[c] = float(np.abs(ring[i] - ring[c - k]).mean())
            ring.pop(i - 2 * k - 1, None)
    if n == 0:
        raise MediaError("CORRUPT", "no video frames could be decoded")
    pts = fit_pts(pts, n, fps_eff)

    # ---- events: (frame, type, score)
    events: list[Boundary] = []
    fade_set = sorted(set(fade_frames))
    for fr in fade_set:
        lo = max(0, fr - 2)
        dip = min(luma[lo:fr + 3])
        conf = float(np.clip(1.0 - dip / max(cfg.fade_threshold, 1e-6), 0.0, 1.0))
        fs, fe = _fade_extent(luma, fr, 2 * zone)
        events.append(Boundary(fr, pts[fr], "fade", round(0.5 + 0.5 * conf, 4), round(float(dip), 3), True, fs, fe))
    cut_set = sorted(set(cut_frames))
    kept_cuts = [c for c in cut_set if all(abs(c - f) > zone for f in fade_set)]
    # consecutive hits (flicker around one cut): keep the strongest, earliest on ties
    clusters: list[list[int]] = []
    for c in kept_cuts:
        if clusters and c - clusters[-1][-1] <= 1:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    cut_keep = []
    for cl in clusters:
        best = max(cl, key=lambda x: (step[x] if x < len(step) else 0.0, -x))
        sc = step[best]
        nb = [step[j] for j in (best - 1, best + 1) if 0 <= j < len(step)]
        win = step[max(0, best - zone - 2):best] + step[best + 1:best + zone + 3]
        if cfg.cut_peak_ratio > 0 and nb and sc < cfg.cut_peak_ratio * max(nb):
            continue
        if cfg.cut_local_ratio > 0 and win and sc < cfg.cut_local_ratio * float(np.median(win)):
            continue
        cut_keep.append(best)
    for c in cut_keep:
        sc = step[c] if c < len(step) else 0.0
        events.append(Boundary(c, pts[c], "cut", round(float(min(1.0, sc / (2.0 * cfg.cut_threshold))), 4),
                               round(sc, 3)))
    if cfg.detect_dissolves and wdiff:
        blocked = sorted(cut_keep + fade_set)
        peaks = []
        for c in sorted(wdiff):
            v = wdiff[c]
            if v < cfg.dissolve_threshold:
                continue
            if any(abs(c - b) <= k + 1 for b in blocked):
                continue
            # local maximum across the window (earliest wins plateaus)
            if any(wdiff.get(j, -1.0) > v for j in range(c - k, c + k + 1) if j != c):
                continue
            if any(wdiff.get(j, -1.0) == v for j in range(c - k, c)):
                continue
            peaks.append((c, v))
        # twin peaks of one transition (plateau shoulders) within one window merge to their score-weighted centre
        groups: list[list[tuple[int, float]]] = []
        for c, v in peaks:
            if groups and c - groups[-1][-1][0] <= 2 * k:
                groups[-1].append((c, v))
            else:
                groups.append([(c, v)])
        for g in groups:
            vmax = max(v for _, v in g)
            c = int(round(sum(c * v for c, v in g) / sum(v for _, v in g)))
            events.append(Boundary(c, pts[c], "dissolve",
                                   round(float(min(1.0, vmax / (2.0 * cfg.dissolve_threshold))), 4), round(vmax, 3)))
    events.sort(key=lambda b: (b.frame, b.type))
    events = _enforce_min_len(events, cfg.min_scene_len_frames)
    return SceneResult(fps_eff, n, pts, events, cfg, [round(s, 4) for s in step], [round(x, 3) for x in luma])


def _fade_extent(luma: list[float], c: int, max_run: int, eps: float = 0.5) -> tuple[int, int]:
    """First and last frame of the luma ramp around the dark-dip centre ``c``: walk outward while luma keeps rising."""
    n = len(luma)
    w0 = max(0, c - 2)
    lo = int(np.argmin(luma[w0:c + 3])) + w0           # darkest frame of the dip
    floor = luma[lo] + 1.0
    p0 = lo
    while p0 > 0 and luma[p0 - 1] <= floor:             # the dark plateau (black frames)
        p0 -= 1
    p1 = lo
    while p1 < n - 1 and luma[p1 + 1] <= floor:
        p1 += 1
    a = p0
    while a > 0 and p0 - a < max_run and luma[a - 1] > luma[a] + eps:
        a -= 1
    b = p1
    while b < n - 1 and b - p1 < max_run and luma[b + 1] > luma[b] + eps:
        b += 1
    return a, b


def _enforce_min_len(events: list[Boundary], min_len: int) -> list[Boundary]:
    """Drop the weaker of two boundaries closer than ``min_len`` frames (and any within ``min_len`` of frame 0)."""
    if min_len <= 1:
        return [b for b in events if b.frame > 0]
    ev = [b for b in events if b.frame >= min_len]
    changed = True
    while changed:
        changed = False
        for a, b in zip(ev, ev[1:]):
            if b.frame - a.frame < min_len:
                ev.remove(a if (a.confidence, -a.frame) < (b.confidence, -b.frame) else b)
                changed = True
                break
    return ev
