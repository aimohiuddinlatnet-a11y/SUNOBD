"""Pure, deterministic render plan: music segments + hit points + dialogue + settings -> final buffer + SyncReport.

Pipeline: resample/channel-match -> join segments (beat-aligned crossfade) -> analyse -> select + match hits by mode ->
warp map (capped) -> stretch -> intensity shaping -> ending -> ducking -> peak limit -> exact length -> measured report.
No clocks, randomness or I/O: identical inputs give byte-identical output (SHA-256 test). FIXTURE results only prove the
maths; they say nothing about AI music quality.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import librosa
import numpy as np

from ..models import HitPoint, ProjectSettings
from . import as_channels, from_channels
from .crossfade import beat_aligned_crossfade, equal_power_crossfade
from .duration import force_exact_length, target_samples
from .ducking import apply_ducking
from .ending import apply_ending, resolve_end_marker
from .hitpoints import match_hits, select_hits
from .intensity_shape import apply_intensity, limit_peaks
from .metrics import HitResult, SyncReport, audio_sanity, finalize_stats, measure_actual_ms
from .onsets import analyze_music
from .stretch import apply_warp
from .warp import SYNC_UNREACHABLE, WarpPair, build_warp


@dataclass
class MusicSegment:
    audio: np.ndarray            # 1-D mono, (n, ch) or (ch, n)
    sample_rate: int
    tempo_bpm: Optional[float] = None
    label: str = ""


@dataclass
class RenderSettings:
    sample_rate: int = 48000
    channels: int = 1
    mode: str = "scene_sync"
    sync_strength: float = 0.5
    max_tempo_change: float = 0.12
    enforce_slew: bool = False
    fps: str = "25/1"
    ending: str = "fade"
    end_marker_s: Optional[float] = None
    last_cut_s: Optional[float] = None
    ring_out_s: float = 1.5
    fade_s: float = 2.0
    intensity: Optional[list] = None
    intensity_hz: int = 10
    climax_s: Optional[float] = None
    duck_depth_db: float = 9.0
    duck_attack_ms: float = 80.0
    duck_release_ms: float = 400.0
    duck_lookahead_ms: float = 120.0
    stretch_engine: str = "librosa"
    join_beats: float = 1.0
    ceiling: float = 0.98

    @classmethod
    def from_project(cls, ps: ProjectSettings, mode: str, **kw) -> "RenderSettings":
        return cls(mode=mode, sync_strength=ps.sync_strength, ending=ps.ending,
                   climax_s=None if ps.climax_us is None else ps.climax_us / 1e6, duck_depth_db=ps.ducking.depth_db,
                   duck_attack_ms=float(ps.ducking.attack_ms), duck_release_ms=float(ps.ducking.release_ms), **kw)


@dataclass(eq=False)
class RenderResult:
    audio: np.ndarray            # mono (n,) or stereo (n, 2) float32-safe float64
    sample_rate: int
    report: SyncReport
    hit_points: list = field(default_factory=list)   # models.HitPoint copies with achieved_us / error_ms filled


def _prep(seg: MusicSegment, sr: int, ch: int) -> np.ndarray:
    a = as_channels(seg.audio)
    if seg.sample_rate != sr:
        a = np.stack([librosa.resample(c.astype(np.float32), orig_sr=seg.sample_rate, target_sr=sr) for c in a]
                     ).astype(np.float64)
    if ch == 1 and a.shape[0] > 1:
        a = a.mean(axis=0, keepdims=True)
    elif ch == 2 and a.shape[0] == 1:
        a = np.repeat(a, 2, axis=0)
    return a[:ch]


def render_plan(segments: list[MusicSegment], hit_points: list[HitPoint], dialogue_regions: list,
                duration_s: float, settings: Optional[RenderSettings] = None) -> RenderResult:
    s = settings or RenderSettings()
    sr = s.sample_rate
    total = target_samples(duration_s, sr)
    segs = [_prep(x, sr, s.channels) for x in segments]
    if not segs:
        raise ValueError("at least one music segment is required")
    music = segs[0]
    for i, nxt in enumerate(segs[1:], start=1):
        ba = analyze_music(music, sr, segments[i - 1].tempo_bpm)
        bb = analyze_music(nxt, sr, segments[i].tempo_bpm)
        if ba.beat_confidence > 0.3 and len(bb.beats_s):
            music, _ = beat_aligned_crossfade(music, nxt, ba.beats_s, bb.beats_s, sr, s.join_beats)
        else:
            music = equal_power_crossfade(music, nxt, int(0.25 * sr))
    an = analyze_music(music, sr, segments[0].tempo_bpm)

    selected = select_hits(hit_points, s.mode, s.sync_strength)
    matches = match_hits(selected, an, s.mode, s.sync_strength)
    pairs = [WarpPair(m.hit_id, m.anchor_s, m.target_s, m.weight) for m in matches if m.status == "MATCHED"]
    wr = build_warp(pairs, music.shape[1] / sr, max_change=s.max_tempo_change, enforce_slew=s.enforce_slew)
    y = apply_warp(music, sr, wr.map, total, s.stretch_engine)

    if s.intensity:
        y, _ = apply_intensity(y, sr, s.intensity, s.intensity_hz, climax_s=s.climax_s, ceiling=s.ceiling)

    end_hit = next((h for h in hit_points if h.kind == "ending"), None)
    marker = resolve_end_marker(duration_s, user_end_s=s.end_marker_s if s.end_marker_s is not None else
                                (end_hit.target_us / 1e6 if end_hit else None), last_cut_s=s.last_cut_s, style=s.ending)
    y, end_info = apply_ending(y, sr, total, marker, s.ending, ring_out_s=s.ring_out_s, fade_s=s.fade_s)
    if dialogue_regions:
        y, _ = apply_ducking(y, sr, dialogue_regions, depth_db=s.duck_depth_db, attack_ms=s.duck_attack_ms,
                             release_ms=s.duck_release_ms, lookahead_ms=s.duck_lookahead_ms)
    y = limit_peaks(y, sr, s.ceiling)
    y, dur = force_exact_length(y, sr, duration_s, s.fps)

    unreach = {u.hit_id: u for u in wr.unreachable}
    by_match = {m.hit_id: m for m in matches}
    rep = SyncReport(mode=s.mode, sample_rate=sr, fps=dur.fps)
    mono = y.mean(axis=0)
    for h in sorted(hit_points, key=lambda h: (h.target_us, h.id)):
        if h.kind == "ending":
            continue
        T = h.target_us / 1e6
        m = by_match.get(h.id)
        act = measure_actual_ms(mono, sr, T)
        err = None if act is None else act - T * 1000.0
        if m is None:
            st, det = "NOT_SELECTED", f"not used in {s.mode} mode"
        elif m.status == "FREE":
            st, det = "FREE", "snap=free: no musical anchor demanded"
        elif m.status == "NO_ANCHOR":
            st, det = "NO_ANCHOR", "no musical anchor inside the search window"
        elif h.id in unreach:
            st, det = SYNC_UNREACHABLE, unreach[h.id].reason
        else:
            st, det = "HONOURED", ""
        rep.hits.append(HitResult(h.id, h.kind, T * 1000.0, act, err, st, m.anchor_kind if m else "",
                                  m.error_ms if m else None, det))
    rep.unreachable = [u.to_dict() for u in wr.unreachable]
    rep.warnings = list(wr.warnings) + [{"code": "NO_ANCHOR", "hit_id": m.hit_id} for m in matches
                                        if m.status == "NO_ANCHOR"]
    if an.beat_confidence < 0.3:
        rep.warnings.append({"code": "LOW_BEAT_CONFIDENCE", "value": round(an.beat_confidence, 3)})
    if music.shape[1] / sr + 1e-9 < duration_s - (wr.map.video_s[-1] - wr.map.music_s[-1] if len(wr.map.video_s) else 0):
        rep.warnings.append({"code": "MUSIC_SHORT", "music_s": round(music.shape[1] / sr, 3)})
    rep.duration, rep.ending = dur.to_dict(), end_info
    rep.audio = audio_sanity(y, sr)
    rep.max_ratio_deviation = wr.max_ratio_deviation
    finalize_stats(rep)

    ann = []
    res = {h.hit_id: h for h in rep.hits}
    for h in hit_points:
        r = res.get(h.id)
        if r and r.actual_ms is not None and r.status == "HONOURED":
            ann.append(h.model_copy(update={"achieved_us": int(round(r.actual_ms * 1000)),
                                            "error_ms": round(float(r.error_ms), 3)}))
        else:
            ann.append(h.model_copy())
    out = from_channels(y.astype(np.float64), samples_first=True)
    return RenderResult(out, sr, rep, ann)
