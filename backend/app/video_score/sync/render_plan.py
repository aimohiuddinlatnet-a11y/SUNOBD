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

from .. import scoring_config as sc
from ..models import HitPoint, ProjectSettings
from . import as_channels, from_channels
from .crossfade import beat_aligned_crossfade, crossfade_at, equal_power_crossfade
from .duration import force_exact_length, target_samples
from .ducking import apply_ducking
from .ending import apply_ending, resolve_end_marker
from .hitpoints import match_hits, mode_eligible, mode_min_gap_s, nearest_anchor_s
from .intensity_shape import apply_intensity, limit_peaks
from .metrics import (R_FREE, R_MODE, R_NO_ANCHOR, R_NO_ONSET, R_OUT_OF_TOL, HitResult, SyncReport, audio_sanity,
                      finalize_stats, measure_onset)
from .onsets import analyze_music, energy_floor
from .policy import assert_warp
from .stretch import apply_warp
from .warp import SYNC_UNREACHABLE, ChainCandidate, WarpPair, build_warp, choose_chain


@dataclass
class MusicSegment:
    audio: np.ndarray            # 1-D mono, (n, ch) or (ch, n)
    sample_rate: int
    tempo_bpm: Optional[float] = None
    label: str = ""
    start_s: Optional[float] = None   # where this segment starts on the output timeline (cue start); None = after prev
    match_level: bool = False         # D1a: gain-match this segment to the music before it at the join (bounded, recorded)


@dataclass
class RenderSettings:
    sample_rate: int = 48000
    channels: int = 1
    mode: str = "scene_sync"
    sync_strength: float = 0.5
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
    render_kind: str = "final"        # final (export) | preview: recorded in the SyncReport
    extended_stretch: bool = False    # Precision opt-in 8 % (project setting precision_extended_stretch)

    @classmethod
    def from_project(cls, ps: ProjectSettings, mode: str, **kw) -> "RenderSettings":
        return cls(mode=mode, sync_strength=ps.sync_strength, ending=ps.ending,
                   extended_stretch=sc.extended_requested(mode, ps),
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


def _pair_ratios(pairs) -> dict:
    """Stretch ratio (video s per music s) each anchored hit was reached with: the span from the previous anchored pair
    (or the origin) to this one. 1.0 = untouched, 1.05 = the music was played 5 % slower there."""
    out: dict = {}
    pm, pv = 0.0, 0.0
    for p in sorted(pairs, key=lambda p: p.video_s):
        dm = p.music_s - pm
        out[p.hit_id] = round((p.video_s - pv) / dm, 6) if dm > 1e-9 else 1.0
        pm, pv = p.music_s, p.video_s
    return out


def _end_error_ms(mono: np.ndarray, sr: int, total: int, info: dict) -> Optional[float]:
    """Measured audible end of the final buffer (last sample above -50 dB re peak) minus the planned end (hard_stop:
    marker; ring_out: marker + decay; fade: video end), in ms. None for a silent buffer."""
    a = np.abs(mono)
    pk = float(a.max()) if a.size else 0.0
    if pk <= 0.0:
        return None
    idx = np.nonzero(a > pk * 10 ** (-50 / 20))[0]
    measured = (int(idx[-1]) + 1) / sr
    style = info.get("style")
    planned = (info.get("marker_s", total / sr) if style == "hard_stop" else
               info.get("marker_s", 0.0) + info.get("decay_s", 0.0) if style == "ring_out" else total / sr)
    return round((measured - planned) * 1000.0, 3)


def render_plan(segments: list[MusicSegment], hit_points: list[HitPoint], dialogue_regions: list,
                duration_s: float, settings: Optional[RenderSettings] = None) -> RenderResult:
    s = settings or RenderSettings()
    with sc.extended_stretch(sc.extended_active() or (s.mode == "precision" and s.extended_stretch)):
        return _render_plan(segments, hit_points, dialogue_regions, duration_s, s)


def _render_plan(segments: list[MusicSegment], hit_points: list[HitPoint], dialogue_regions: list,
                 duration_s: float, s: RenderSettings) -> RenderResult:
    sr = s.sample_rate
    total = target_samples(duration_s, sr)
    segs = [_prep(x, sr, s.channels) for x in segments]
    if not segs:
        raise ValueError("at least one music segment is required")
    music = segs[0]
    join_warn: list = []
    for i, nxt in enumerate(segs[1:], start=1):
        st = segments[i].start_s
        ba = analyze_music(music, sr, segments[i - 1].tempo_bpm)
        bb = analyze_music(nxt, sr, segments[i].tempo_bpm)
        if segments[i].match_level:
            from .joinlevel import apply_gain, match_join
            jl = match_join(music, nxt, sr, int(round(st * sr)) if st is not None else music.shape[1])
            if jl["applied"]:
                nxt = apply_gain(nxt, jl["gain_db"])
            join_warn.append({"code": "JOIN_LEVEL_MATCH", "segment": i, **{k: jl[k] for k in (
                "tail_db", "head_db", "step_db", "gain_db", "residual_db", "applied", "reason")}})
        if ba.beat_confidence > 0.3 and len(bb.beats_s):
            music, meta = beat_aligned_crossfade(music, nxt, ba.beats_s, bb.beats_s, sr, s.join_beats, start_s=st)
            why = "no beat of the earlier music within one beat period of the cue start"
        elif st is not None:       # the next cue starts at its cue start, not at the end of the previous take
            music, meta = crossfade_at(music, nxt, st, sr, int(0.25 * sr))
            why = f"beat grid confidence {ba.beat_confidence:.2f} <= 0.30 or no beats in the next segment"
        else:
            music, meta = equal_power_crossfade(music, nxt, int(0.25 * sr)), {}
            why = ""
        if st is not None and not meta.get("aligned"):
            join_warn.append({"code": "JOIN_AT_SCENE_BOUNDARY", "segment": i, "join_s": round(st, 6), "reason": why})
        if meta.get("gap_s"):
            join_warn.append({"code": "MUSIC_GAP", "segment": i, "gap_s": round(meta["gap_s"], 6)})
    an = analyze_music(music, sr, segments[0].tempo_bpm)

    eligible = mode_eligible(hit_points, s.mode, s.sync_strength)
    matches = match_hits(eligible, an, s.mode, s.sync_strength)
    pol = sc.policy_for(s.mode)                      # stretch / slew limits come from the central config only
    chain = choose_chain([ChainCandidate(m.hit_id, m.target_s, m.weight, m.candidates) for m in matches
                          if m.status == "MATCHED"], max_change=pol.stretch_limit, min_gap_s=mode_min_gap_s(s.mode))
    weight = {m.hit_id: m.weight for m in matches}
    pairs = [WarpPair(h, a, next(m.target_s for m in matches if m.hit_id == h), weight[h])
             for h, (a, _k) in chain.chosen.items()]
    wr = build_warp(pairs, music.shape[1] / sr, mode=s.mode, sr=sr,
                    min_ramp_s=an.beat_period_s if an.beat_confidence > 0.3 else None)
    wm_m, wm_v = wr.map.samples(sr)
    assert_warp(wm_m, wm_v, s.mode, wr.config_hash)  # hard gate: a violating warp raises POLICY_VIOLATION, no render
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
    pair_ratio = _pair_ratios(pairs)
    by_match = {m.hit_id: m for m in matches}
    rep = SyncReport(mode=s.mode, sample_rate=sr, fps=dur.fps, render=s.render_kind)
    mono = y.mean(axis=0)
    floor = energy_floor(mono)
    unreachable_rows = []
    for h in sorted(hit_points, key=lambda h: (h.target_us, h.id)):
        if h.kind == "ending":
            continue
        T = h.target_us / 1e6
        m = by_match.get(h.id)
        act, rise = measure_onset(mono, sr, T, h.tolerance_ms, floor=floor)      # measured on THIS buffer
        err = None if act is None else act - T * 1000.0
        anchor, akind = chain.chosen.get(h.id, (None, m.anchor_kind if m else ""))
        ratio = pair_ratio.get(h.id)
        planned = None if anchor is None else (anchor - T) * 1000.0
        if m is None:
            st, rc, det = "NOT_SELECTED", R_MODE, f"not used in {s.mode} mode"
        elif m.status == "FREE":
            st, rc, det = "FREE", R_FREE, "snap=free: no musical anchor demanded"
        elif m.status == "NO_ANCHOR":
            d = nearest_anchor_s(an, h.snap, T)
            st, rc = "NO_ANCHOR", R_NO_ANCHOR
            det = (f"no measurable {h.snap}/onset anchor within +/-{m.window_s * 1000:.0f} ms" +
                   ("" if d is None else f" (nearest {d * 1000:.0f} ms away)"))
        elif h.id in chain.excluded:
            code, why, ratio, other = chain.excluded[h.id]
            st = "NOT_SELECTED" if code == "MIN_GAP" else SYNC_UNREACHABLE
            rc, det = code, why
            akind = m.anchor_kind
            if st == SYNC_UNREACHABLE:
                unreachable_rows.append({"hit_id": h.id, "target_s": round(T, 6), "anchor_s": round(m.anchor_s, 6),
                                         "required_ratio": None if ratio is None else round(ratio, 6),
                                         "code": SYNC_UNREACHABLE, "reason_code": code, "reason": why})
        elif h.id in unreach:
            u = unreach[h.id]
            st, det = SYNC_UNREACHABLE, u.reason
            rc = "SLEW" if "slew" in u.reason else ("DISPLACED" if "displaced" in u.reason else
                                                     ("STRETCH_CAP" if "cap" in u.reason else "SEGMENT_TOO_SHORT"))
            unreachable_rows.append({**u.to_dict(), "reason_code": rc})
        elif err is None:
            st, rc = R_NO_ONSET, R_NO_ONSET
            det = "anchored, but no onset is measurable near the target in this render"
        elif abs(err) > h.tolerance_ms:
            st, rc = R_OUT_OF_TOL, R_OUT_OF_TOL
            det = f"anchored, measured error {err:.1f} ms exceeds tolerance {h.tolerance_ms} ms"
        else:
            st, rc, det = "HONOURED", "", ""
        rep.hits.append(HitResult(h.id, h.kind, T * 1000.0, act, err, st, akind, planned, det, rc, h.tolerance_ms,
                                  None if rise is None else round(rise, 2),
                                  None if anchor is None else anchor * 1000.0, ratio))
    rep.unreachable = unreachable_rows
    rep.policy = {"config_hash": wr.config_hash, "mode": s.mode, "stretch_limit": pol.stretch_limit,
                  "slew_limit": pol.slew_limit, "stretch_limit_status": pol.stretch_limit_status,
                  "precision_extended_stretch": bool(pol.extended),
                  "max_stretch_deviation": round(wr.max_ratio_deviation, 6), "max_slew": round(wr.max_slew, 6),
                  "ramp_points": wr.ramp_points, "breakpoints": int(len(wm_m)), "violations": 0}
    rep.warnings = list(wr.warnings) + join_warn + [{"code": "NO_ANCHOR", "hit_id": m.hit_id} for m in matches
                                                    if m.status == "NO_ANCHOR"]
    if an.beat_confidence < 0.3:
        rep.warnings.append({"code": "LOW_BEAT_CONFIDENCE", "value": round(an.beat_confidence, 3)})
    if float(wr.map.music_to_video(music.shape[1] / sr)) + 1e-9 < duration_s:   # last ratio is held past the anchors
        rep.warnings.append({"code": "MUSIC_SHORT", "music_s": round(music.shape[1] / sr, 3)})
    rep.duration, rep.ending = dur.to_dict(), end_info
    rep.duration_error_samples = int(dur.error_samples)
    rep.end_error_ms = _end_error_ms(mono, sr, total, end_info)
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
