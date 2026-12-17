"""Choose the nearest musically valid anchor (downbeat / beat / onset) for each video hit point.

Mode semantics (documented, tested):
  emotional  : few anchors. Only `climax` hits (the ending is handled by ending.py); sync_strength is capped at 0.3.
  scene_sync : major transitions: cut / impact / climax always, accents only when weight >= (1 - strength) * 0.5;
               hits closer than `min_gap_ms` (250) to a heavier one are dropped.
  precision  : every user hit point except the ending (no weight filter; only 40 ms duplicates dropped).
`snap="free"` hits are not anchored (no musical anchor demanded); they are reported, not warped.
The search window grows with sync_strength: W = beat_period/2 * (0.25 + 0.75 * strength), never below tolerance_ms.

Anchors are only MEASURABLE musical events (B018): downbeats/beats that coincide with a transient (a beat-tracker grid
estimate with no audible event behind it is not an anchor, because nothing would be heard - or measured - at the cut),
and transients themselves (`onset`, also allowed for snap="beat" as the lowest-preference fallback; never for
snap="downbeat"). Every candidate inside the window is kept (`HitMatch.candidates`, best first) so the warp chain
optimiser (`warp.choose_chain`) can use the next-best anchor when the nearest one would break the stretch cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..models import HitPoint
from .onsets import MusicAnalysis

_BIAS = {  # kind_bias per (hit kind class, anchor kind): larger = preferred (cost multiplied by 1 - bias)
    "cut": {"downbeat": 0.30, "beat": 0.15, "onset": 0.0},
    "accent": {"downbeat": 0.05, "beat": 0.10, "onset": 0.30},
}


@dataclass
class HitMatch:
    hit_id: str
    kind: str
    target_s: float
    weight: float
    anchor_s: Optional[float]       # in MUSIC time (pre-warp); None when unmatched
    anchor_kind: str                # downbeat | beat | onset | free | none
    error_ms: Optional[float]       # signed pre-warp offset: anchor - target (what the warp must absorb)
    status: str                     # MATCHED | FREE | NO_ANCHOR
    tolerance_ms: int = 40
    candidates: tuple = ()          # ((anchor_s, kind, cost), ...) inside the window, best first
    window_s: float = 0.0

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


_ALLOWED = {"downbeat": ("downbeat",), "beat": ("downbeat", "beat", "onset"), "onset": ("onset", "beat", "downbeat")}


def _pools(analysis: MusicAnalysis) -> dict:
    return {"downbeat": analysis.backed("downbeat"), "beat": analysis.backed("beat"), "onset": analysis.onsets_s}


def effective_strength(mode: str, strength: float) -> float:
    s = float(min(max(strength, 0.0), 1.0))
    return min(s, 0.3) if mode == "emotional" else s


def mode_eligible(hits: list[HitPoint], mode: str, strength: float) -> list[HitPoint]:
    """The mode filter alone (kind / weight threshold / emotional single climax), before any min-gap grouping."""
    s = effective_strength(mode, strength)
    cand = [h for h in hits if h.kind != "ending"]
    if mode == "emotional":
        cand = [h for h in cand if h.kind == "climax"]
        if len(cand) > 1:
            cand = [max(cand, key=lambda h: (h.weight, -h.target_us))]
    elif mode == "scene_sync":
        thr = (1.0 - s) * 0.5
        cand = [h for h in cand if h.kind in ("cut", "impact", "climax") or h.weight >= thr]
    return sorted(cand, key=lambda h: (h.target_us, h.id))


def mode_min_gap_s(mode: str, min_gap_ms: float = 250.0) -> float:
    return (min_gap_ms if mode != "precision" else 40.0) / 1000.0


def select_hits(hits: list[HitPoint], mode: str, strength: float, min_gap_ms: float = 250.0) -> list[HitPoint]:
    """Mode filter + greedy min-gap by weight (kept for API compatibility; render_plan groups by REACHABLE anchors in
    warp.choose_chain instead, so an unanchorable heavy hit no longer blocks a reachable lighter neighbour)."""
    cand = mode_eligible(hits, mode, strength)
    gap_us = mode_min_gap_s(mode, min_gap_ms) * 1e6
    kept: list[HitPoint] = []
    for h in sorted(cand, key=lambda h: (-h.weight, h.target_us, h.id)):
        if all(abs(h.target_us - k.target_us) >= gap_us for k in kept):
            kept.append(h)
    return sorted(kept, key=lambda h: (h.target_us, h.id))


def match_hits(hits: list[HitPoint], analysis: MusicAnalysis, mode: str, strength: float) -> list[HitMatch]:
    """Match the SELECTED hits (call select_hits first) to anchors on the music timeline."""
    s = effective_strength(mode, strength)
    out: list[HitMatch] = []
    pools = _pools(analysis)
    allowed = _ALLOWED
    for h in hits:
        T = h.target_us / 1e6
        if h.snap == "free":
            out.append(HitMatch(h.id, h.kind, T, h.weight, None, "free", None, "FREE", h.tolerance_ms))
            continue
        window = max(analysis.beat_period_s / 2.0 * (0.25 + 0.75 * s), h.tolerance_ms / 1000.0)
        cls = "accent" if h.kind in ("accent", "impact") else "cut"
        best: dict = {}                                   # anchor time -> (cost, kind): best kind per instant
        for kind in ("downbeat", "beat", "onset"):
            if kind not in allowed[h.snap]:
                continue
            for a in pools[kind]:
                d = abs(float(a) - T)
                if d > window:
                    continue
                cost = d * (1.0 - _BIAS[cls][kind])
                k = round(float(a), 6)
                if k not in best or (cost, kind) < best[k]:
                    best[k] = (cost, kind)
        cands = tuple(sorted(((a, kd, c) for a, (c, kd) in best.items()), key=lambda x: (x[2], x[0], x[1])))
        if not cands:
            out.append(HitMatch(h.id, h.kind, T, h.weight, None, "none", None, "NO_ANCHOR", h.tolerance_ms, (), window))
        else:
            a, kd, _ = cands[0]
            out.append(HitMatch(h.id, h.kind, T, h.weight, a, kd, (a - T) * 1000.0, "MATCHED", h.tolerance_ms, cands,
                                window))
    return out


def nearest_anchor_s(analysis: MusicAnalysis, snap: str, t_s: float) -> Optional[float]:
    """Distance (s) from t_s to the nearest anchor allowed by `snap` (for the NO_ANCHOR reason text)."""
    pools = _pools(analysis)
    xs = [float(a) for k in _ALLOWED.get(snap, ()) for a in pools[k]]
    return min((abs(a - t_s) for a in xs), default=None)
