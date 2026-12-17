"""Central scoring configuration (WP-15): the ONLY place where stretch / slew / per-mode policy numbers live.

Definitions (docs/VID_PRECISION_DESIGN.md section 2.1, mirrored in docs/VID_ARCHITECTURE.md section 7):
  * Warp breakpoints (m_k, v_k) are integer sample indices (music time, output time) at POLICY_SAMPLE_RATE (48 kHz by
    default; the render sample rate when it differs), strictly increasing in both.
  * Local stretch ratio r_k = (v_{k+1} - v_k) / (m_{k+1} - m_k); stretch deviation d_k = |r_k - 1|.
    HARD limit per mode: d_k <= L_mode (Emotional 3 %, Scene Sync 6 % = owner requirement, Precision 8 % = design
    proposal, PENDING_OWNER_APPROVAL). ABSOLUTE_STRETCH_CEILING (12 %) is the most any mode may ever be configured to.
  * Slew s_k = |r_k / r_(k-1) - 1| at every INTERIOR breakpoint, HARD limit SLEW_LIMIT = 3 % in all modes (relative
    tempo step per breakpoint, dimensionless; consecutive breakpoints are >= max(1 beat, 150 ms) apart).
  * Tail: after the last anchor the warp holds the last ratio.
Nothing here is advisory: a warp outside these limits is rejected (typed POLICY_VIOLATION) and never rendered.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

CONFIG_VERSION = 1
POLICY_SAMPLE_RATE = 48000

EMOTIONAL_STRETCH_LIMIT = 0.03
SCENE_SYNC_STRETCH_LIMIT = 0.06       # owner requirement
PRECISION_STRETCH_LIMIT = 0.08        # PENDING_OWNER_APPROVAL: design proposal, not an owner-approved number
PRECISION_STRETCH_LIMIT_STATUS = "PENDING_OWNER_APPROVAL"
ABSOLUTE_STRETCH_CEILING = 0.12       # no mode may be configured above this (PRD R8)
SLEW_LIMIT = 0.03                     # relative tempo step per interior breakpoint, all modes
MIN_RAMP_SPACING_S = 0.150            # min breakpoint spacing: max(1 beat, this)
MAX_RAMP_SEGMENTS = 8                 # ramp sub-segments inserted per anchor interval (upper bound)

MODES = ("emotional", "scene_sync", "precision")


def exact(x: float) -> Fraction:
    """Decimal-exact Fraction of a configured limit (0.06 -> 6/100, not the binary double)."""
    return Fraction(repr(float(x)))


@dataclass(frozen=True)
class ModePolicy:
    mode: str
    stretch_limit: float
    slew_limit: float
    max_bar_edits: int
    min_hit_confidence: float
    stretch_limit_status: str = "OWNER_REQUIREMENT"

    def __post_init__(self):
        if not 0 < self.stretch_limit <= ABSOLUTE_STRETCH_CEILING:
            raise ValueError(f"stretch limit {self.stretch_limit} outside (0, {ABSOLUTE_STRETCH_CEILING}]")
        if not 0 < self.slew_limit <= SLEW_LIMIT:
            raise ValueError(f"slew limit {self.slew_limit} outside (0, {SLEW_LIMIT}]")


_POLICIES = {
    "emotional": ModePolicy("emotional", EMOTIONAL_STRETCH_LIMIT, SLEW_LIMIT, 0, 0.5, "DESIGN_PROPOSAL"),
    "scene_sync": ModePolicy("scene_sync", SCENE_SYNC_STRETCH_LIMIT, SLEW_LIMIT, 2, 0.6, "OWNER_REQUIREMENT"),
    "precision": ModePolicy("precision", PRECISION_STRETCH_LIMIT, SLEW_LIMIT, 4, 0.7, PRECISION_STRETCH_LIMIT_STATUS),
}


def _pct(x: float) -> str:
    return f"{x * 100:g}"


def policy_for(mode: str) -> ModePolicy:
    """Policy of a mode; an unknown mode is a hard error, never a silent default."""
    try:
        return _POLICIES[mode]
    except KeyError:
        raise ValueError(f"unknown scoring mode {mode!r}; expected one of {MODES}") from None


# Descriptive rows (not numeric policy) of the docs table; the numeric rows are generated from the policies above.
_STATIC_ROWS = {
    "min breakpoint spacing": ("1 bar", "1 beat", "1 beat (>=150 ms)"),
    "repaint for hits": ("no", "only on user request", "yes, budgeted"),
    "accent layer": ("never automatic", "user toggle, default off", "yes (AI first, synthetic fallback)"),
    "default class of scene cuts": ("optional (not targeted)", "preferred for major transitions, optional others",
                                    "preferred; user promotes to mandatory"),
    "tolerance (mandatory)": ("n/a", "2 frames", "min(1 frame, 40 ms)"),
    "tolerance (preferred)": ("250 ms (climax/ending)", "2 frames", "1.5 frames"),
    "min hit separation (musical density cap)": ("2 bars", "1 bar", "max(1 subdivision of plan tempo, 100 ms)"),
}


def table_rows() -> list[tuple]:
    """The per-mode policy table, in docs order. docs/VID_PRECISION_DESIGN.md 2.2 must equal it exactly."""
    p = [policy_for(m) for m in MODES]
    S = _STATIC_ROWS
    return [
        ("stretch limit L (abs, %)", *[_pct(x.stretch_limit) for x in p]),
        ("slew limit S (relative, % per breakpoint)", *[_pct(x.slew_limit) for x in p]),
        ("min breakpoint spacing", *S["min breakpoint spacing"]),
        ("max bar edits per cue", *[str(x.max_bar_edits) + ("" if x.max_bar_edits == 0 else
                                    (" (whole bars, phrase-safe)" if x.mode == "scene_sync"
                                     else " (beats/bars/phrases)")) for x in p]),
        ("repaint for hits", *S["repaint for hits"]),
        ("accent layer", *S["accent layer"]),
        ("default class of scene cuts", *S["default class of scene cuts"]),
        ("tolerance (mandatory)", *S["tolerance (mandatory)"]),
        ("tolerance (preferred)", *S["tolerance (preferred)"]),
        ("min hit separation (musical density cap)", *S["min hit separation (musical density cap)"]),
        ("measured-event min confidence (honoured)", *[f"{x.min_hit_confidence:g}" for x in p]),
    ]


def architecture_rows() -> list[tuple]:
    """Rows mirrored in docs/VID_ARCHITECTURE.md section 7 (the stretch/slew policy)."""
    t = {r[0]: r[1:] for r in table_rows()}
    return [("stretch limit L (abs, %)", *t["stretch limit L (abs, %)"]),
            ("slew limit S (relative, % per breakpoint)", *t["slew limit S (relative, % per breakpoint)"])]


def markdown_table(rows: list[tuple]) -> str:
    out = ["| parameter | Emotional | Scene Sync | Precision |", "|---|---|---|---|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


@dataclass(frozen=True)
class ScoringConfig:
    version: int = CONFIG_VERSION
    sample_rate: int = POLICY_SAMPLE_RATE
    absolute_stretch_ceiling: float = ABSOLUTE_STRETCH_CEILING
    min_ramp_spacing_s: float = MIN_RAMP_SPACING_S
    max_ramp_segments: int = MAX_RAMP_SEGMENTS
    policies: tuple = field(default_factory=lambda: tuple(_POLICIES[m] for m in MODES))

    def policy(self, mode: str) -> ModePolicy:
        return policy_for(mode)

    def to_dict(self) -> dict:
        return {"version": self.version, "sample_rate": self.sample_rate,
                "absolute_stretch_ceiling": self.absolute_stretch_ceiling,
                "slew_definition": "s_k = |r_k / r_(k-1) - 1| at every interior breakpoint; r_k = d_output / d_source "
                                   "of warp segment k in integer samples; relative, dimensionless",
                "stretch_definition": "d_k = |r_k - 1| <= L_mode for every warp segment",
                "tail": "hold last ratio after the final anchor",
                "min_ramp_spacing_s": self.min_ramp_spacing_s, "max_ramp_segments": self.max_ramp_segments,
                "modes": {p.mode: {"stretch_limit": p.stretch_limit, "slew_limit": p.slew_limit,
                                   "max_bar_edits": p.max_bar_edits, "min_hit_confidence": p.min_hit_confidence,
                                   "stretch_limit_status": p.stretch_limit_status} for p in self.policies},
                "table": [list(r) for r in table_rows()]}

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


CONFIG = ScoringConfig()


def config_hash() -> str:
    return CONFIG.config_hash


def min_ramp_spacing_s(beat_period_s: Optional[float]) -> float:
    """Minimum breakpoint spacing: max(1 beat of the measured grid, 150 ms)."""
    return max(MIN_RAMP_SPACING_S, float(beat_period_s or 0.0))
