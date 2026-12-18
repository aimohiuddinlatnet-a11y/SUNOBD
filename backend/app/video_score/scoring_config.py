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
import contextlib
import contextvars
from typing import Optional

CONFIG_VERSION = 1
POLICY_SAMPLE_RATE = 48000

EMOTIONAL_STRETCH_LIMIT = 0.03
SCENE_SYNC_STRETCH_LIMIT = 0.06       # owner requirement
PRECISION_DEFAULT_STRETCH_LIMIT = 0.06   # Precision default (same strict value as Scene Sync)
PRECISION_STRETCH_LIMIT = 0.08        # OPT-IN maximum for Precision only (owner decision 2026-12-18; no listening approval)
PRECISION_STRETCH_LIMIT_STATUS = "OWNER_AUTHORISED_OPTIONAL_8PCT"
ABSOLUTE_STRETCH_CEILING = 0.12       # no mode may be configured above this (PRD R8)
SLEW_LIMIT = 0.03                     # relative tempo step per interior breakpoint, all modes
MIN_RAMP_SPACING_S = 0.150            # min breakpoint spacing: max(1 beat, this)
MAX_RAMP_SEGMENTS = 8                 # ramp sub-segments inserted per anchor interval (upper bound)

MODES = ("emotional", "scene_sync", "precision")

# --- arrangement (WP-19/21, docs/VID_ARRANGEMENT_API.md) -- additive; recorded in config_hash -------------------------
# Correction ladder per mode (cheapest first). Every step is verified by MEASUREMENT on rendered audio before a hit is
# declared honoured; a step that does not measurably land is reverted. Accent steps come before REPAINT because the
# gate experiments measured repaint accent yield at 25 % with abnormal seams (docs/VID_GATES.md G3/G4).
LADDERS = {
    "emotional": ("NATIVE", "WARP"),                       # arc only: no bar edits, accents or repaint, never forced
    "scene_sync": ("NATIVE", "WARP", "BAR_EDIT"),          # + ACCENT only with the user toggle, + REPAINT only on request
    "precision": ("NATIVE", "WARP", "BAR_EDIT", "ACCENT", "REPAINT"),
}
OPTIONAL_STEPS = {"scene_sync": ("ACCENT", "REPAINT"), "emotional": (), "precision": ()}
# Per-project GPU budget: (video duration up to s, max ACE-Step calls, max GPU wall s). Longer videos use the last row.
GPU_BUDGETS = ((30.0, 12, 420.0), (60.0, 18, 660.0), (180.0, 40, 1500.0))
PLAN_METERS = ("4/4",)                 # G2: plan 4/4 only (3/4 weak evidence, 6/8 undecidable)
PULSE_CAPTION = "steady rhythmic pulse, steady cinematic percussion and bass groove, clear drums"  # G1 groove prompt
PULSE_MODES = ("scene_sync", "precision")   # Emotional keeps its ambient arc caption
AI_ACCENT_CAPTION = ("sparse cinematic percussion one-shots, big drum hits, metallic impacts, long silences, "
                     "no melody, instrumental")                               # G5 prompt 1 (13 one-shots)
AI_ACCENT_STEM_S = 20.0
ACCENT_LEVEL_DB = 2.0                  # accent RMS over 200 ms vs local music RMS (accents.py caps at +3 dB)
ACCENT_MIN_SPACING_BEATS = 1.0         # at most one accent per beat of the planned tempo ...
ACCENT_MIN_SPACING_FLOOR_S = 0.2       # ... and never closer than this
ACCENT_MAX_PER_10S = {"emotional": 0, "scene_sync": 6, "precision": 6}
ACCENT_MAX_PER_MINUTE = 24
WARP_SNAP_MAX_MS = 250.0               # WARP looks for a confident event within min(this, half a beat) of the target
PHASE_MAX_PAD_MS = 50.0                # phase alignment may pad at most this much silence before a take
PHASE_MAX_TRIM_S = 4.0                 # ... and trim at most this much from its start (tail pad is 4 s)
BAR_EDIT_MAX_POINTS = 3                # downbeats before a hit tried as bar-edit points
REPAINT_MAX_ATTEMPTS = 2               # seeds per repaint WINDOW (WP-25B: max 2; hits sharing a window share them),
                                       # stop on the first verified success
REPAINT_MIN_WINDOW_S = 2.0
REPAINT_CROSSFADE_MS = 50.0            # composite over the ORIGINAL take samples (outside audio stays bit-exact)
REPAINT_SEAM_ENVELOPE_POSITIONS = 64   # random positions of the original take defining the seam envelope
REPAINT_SEAM_PERCENTILE = 95.0         # seam metrics must not exceed this percentile of the random envelope
DRIFT_REGEN_MAX = 1                    # MODEL_TEMPO_DRIFT: at most one regeneration (new seed) per cue
CHANCE_POSITIONS = 400                 # random positions for the chance level of the final measurement

# --- WP-24: conservative confirmation on the FINAL MIX (docs/VID_ARRANGEMENT_API.md section 7) -- additive ----------
# A hit is HONOURED only when BOTH the WP-13 detector (sync.events) AND this second, deliberately conservative criterion
# find the event on the mix buffer within the hit's tolerance. The criterion is broadband on purpose: a band-limited or
# soft event that WP-13 accepts (its rise is measured on the event's own spectral group) is not confirmed here, and the
# hit is then PLACED_NOT_VERIFIED, never counted as honoured.
CONFIRM_MIN_STEP_DB = 6.0              # broadband energy step after/before the onset, required on EVERY window below
CONFIRM_STEP_WINDOWS_MS = (20.0, 40.0)  # symmetric before / after window lengths (both must show the step)
CONFIRM_MIN_POST_DBFS = -50.0          # the 40 ms after the onset must be at least this loud (audible, not noise floor)
CONFIRM_FLUX_BAND_HZ = (40.0, 16000.0)  # log-spectral flux band
CONFIRM_FLUX_NFFT = 1024               # 21.3 ms Hann at 48 kHz
CONFIRM_FLUX_HOP_MS = 1.0
CONFIRM_FLUX_LAG_MS = 10.0             # flux compares each frame with the frame 10 ms earlier
CONFIRM_FLUX_CONTEXT_S = 0.5           # +/- context for the robust flux statistics (median, MAD)
CONFIRM_FLUX_K = 10.0                  # flux peak >= median + K * 1.4826 * MAD of the context ("clearly salient";
                                       # z 4.6-5.7 peaks on real takes were not independently confirmed, see API doc 7)
CONFIRM_FLUX_PEAK_MS = 20.0            # the flux peak must lie within this distance of the energy-step onset
CONFIRM_AGREE_MS = 20.0                # the confirmed onset and the WP-13 event must be the same event (|d| <= this)
CONFIRM_CHANCE_POSITIONS = 200         # random positions for the chance level of the confirmation criterion
# Adaptive accent gain (B026): candidate kinds per hit and level ladder, each candidate verified on the mix.
ACCENT_CANDIDATE_KINDS = ("cymbal", "impact", "tick")   # tried in this order (riser first for dissolve_swell); B037:
                                       # ordered by measured both-detector agreement (P1 harness, qa/evidence/5090/vid/
                                       # p1_subboom). sub_boom removed: 0 honoured in 324 trials, a mid-band knock made
                                       # backend-only rise (9/171) without a gain in agreement
ACCENT_GAIN_LADDER_DB = (2.0, 4.0, 6.0)    # accent 200 ms RMS over local music RMS, raised step by step ...
ACCENT_MAX_OVER_MUSIC_DB = 6.0         # ... never above this (musical cap) ...
ACCENT_PEAK_CEILING = 0.6              # ... and never above this accent peak (linear, -4.4 dBFS; = accents.PEAK_CAP)
ACCENT_KEEP_UNVERIFIED = True          # cap reached without confirmation: the best candidate stays in the layer at the
                                       # FIRST ladder level (never the loud cap level), status PLACED_NOT_VERIFIED
# Repaint capability probe (G3 yield 25 %, G4 seams abnormal: repaint is accepted only when the mix criterion confirms
# the hit AND both seams lie inside the random-position envelope). Path: config / VS_CAPABILITIES, else env
# REPAINT_PROBE_ENV, else REPAINT_PROBE_DEFAULT under the workspace root ONLY when that file exists.
REPAINT_PROBE_ENV = "VS_CAPABILITY_PROBE"
REPAINT_PROBE_DEFAULT = "qa/evidence/5090/vid/capability_probe_merged.json"

# --- WP-25B (docs/VID_WP25B_ARRANGEMENT_STRATEGY.md) -- additive; recorded in config_hash --------------------------------
# B029 cause 1: the accent level reference is the mean power of the MUSIC over target +/- ACCENT_REF_CONTEXT_S (the same
# context the WP-24 check 5 judges the accent against), no longer the 200 ms after the target (a decay gap there sized
# hit-007 of wp24prec060 at -30.7 dB, 9.9 dB under the music around it).
ACCENT_REF_CONTEXT_S = CONFIRM_FLUX_CONTEXT_S
# B029 check 5 margin (moved here from arrange/confirm.py so config_hash covers it). 0 dB, not tuned: on the saved
# exports every other confirmed accent sits +7.04..+10.15 dB over its context, hit-007 at -9.94 dB (B029 doc s.5).
ACCENT_MIN_OVER_CONTEXT_DB = 0.0
# B034 check 6 (inserted accents only): the CONFIRM_MIN_STEP_DB step must also hold when the pre window is moved back by
# up to this guard (worst case over every position, 0.5 ms grid, at check 1's detection point), i.e. the accent must
# rise over the music of the last guard + window, not only over the decaying tail right before it. Not a new tuned
# number: it is the short step window (an envelope change faster than the shortest window the criterion measures cannot
# create the step). Data (docs/VID_B034_ROOT_CAUSE.md): wp25prec030 hit-005 worst-case 5.31 dB (verifier: no event);
# every other mix-confirmed accent on the saved exports 7.43..41.6 dB (verifier: event).
CONFIRM_ACCENT_PRE_GUARD_MS = min(CONFIRM_STEP_WINDOWS_MS)
# P1 check 7 (inserted accents only): the CONFIRM_MIN_STEP_DB step must also exist ABOVE the sub band, i.e. on the mix
# high-passed at this corner (Butterworth 4th order, causal). 150 Hz = the upper edge of the WP-13 'sub' band
# (sync.events.BANDS_HZ), not a tuned number; the step limit is the existing CONFIRM_MIN_STEP_DB. A hit carried only by
# energy under 150 Hz (a ~48 Hz sub_boom: about two bins of the 1024-point flux) shows a large broadband power step
# (the power is almost all in the sub band) but no spectral event at all: on 8 s excerpts of real ACE-Step takes the
# mix criterion confirmed 9 of 162 sub_boom trials (one rain-texture position) where the independent verifier found
# no event; their step above 150 Hz is 2.4-3.0 dB. Every impact / tick / cymbal trial confirmed on the same excerpts
# keeps >= 6.0 dB above 150 Hz (docs / qa/evidence/5090/vid/p1_subboom).
CONFIRM_ACCENT_SUB_BAND_HZ = 150.0
# Repaint triage (WP-25B package 1). A hit is not sent to the engine when preflight reported it in a BLOCKING
# DENSITY_CONFLICT (needs a cluster treatment decision) or when its target lies farther than its own tolerance from the
# nearest REPAINT_GRID_DIVISION-th of a beat of the measured cue grid (0/14 repaints placed an off-grid target: B027u).
REPAINT_GRID_DIVISION = 4              # 16ths of a 4/4 beat
REGEN_STOP_AFTER_REJECTIONS = 3        # stop all repaint after this many consecutive rejected calls (REGEN_YIELD_LOW)
# Repaint continuity (B027 cause 1): each seam is judged against the UNEDITED take at the same position with the bar-edit
# rule of arrange/edit.py (THRESHOLDS there, unchanged); the 64-position envelope is reported only, never gating.
REPAINT_SEAM_RULE = "paired_unedited_same_position(edit.THRESHOLDS)"
# Level inside the repaint window: |K-weighted loudness of the repaint - original| per measured bar inside the window.
# Margin = frozen WP-25B calibration (wp25b_calibration/calibration_frozen.json guards.level.margin: p95 of the natural
# bar-to-bar level change of 22 real AI takes, false rejection 4.9 % leave-one-take-out). Detection on the calibration
# corpus: 10 dB drop 99.4 %, 6 dB drop 0 %, 3 dB drop 0 % (B032): it catches gross level collapse only.
REPAINT_LEVEL_MARGIN_LU = 6.94908
REPAINT_LEVEL_CALIBRATION = "qa/evidence/5090/vid/wp25b_calibration/calibration_frozen.json"
REPAINT_MODES = ("conservative", "balanced", "aggressive")   # harness --repaint-mode; None = harness default


def gpu_budget(duration_s: float) -> tuple[int, float]:
    """(max calls, max wall s) for a project of this video duration (design section 9)."""
    for upto, calls, wall in GPU_BUDGETS:
        if duration_s <= upto + 1e-9:
            return calls, wall
    return GPU_BUDGETS[-1][1], GPU_BUDGETS[-1][2]


def arrangement_dict() -> dict:
    return {"ladders": {m: list(v) for m, v in LADDERS.items()},
            "optional_steps": {m: list(v) for m, v in OPTIONAL_STEPS.items()},
            "gpu_budgets": [list(r) for r in GPU_BUDGETS], "plan_meters": list(PLAN_METERS),
            "pulse_caption": PULSE_CAPTION, "pulse_modes": list(PULSE_MODES), "ai_accent_caption": AI_ACCENT_CAPTION,
            "ai_accent_stem_s": AI_ACCENT_STEM_S, "accent_level_db": ACCENT_LEVEL_DB,
            "accent_min_spacing_beats": ACCENT_MIN_SPACING_BEATS,
            "accent_min_spacing_floor_s": ACCENT_MIN_SPACING_FLOOR_S, "accent_max_per_10s": dict(ACCENT_MAX_PER_10S),
            "accent_max_per_minute": ACCENT_MAX_PER_MINUTE, "warp_snap_max_ms": WARP_SNAP_MAX_MS,
            "phase_max_pad_ms": PHASE_MAX_PAD_MS, "phase_max_trim_s": PHASE_MAX_TRIM_S,
            "bar_edit_max_points": BAR_EDIT_MAX_POINTS, "repaint_max_attempts": REPAINT_MAX_ATTEMPTS,
            "repaint_min_window_s": REPAINT_MIN_WINDOW_S, "repaint_crossfade_ms": REPAINT_CROSSFADE_MS,
            "repaint_seam_envelope_positions": REPAINT_SEAM_ENVELOPE_POSITIONS,
            "repaint_seam_percentile": REPAINT_SEAM_PERCENTILE, "drift_regen_max": DRIFT_REGEN_MAX,
            "chance_positions": CHANCE_POSITIONS, "confirm": confirm_dict(),
            "accent_candidate_kinds": list(ACCENT_CANDIDATE_KINDS),
            "accent_gain_ladder_db": list(ACCENT_GAIN_LADDER_DB), "accent_max_over_music_db": ACCENT_MAX_OVER_MUSIC_DB,
            "accent_peak_ceiling": ACCENT_PEAK_CEILING, "accent_keep_unverified": ACCENT_KEEP_UNVERIFIED,
            "repaint_probe_env": REPAINT_PROBE_ENV, "repaint_probe_default": REPAINT_PROBE_DEFAULT,
            "accent_ref_context_s": ACCENT_REF_CONTEXT_S, "repaint_grid_division": REPAINT_GRID_DIVISION,
            "regen_stop_after_rejections": REGEN_STOP_AFTER_REJECTIONS, "repaint_seam_rule": REPAINT_SEAM_RULE,
            "repaint_level_margin_lu": REPAINT_LEVEL_MARGIN_LU, "repaint_level_calibration": REPAINT_LEVEL_CALIBRATION}


def confirm_dict() -> dict:
    """The WP-24 conservative final-mix criterion, as recorded in every report and in config_hash."""
    return {"min_step_db": CONFIRM_MIN_STEP_DB, "step_windows_ms": list(CONFIRM_STEP_WINDOWS_MS),
            "min_post_dbfs": CONFIRM_MIN_POST_DBFS, "flux_band_hz": list(CONFIRM_FLUX_BAND_HZ),
            "flux_nfft": CONFIRM_FLUX_NFFT, "flux_hop_ms": CONFIRM_FLUX_HOP_MS, "flux_lag_ms": CONFIRM_FLUX_LAG_MS,
            "flux_context_s": CONFIRM_FLUX_CONTEXT_S, "flux_k": CONFIRM_FLUX_K,
            "flux_peak_ms": CONFIRM_FLUX_PEAK_MS, "agree_ms": CONFIRM_AGREE_MS,
            "chance_positions": CONFIRM_CHANCE_POSITIONS, "accent_min_over_context_db": ACCENT_MIN_OVER_CONTEXT_DB,
            "accent_pre_guard_ms": CONFIRM_ACCENT_PRE_GUARD_MS, "accent_sub_band_hz": CONFIRM_ACCENT_SUB_BAND_HZ}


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
    extended: bool = False                # True only for the opt-in Precision 8 % policy

    def __post_init__(self):
        if not 0 < self.stretch_limit <= ABSOLUTE_STRETCH_CEILING:
            raise ValueError(f"stretch limit {self.stretch_limit} outside (0, {ABSOLUTE_STRETCH_CEILING}]")
        if not 0 < self.slew_limit <= SLEW_LIMIT:
            raise ValueError(f"slew limit {self.slew_limit} outside (0, {SLEW_LIMIT}]")


_POLICIES = {
    "emotional": ModePolicy("emotional", EMOTIONAL_STRETCH_LIMIT, SLEW_LIMIT, 0, 0.5, "DESIGN_PROPOSAL"),
    "scene_sync": ModePolicy("scene_sync", SCENE_SYNC_STRETCH_LIMIT, SLEW_LIMIT, 2, 0.6, "OWNER_REQUIREMENT"),
    "precision": ModePolicy("precision", PRECISION_DEFAULT_STRETCH_LIMIT, SLEW_LIMIT, 4, 0.7, "DEFAULT_6PCT"),
}
_PRECISION_EXTENDED = ModePolicy("precision", PRECISION_STRETCH_LIMIT, SLEW_LIMIT, 4, 0.7,
                                 PRECISION_STRETCH_LIMIT_STATUS, extended=True)

# Opt-in scope: the project setting `precision_extended_stretch` (Precision only) is applied for the duration of a job /
# request with `extended_stretch(True)`. Outside any scope Precision is the strict 6 % default. The scope can only ever
# select the 8 % policy for mode == "precision"; no other mode or value is reachable through it.
_EXTENDED: contextvars.ContextVar = contextvars.ContextVar("l23_precision_extended_stretch", default=False)


@contextlib.contextmanager
def extended_stretch(flag: bool):
    tok = _EXTENDED.set(bool(flag))
    try:
        yield
    finally:
        _EXTENDED.reset(tok)


def extended_active() -> bool:
    return bool(_EXTENDED.get())


def extended_requested(mode: str, settings) -> bool:
    """True when the project opted in (Precision only). `settings` is a ProjectSettings or its dict."""
    if mode != "precision":
        return False
    v = settings.get("precision_extended_stretch") if isinstance(settings, dict) else getattr(
        settings, "precision_extended_stretch", False)
    return v is True


def _pct(x: float) -> str:
    return f"{x * 100:g}"


def policy_for(mode: str, extended: Optional[bool] = None) -> ModePolicy:
    """Policy of a mode; an unknown mode is a hard error, never a silent default. Precision returns the opt-in 8 %
    policy only when `extended` is True or the ambient `extended_stretch(True)` scope is active."""
    try:
        pol = _POLICIES[mode]
        if mode == "precision" and (_EXTENDED.get() if extended is None else extended):
            return _PRECISION_EXTENDED
        return pol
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
        ("stretch limit L (abs, %)", *[_pct(_POLICIES[x.mode].stretch_limit) +
                                       (f" ({_pct(PRECISION_STRETCH_LIMIT)} opt-in)" if x.mode == "precision" else "")
                                       for x in p]),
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
                "precision_opt_in": {"setting": "precision_extended_stretch", "stretch_limit": PRECISION_STRETCH_LIMIT,
                                     "slew_limit": SLEW_LIMIT, "status": PRECISION_STRETCH_LIMIT_STATUS,
                                     "default_stretch_limit": PRECISION_DEFAULT_STRETCH_LIMIT},
                "table": [list(r) for r in table_rows()], "arrangement": arrangement_dict()}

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
