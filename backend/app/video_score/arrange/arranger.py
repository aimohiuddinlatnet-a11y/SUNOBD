"""WP-19/21 arranger: compose the music AROUND the video with a measured, mode-gated correction ladder per hit.

Core idea (docs/VID_PRECISION_DESIGN.md sections 1, 6.2; docs/VID_GATES.md; docs/VID_ARRANGEMENT_API.md):
  grid first (arrange/grid.py preflight + gen_bpm / meter / pulse caption for generation), then per cue take:
  measure -> phase-align (start trim/pad, not stretch) -> per hit, cheapest step first:

    NATIVE    a confident WP-13 event already lies within the hit's tolerance
    WARP      a confident event within min(250 ms, half a beat) is moved onto the target by a policy-checked warp
              (stretch L_mode, slew 3 %, ramp points from sync.warp.solve_samples; exact check_warp, never warn-only)
    BAR_EDIT  remove / insert whole bars at a measured downbeat before the hit (arrange/edit.py, continuity-checked)
    ACCENT    synthetic accent (labelled "synthetic accent"; an AI-sliced one-shot first only when explicitly enabled)
              on the separate accent layer, density-capped (arrange/accents.py)
    REPAINT   last resort, GPU-budgeted: context-conditioned regeneration of a bar-sized window, composited over the
              ORIGINAL samples with a crossfade; accepted only if the hit measurably lands AND the paired-null
              continuity guards pass (arrange/evaluate.py: each seam vs the UNEDITED take at the same position with
              the bar-edit thresholds, plus the level inside the window; WP-25B, B027 cause 1). Passing them is NOT
              proof of musical continuity (calibration B032: they catch gross damage only).
              WP-25B package 1 (arrange/budget.py): REPAINT never runs inside the ladder. Every cue runs all CPU
              steps first (run_cpu); REPAINT requests are collected, TRIAGED (blocking DENSITY_CONFLICT ->
              CLUSTER_TREATMENT_REQUIRED, off the measured 16th grid -> TRIAGED_LOW_SUCCESS, typed, no call), merged
              per identical window (one call serves all its targets, at most 2 seeds) and spent round-robin over cues
              with early stop (REGEN_YIELD_LOW).
    UNRESOLVED typed reason + alternatives; mandatory hits are never dropped silently

  Mode gating (scoring_config.LADDERS): Emotional = NATIVE/WARP only (arc; no accents, no repaint, no bar edits);
  Scene Sync = NATIVE/WARP/BAR_EDIT (+ACCENT only with the user toggle, +REPAINT only on an explicit request);
  Precision = full ladder. Optional hits are measured (NATIVE) but never corrected.

VERIFICATION: every step builds a CANDIDATE (warped music + accent layer, at the 48 kHz render rate), runs the WP-13
detector on it (independent of the planner's prediction) and accepts the step only if the hit has a confident event
(>= the mode's min confidence) within its tolerance, that event is CONFIRMED on the candidate's mix by the WP-24
conservative criterion (arrange/confirm.py: broadband energy step >= 6 dB on 20 and 40 ms windows + spectral-flux
peak, same event as WP-13) AND no previously honoured mandatory / preferred hit is lost. Otherwise the candidate is
discarded (the step is reverted). A hit whose only evidence is a WP-13 event or a placed accent that the mix criterion
does not confirm is PLACED_NOT_VERIFIED (typed reason), never HONOURED. The FINAL claim is made later, on the actual
project render (report.py / run_project), with the same two criteria, never on these cue-level candidates.

ACCENT (WP-24 adaptive gain): candidate kinds sc.ACCENT_CANDIDATE_KINDS (impact, cymbal, sub_boom; riser first for a
dissolve swell), each raised step by step through sc.ACCENT_GAIN_LADDER_DB until the mix criterion confirms, never above
sc.ACCENT_MAX_OVER_MUSIC_DB over the local music RMS nor above the peak ceiling sc.ACCENT_PEAK_CEILING. At the cap
without confirmation the best candidate stays in the layer at the FIRST ladder level (not the loud cap level) and the
hit is PLACED_NOT_VERIFIED / ACCENT_INAUDIBLE_IN_MIX with alternatives; loud accents are never inserted to pass.

Pure CPU here: engine calls go through the injected `regen` callback (generate.engine_call in production, a labelled
fake in tests). Deterministic: identical inputs and seeds give identical audio and outcomes.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .. import scoring_config as sc
from ..sync import as_channels
from ..sync.events import MusicalEvent, detect_events, nearest_event
from ..sync.policy import check_warp
from ..sync.stretch import apply_warp
from ..sync.warp import WarpMap, solve_samples
from . import accents as A
from . import cluster as CL
from . import confirm as CF
from . import edit as E
from . import evaluate as EV
from .budget import R_CLUSTER, R_TRIAGED, R_YIELD_LOW, Budget, RegenJob, run_regen_phase  # noqa: F401 (re-export)
from .budget import _gpu_budget_code  # noqa: F401 (backward compatible import location)
from .grid import tolerance_ms as policy_tolerance_ms

R = sc.POLICY_SAMPLE_RATE           # arrangement and final-render sample rate
PREROLL_S = 0.25                    # silence prepended for cue-level measurement (detector file-edge guard)
SEAM_WIN_S = 0.1
SEAM_BANDS = 16
SEAM_SEED = 20261217

# ladder steps / statuses / typed reasons (design section 11; stable wire strings)
NATIVE, WARP, BAR_EDIT, ACCENT, ACCENT_SYNTH, ACCENT_AI, REPAINT = (
    "NATIVE", "WARP", "BAR_EDIT", "ACCENT", "ACCENT_SYNTH", "ACCENT_AI", "REPAINT")
HONOURED, UNRESOLVED, EXCLUDED_BY_MODE, USER_ACCEPTED_UNRESOLVED = (
    "HONOURED", "UNRESOLVED", "EXCLUDED_BY_MODE", "USER_ACCEPTED_UNRESOLVED")
PLACED_NOT_VERIFIED = "PLACED_NOT_VERIFIED"     # WP-24: an event / accent is there, the mix criterion did not confirm
STATUSES = (HONOURED, PLACED_NOT_VERIFIED, UNRESOLVED, EXCLUDED_BY_MODE, USER_ACCEPTED_UNRESOLVED)
R_NO_EVENT = "NO_CONFIDENT_EVENT"
R_STRETCH = "STRETCH_LIMIT"
R_SLEW = "SLEW_LIMIT"
R_BAR_INFEASIBLE = "BAR_EDIT_INFEASIBLE"
R_CONTINUITY = "CONTINUITY_REJECTED"
R_ACCENT_FORBIDDEN = "ACCENT_FORBIDDEN"
R_ACCENT_DENSITY = "ACCENT_DENSITY_CAP"
R_NO_ONSET = "NO_ONSET_MEASURED"
R_NO_EVENT_REPAINT = "NO_EVENT_AFTER_REPAINT"
R_REPAINT_UNAVAILABLE = "REPAINT_UNAVAILABLE"
R_GPU_BUDGET = "GPU_BUDGET_EXHAUSTED"
R_VERIFY = "VERIFY_OUT_OF_TOLERANCE"
R_EXCLUDED = "EXCLUDED_BY_MODE"
R_NOT_TARGETED = "OPTIONAL_NOT_TARGETED"
R_OUT_OF_CUE = "OUT_OF_CUE"
R_NO_TAKE = "NO_TAKE"
R_LOSES_HIT = "WOULD_LOSE_HONOURED_HIT"
R_NOT_REQUESTED = "STEP_NOT_ENABLED"
R_ACCENT_INAUDIBLE = "ACCENT_INAUDIBLE_IN_MIX"  # WP-24: accent placed, not confirmed on the mix up to the musical cap
R_FINAL_MIX = "NOT_CONFIRMED_ON_FINAL_MIX"       # B037: honoured earlier, the final mix does not confirm it
R_NO_CONFIRMED = "NO_CONFIRMED_EVENT"           # WP-24: WP-13 event within tolerance, not confirmed on the mix
REASONS = (R_NO_EVENT, R_STRETCH, R_SLEW, R_BAR_INFEASIBLE, R_CONTINUITY, R_ACCENT_FORBIDDEN, R_ACCENT_DENSITY,
           R_NO_ONSET, R_NO_EVENT_REPAINT, R_REPAINT_UNAVAILABLE, R_GPU_BUDGET, R_VERIFY, R_EXCLUDED, R_NOT_TARGETED,
           R_OUT_OF_CUE, R_NO_TAKE, R_LOSES_HIT, R_NOT_REQUESTED, "MODEL_TEMPO_DRIFT", "DENSITY_CONFLICT",
           "NOT_ARRANGED", R_ACCENT_INAUDIBLE, R_NO_CONFIRMED, R_FINAL_MIX, R_TRIAGED, R_CLUSTER, R_YIELD_LOW,
           CL.R_PHRASE_MEMBER, CL.R_OVER_CAP)
_FATAL_ENGINE = ("GPU_BUSY", "RIGHTS_REQUIRED", "MODEL_MISSING", "UNSUPPORTED_TASK", "CANCELED")
CLASS_RANK = {"mandatory": 0, "preferred": 1, "optional": 2}
STRATEGIES = ("auto", "warp", "bar_edit", "accent", "repaint")
_STRATEGY_STEP = {"warp": WARP, "bar_edit": BAR_EDIT, "accent": ACCENT, "repaint": REPAINT}


# ------------------------------------------------------------------------------------------------ inputs
@dataclass(frozen=True)
class HitSpec:
    id: str
    cue_id: str
    hit_class: str
    kind: str
    target_us: int                  # absolute (video timeline)
    target: int                     # cue-relative sample at R
    tolerance_ms: float             # effective = min(hit's own, scoring-config table): never loosened
    tolerance_hit_ms: float
    tolerance_policy_ms: float
    accent_ok: bool = True
    recipe: Optional[str] = None
    weight: float = 0.5
    in_scope: bool = True
    scope_reason: Optional[str] = None
    class_source: str = "default"   # frozen before generation with the class (cluster.class_snapshot); never mutated

    @property
    def rank(self) -> int:
        return CLASS_RANK.get(self.hit_class, 2)


def hit_specs(hit_points: Sequence, cue_start_us: int, mode: str, fps: float) -> list[HitSpec]:
    """models.HitPoint -> HitSpec for one cue. Scope (never changes a class): Emotional targets climax / ending and
    user-mandatory hits only; optional hits are measured, never corrected."""
    out = []
    for h in hit_points:
        tol_p = policy_tolerance_ms(mode, h.hit_class, fps)
        tol = float(min(float(h.tolerance_ms), tol_p))
        rel = int(h.target_us) - int(cue_start_us)
        in_scope, why = True, None
        if mode == "emotional" and h.hit_class != "mandatory" and h.kind not in ("climax", "ending"):
            in_scope, why = False, R_EXCLUDED
        out.append(HitSpec(h.id, h.cue_id, h.hit_class, h.kind, int(h.target_us), (rel * R + 500_000) // 1_000_000,
                           tol, float(h.tolerance_ms), float(tol_p), bool(h.accent_ok), h.recipe, float(h.weight),
                           in_scope, why, str(getattr(h, "class_source", "default") or "default")))
    return out


@dataclass
class ArrangeOptions:
    mode: str
    fps: float
    gen_bpm: Optional[float] = None         # planned tempo (GridPlan) if any
    beats_per_bar: int = 4                  # planned meter (GridPlan "4/4" -> 4); passed to the grid measurement
    accents_enabled: bool = False           # Scene Sync user toggle (Precision: always; Emotional: never)
    repaint_enabled: bool = False           # Scene Sync: only on an explicit request
    ai_accents: bool = False                # AI-sliced one-shots before synthetic accents (explicit opt-in)
    strategy: str = "auto"                  # correction request: auto | warp | bar_edit | accent | repaint
    focus_hit: Optional[str] = None         # correction: only this hit gets ladder steps
    seed_base: int = 12345
    seed_offset: int = 0                    # corrections use fresh repaint seeds
    capabilities_repaint: bool = False      # repaint verified by the capability probe for the model
    purpose_caption: Optional[str] = None
    repaint_mode: Optional[str] = None      # harness --repaint-mode (None = harness default, unchanged: 'balanced')
    repaint_strength: Optional[float] = None  # harness --repaint-strength (None = harness default, unchanged: 0.5)
    # dense-cut cluster treatment (arrange/cluster.py), fixed BEFORE generation: hit_id -> {role, cluster_id, treatment}
    cluster_roles: dict = field(default_factory=dict)
    phrase_gestures: dict = field(default_factory=dict)  # resolution hit_id -> accents.Accent (render_figure)


# regen(kind, src (ch, n) at R or None, window (a, b) samples or None, purpose, seed) -> ((ch, n) at R, info)
Regen = Callable[[str, Optional[np.ndarray], Optional[tuple], str, int], tuple]


# ------------------------------------------------------------------------------------------------ helpers
def stable_seed(*parts) -> int:
    return int(zlib.crc32(":".join(str(p) for p in parts).encode()) % 2_000_000_000)


def _sha(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()


def to_rate(audio: np.ndarray, sr: int) -> np.ndarray:
    """(n, ch) / (ch, n) / 1-D at sr -> (ch, n) float64 at R."""
    import librosa
    a = as_channels(np.asarray(audio, dtype=np.float64))
    if sr != R:
        a = np.stack([librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=R) for x in a]).astype(np.float64)
    return a


def _detect(mono: np.ndarray) -> list:
    """WP-13 events of a cue candidate, measured with PREROLL_S of digital silence before sample 0 (the detector does
    not analyse the first ~30 ms of a buffer); returned in cue-sample coordinates."""
    pre = int(round(PREROLL_S * R))
    buf = np.concatenate([np.zeros(pre), np.asarray(mono, dtype=np.float64)])
    ev = detect_events(buf, R, track_beats=False).events
    out = []
    for e in ev:
        s = e.sample - pre
        out.append(MusicalEvent(s, int(round(s / R * 1e6)), e.strength_db, e.confidence, e.kind, e.acoustic_kind,
                                e.bands, e.attack_ms))
    return out


def measure(events: Sequence, target: int, tol_ms: float, min_conf: float) -> Optional[MusicalEvent]:
    """The measured event of a hit: confident WP-13 event nearest the target within its tolerance (no clamping)."""
    return nearest_event(events, target / R, tol_ms, min_confidence=min_conf)


def preroll_buffer(mono: np.ndarray) -> np.ndarray:
    """Cue-level mix with PREROLL_S of digital silence in front (the same convention as _detect)."""
    return np.concatenate([np.zeros(int(round(PREROLL_S * R))), np.asarray(mono, dtype=np.float64)])


def confirm_in_cue(buf: np.ndarray, target: int, tol_ms: float, ref_sample: Optional[int] = None,
                   accent: bool = False) -> CF.Confirmation:
    """WP-24 conservative criterion on a cue-level PREROLL buffer (preroll_buffer); samples in cue coordinates.
    accent=True when the hit is marked by an inserted accent (B029 context rule, arrange/confirm.py check 5)."""
    from dataclasses import replace as _rp
    pre = int(round(PREROLL_S * R))
    c = CF.confirm_hit(None, R, int(target) + pre, tol_ms, mono=buf,
                       ref_sample=None if ref_sample is None else int(ref_sample) + pre, accent=accent)
    return c if c.onset_sample is None else _rp(c, onset_sample=int(c.onset_sample) - pre)


def _accented(st) -> set:
    """Hit ids marked by an inserted accent in this cue state (B029: judged with the accent context rule)."""
    return {a["hit_id"] for a in (getattr(st, "accents", None) or [])}


def grid_facts(g, gen_bpm: Optional[float], beats_per_bar: int, meter: Optional[str] = None) -> dict:
    """Measured grid facts of a cue (WP-24 item 4): why a BAR_EDIT can or cannot work, in numbers."""
    bpm = float(g.bpm or 0.0)
    ratio = None if not (gen_bpm and bpm) else bpm / float(gen_bpm)
    folded = None if ratio is None else min(abs(ratio * f - 1.0) for f in (1.0, 0.5, 2.0))
    bars = np.diff(np.asarray(g.downbeat_samples, dtype=np.float64))
    return {"measured_on": "arranged cue audio before warp (after phase trim / pad and accepted edits): the audio a "
                           "bar edit operates on",
            "editable": bool(g.editable), "refusal": g.refusal, "bpm_measured": round(bpm, 3),
            "gen_bpm": None if gen_bpm is None else float(gen_bpm),
            "tempo_ratio": None if ratio is None else round(ratio, 5),
            "drift_pct": None if ratio is None else round((ratio - 1.0) * 100.0, 3),
            "octave_folded_drift_pct": None if folded is None else round(folded * 100.0, 3),
            "tempo_match_tol_pct": round(E.TEMPO_MATCH_TOL * 100.0, 3),
            "confidence": round(float(g.confidence), 4), "min_confidence": E.GRID_MIN_CONFIDENCE,
            "beats_per_bar": int(g.beats_per_bar), "expected_beats_per_bar": int(beats_per_bar), "meter": meter,
            "n_beats": int(len(g.beat_samples)), "n_bars": int(g.n_bars), "ioi_cv": round(float(g.ioi_cv), 4),
            "bar_ms": None if bars.size == 0 else round(float(np.median(bars)) / R * 1000.0, 3),
            "first_downbeat_ms": None if len(g.downbeat_samples) == 0 else
            round(float(g.downbeat_samples[0]) / R * 1000.0, 3),
            "tracker_offset_ms": g.detail.get("tracker_offset_ms"), "flags": list(g.flags),
            "tempo_octave_folded": bool(getattr(g, "tempo_octave_folded", False)),
            "fold_factor": getattr(g, "fold_factor", None), "octave_fold": g.detail.get("octave_fold")}


def _seam_metrics(mono: np.ndarray, p: int) -> Optional[tuple[float, float]]:
    """(loudness jump dB, spectral-envelope jump dB) between the 100 ms before and after sample p."""
    w = int(round(SEAM_WIN_S * R))
    if p - w < 0 or p + w > mono.size:
        return None
    a, b = mono[p - w:p], mono[p:p + w]
    ra, rb = float(np.sqrt(np.mean(a * a))), float(np.sqrt(np.mean(b * b)))
    loud = abs(20 * np.log10(max(rb, 1e-6) / max(ra, 1e-6)))
    win = np.hanning(w)
    fa, fb = np.abs(np.fft.rfft(a * win)) ** 2, np.abs(np.fft.rfft(b * win)) ** 2
    f = np.fft.rfftfreq(w, 1.0 / R)
    edges = np.geomspace(50.0, min(16000.0, R / 2 - 1), SEAM_BANDS + 1)
    da, db = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        da.append(10 * np.log10(float(fa[m].sum()) + 1e-10))
        db.append(10 * np.log10(float(fb[m].sum()) + 1e-10))
    spec = float(np.mean(np.abs(np.asarray(db) - np.asarray(da))))
    return float(loud), spec


def seam_envelope(mono: np.ndarray) -> dict:
    """Random-position envelope of the ORIGINAL take (G4 method): percentile of the same seam metrics at
    REPAINT_SEAM_ENVELOPE_POSITIONS deterministic random positions."""
    w = int(round(SEAM_WIN_S * R))
    if mono.size < 4 * w:
        return {"loudness_db": 0.0, "spectral_db": 0.0, "positions": 0}
    rng = np.random.default_rng(SEAM_SEED)
    pos = rng.integers(w, mono.size - w, size=sc.REPAINT_SEAM_ENVELOPE_POSITIONS)
    vals = [m for m in (_seam_metrics(mono, int(p)) for p in pos) if m is not None]
    q = sc.REPAINT_SEAM_PERCENTILE
    return {"loudness_db": round(float(np.percentile([v[0] for v in vals], q)), 4),
            "spectral_db": round(float(np.percentile([v[1] for v in vals], q)), 4), "positions": len(vals),
            "percentile": q}


def composite(base: np.ndarray, rep: np.ndarray, a: int, b: int, xfade_ms: float = sc.REPAINT_CROSSFADE_MS
              ) -> np.ndarray:
    """Repainted window [a, b) over the ORIGINAL samples: outside [a, b) bit-exact, equal-power crossfades of
    xfade_ms inside both window edges."""
    out = base.copy()
    n = base.shape[1]
    rep = as_channels(rep)
    if rep.shape[0] != base.shape[0]:
        rep = np.repeat(rep[:1], base.shape[0], axis=0) if rep.shape[0] == 1 else rep[:base.shape[0]]
    if rep.shape[1] < n:
        rep = np.concatenate([rep, np.zeros((rep.shape[0], n - rep.shape[1]))], axis=1)
    x = max(1, min(int(round(xfade_ms / 1000 * R)), (b - a) // 2))
    th = np.linspace(0.0, np.pi / 2, x)
    out[:, a:a + x] = base[:, a:a + x] * np.cos(th) + rep[:, a:a + x] * np.sin(th)
    out[:, a + x:b - x] = rep[:, a + x:b - x]
    out[:, b - x:b] = rep[:, b - x:b] * np.cos(th) + base[:, b - x:b] * np.sin(th)
    return out


def accent_kind_for(h: HitSpec) -> str:
    """Selective instrumentation per recipe / kind (design 6.5)."""
    if h.recipe == "dissolve_swell":
        return "riser"
    if h.kind == "accent":
        return "tick"
    return "impact"


# ------------------------------------------------------------------------------------------------ cue state
@dataclass
class CueState:
    base: np.ndarray                                   # (ch, n) music BEFORE warp (after phase / bar edits / repaint)
    anchors: dict = field(default_factory=dict)        # hit_id -> (m_base, v_out) samples, warp breakpoints
    warp: Optional[tuple] = None                       # (music samples, video samples) incl. (0, 0); None = identity
    accents: list = field(default_factory=list)        # [{"hit_id", "target", "accent": A.Accent, "provenance"}]
    edits: list = field(default_factory=list)
    bar_edits_used: int = 0
    music: Optional[np.ndarray] = None                 # rendered (warped) music (ch, n)
    layer: Optional[np.ndarray] = None                 # accent layer mono (n,)
    mix_mono: Optional[np.ndarray] = None
    events: Optional[list] = None                      # WP-13 events of the mix (cue coordinates)
    music_events: Optional[list] = None
    cbuf: Optional[np.ndarray] = None                  # mix with preroll for the WP-24 criterion (confirm_in_cue)

    def copy(self) -> "CueState":
        return CueState(self.base, dict(self.anchors), self.warp, list(self.accents), list(self.edits),
                        self.bar_edits_used)

    @property
    def n(self) -> int:
        return int(self.base.shape[1])

    def inv(self, v: int) -> int:
        """Output (cue) sample -> base sample through the current warp (identity when none)."""
        if self.warp is None:
            return int(v)
        ms, vs = self.warp
        wm = WarpMap(np.asarray(ms, dtype=np.float64) / R, np.asarray(vs, dtype=np.float64) / R)
        return int(round(float(wm.video_to_music(v / R)) * R))


class Arranger:
    """Arranges ONE cue take. Construct, call `run(hits)`; read `.state`, `.outcomes`, `.cue_report()`."""

    def __init__(self, cue_id: str, audio: np.ndarray, sr: int, opts: ArrangeOptions, *,
                 regen: Optional[Regen] = None, budget: Optional[Budget] = None,
                 ai_library: Optional[Callable[[], list]] = None, preflight_conflicts: Sequence[dict] = (),
                 state: Optional[CueState] = None, honoured: Optional[dict] = None):
        if opts.mode not in sc.MODES:
            raise ValueError(f"unknown mode {opts.mode!r}")
        self.cue_id, self.opts = cue_id, opts
        self.pol = sc.policy_for(opts.mode)
        self.regen, self.budget = regen, budget or Budget(0, 0.0)
        self.ai_library = ai_library
        self.conflicts = list(preflight_conflicts)
        self.state = state.copy() if state is not None else CueState(to_rate(audio, sr))
        self._render(self.state)
        self.honoured: dict = dict(honoured or {})       # hit_id -> {"step", "sample", "confidence"}
        self.outcomes: dict = {}
        self.attempts: dict = {}
        self.baseline: dict = {}
        self._grid_cache: Optional[tuple] = None
        self._env_cache: Optional[tuple] = None
        self.phase: dict = {"applied": False, "shift_samples": 0}
        self.log: list = []
        self.placed_unverified: dict = {}    # hit_id -> {"step", "sample", "kind", "level_db", "confirm"} (WP-24)
        self._fallback: dict = {}            # hit_id -> (step, Accent): best accent at the cap, not confirmed
        self._fallback_snap: dict = {}       # hit_id -> sha of the music the ladder trials were evaluated on (B037)
        self._final_unconf: dict = {}        # hit_id -> (WP-13 event, Confirmation) on the final cue state
        self.grid_info: Optional[dict] = None
        self._hits: list = []
        self._live: list = []
        self._pending: list = []             # hits whose ladder reached REPAINT (WP-25B: GPU phase after all CPU)
        self._jobs_base: Optional[int] = None
        self.regen_report: Optional[dict] = None

    # -------------------------------------------------------------------------------- rendering / verification
    def _render(self, st: CueState) -> CueState:
        n = st.n
        if st.warp is not None:
            ms, vs = st.warp
            wm = WarpMap(np.asarray(ms, dtype=np.float64) / R, np.asarray(vs, dtype=np.float64) / R)
            st.music = apply_warp(st.base, R, wm, n)
        else:
            st.music = st.base
        st.music_events = _detect(st.music.mean(axis=0))
        if st.accents:
            res = self._place(st.music, st.accents)
            if res.rejected:      # a previously accepted accent must never be dropped by a later step
                raise RuntimeError(f"accent layer rejected an accepted accent: {res.rejected}")
            st.layer = res.layer
            mix = as_channels(res.audio)
            st.mix_mono = mix.mean(axis=0)
            st.events = _detect(st.mix_mono)
        else:
            st.layer = np.zeros(n)
            st.mix_mono = st.music.mean(axis=0)
            st.events = st.music_events
        st.cbuf = preroll_buffer(st.mix_mono)
        return st

    def _place(self, music: np.ndarray, accents: Sequence[dict]) -> A.AccentLayerResult:
        """Accent layer at each accent's own level (WP-24 adaptive gain), musical cap and peak ceiling from config."""
        return A.place_accents(music, R, [A.Placement(a["target"], a["accent"],
                                                      float(a.get("level_db", sc.ACCENT_LEVEL_DB))) for a in accents],
                               mode=self.opts.mode, user_enabled=True, density=self._density(), measure=False,
                               max_over_music_db=sc.ACCENT_MAX_OVER_MUSIC_DB, peak_cap=sc.ACCENT_PEAK_CEILING)

    def _density(self) -> A.DensityLimits:
        beat_s = 60.0 / float(self.opts.gen_bpm) if self.opts.gen_bpm else 0.5
        return A.DensityLimits(min_spacing_s=max(sc.ACCENT_MIN_SPACING_FLOOR_S, sc.ACCENT_MIN_SPACING_BEATS * beat_s),
                               max_per_10s=max(1, sc.ACCENT_MAX_PER_10S.get(self.opts.mode, 0)),
                               max_per_minute=sc.ACCENT_MAX_PER_MINUTE)

    def _measure_detail(self, st: CueState, hits: Sequence[HitSpec]) -> tuple[dict, dict]:
        """(confirmed {hit_id: WP-13 event}, unconfirmed {hit_id: (WP-13 event, Confirmation)}): a hit counts only
        when the WP-13 event within its tolerance is ALSO confirmed on the mix by the WP-24 criterion."""
        out, unc = {}, {}
        accented = _accented(st)
        for h in hits:
            if 0 <= h.target < st.n:
                e = measure(st.events, h.target, h.tolerance_ms, self.pol.min_hit_confidence)
                if e is None:
                    continue
                c = confirm_in_cue(st.cbuf, h.target, h.tolerance_ms, ref_sample=int(e.sample),
                                   accent=h.id in accented)
                if c.confirmed:
                    out[h.id] = e
                else:
                    unc[h.id] = (e, c)
        return out, unc

    def _measure_all(self, st: CueState, hits: Sequence[HitSpec]) -> dict:
        return self._measure_detail(st, hits)[0]

    def _accept(self, cand: CueState, h: HitSpec, hits: Sequence[HitSpec]) -> tuple[bool, Optional[str], dict]:
        """Measurement-verified acceptance: the hit lands (WP-13 AND the WP-24 mix criterion) AND no honoured
        mandatory / preferred hit is lost."""
        meas, unc = self._measure_detail(cand, hits)
        if h.id not in meas:
            if h.id in unc:
                return False, f"{R_NO_CONFIRMED}: {unc[h.id][1].reason}", meas
            return False, None, meas
        by_id = {x.id: x for x in hits}
        lost = [hid for hid in self.honoured if hid not in meas and hid in by_id and by_id[hid].rank <= 1]
        if lost:
            return False, f"{R_LOSES_HIT}: {', '.join(sorted(lost))}", meas
        return True, None, meas

    def _commit(self, cand: CueState, h: HitSpec, step: str, meas: dict, hits: Sequence[HitSpec]) -> None:
        self._commit_many(cand, [h], step, meas, hits)

    def _commit_many(self, cand: CueState, landed: Sequence[HitSpec], step: str, meas: dict,
                     hits: Sequence[HitSpec]) -> None:
        self.state = cand
        for x in hits:
            if x.id in meas and x.id in self.honoured:
                self.honoured[x.id]["sample"] = int(meas[x.id].sample)
                self.honoured[x.id]["confidence"] = float(meas[x.id].confidence)
        for hid in [k for k in self.honoured if k not in meas]:       # optional hits may be lost (logged)
            self.log.append({"lost_optional": hid, "by": landed[0].id, "step": step})
            del self.honoured[hid]
        for h in landed:
            self.honoured[h.id] = {"step": step, "sample": int(meas[h.id].sample),
                                   "confidence": float(meas[h.id].confidence)}

    def _attempt(self, h: HitSpec, step: str, result: str, reason: Optional[str] = None, **detail) -> None:
        self.attempts.setdefault(h.id, []).append({"step": step, "result": result, "reason": reason,
                                                   **({"detail": detail} if detail else {})})

    # -------------------------------------------------------------------------------- ladder definition
    def steps_for(self, h: HitSpec) -> tuple:
        mode = self.opts.mode
        if not h.in_scope or h.hit_class == "optional":
            return (NATIVE,)
        steps = list(sc.LADDERS[mode])
        if mode == "scene_sync":
            if self.opts.accents_enabled or (self.opts.focus_hit == h.id and self.opts.strategy == "accent"):
                steps.insert(steps.index(BAR_EDIT) + 1, ACCENT)
            if self.opts.repaint_enabled or (self.opts.focus_hit == h.id and self.opts.strategy == "repaint"):
                steps.append(REPAINT)
        if self.opts.focus_hit == h.id and self.opts.strategy in _STRATEGY_STEP:
            want = _STRATEGY_STEP[self.opts.strategy]
            steps = [s for s in steps if s in (NATIVE, want)]
        elif self._role(h) == CL.ROLE_PHRASE_MEMBER:
            # CONTINUOUS_PHRASE member: carried by the phrase gesture, no individual accent / repaint (cluster.py)
            steps = [s for s in steps if s not in (ACCENT, REPAINT)]
        return tuple(steps)

    def _role(self, h: HitSpec) -> Optional[str]:
        return (self.opts.cluster_roles.get(h.id) or {}).get("role")

    # -------------------------------------------------------------------------------- run
    def run(self, hits: Sequence[HitSpec], *, phase_align: bool = True) -> dict:
        """Whole ladder for this cue: all CPU steps, then (WP-25B) the triaged GPU phase for this cue alone, then the
        final measurement. run_project runs run_cpu for every cue first and one GPU phase over all cues."""
        self.run_cpu(hits, phase_align=phase_align)
        if self._pending:
            self.regen_report = run_regen_phase({self.cue_id: self}, self.budget)
        return self.finish()

    def run_cpu(self, hits: Sequence[HitSpec], *, phase_align: bool = True) -> None:
        """Phase alignment, NATIVE and every CPU ladder step for every hit; REPAINT requests are only collected."""
        hits = sorted(hits, key=lambda x: (x.rank, x.target, x.id))
        live = [h for h in hits if 0 <= h.target < self.state.n]
        self._hits, self._live, self._pending = list(hits), list(live), []
        if self.opts.focus_hit is not None:        # a correction starts clean: drop this hit's unverified accent
            keep = [a for a in self.state.accents if not (a["hit_id"] == self.opts.focus_hit
                                                          and a.get("verified") is False)]
            if len(keep) != len(self.state.accents):
                cand = self.state.copy()
                cand.accents = keep
                self.state = self._render(cand)
                self.log.append({"dropped_unverified_accent": self.opts.focus_hit})
        for h in hits:
            e = measure(self.state.events, h.target, h.tolerance_ms, self.pol.min_hit_confidence) \
                if 0 <= h.target < self.state.n else None
            c = None if e is None else confirm_in_cue(self.state.cbuf, h.target, h.tolerance_ms, int(e.sample),
                                                      accent=h.id in _accented(self.state))
            self.baseline[h.id] = {"measured_sample": None if e is None else int(e.sample),
                                   "error_ms": None if e is None else round((e.sample - h.target) / R * 1000, 3),
                                   "honoured": c is not None and c.confirmed, "wp13_event": e is not None,
                                   "confirm_reason": None if c is None else c.reason}
        if phase_align and not self.honoured and self.opts.focus_hit is None:
            self._phase_align([h for h in live if h.in_scope])
        meas, unc = self._measure_detail(self.state, live)
        for h in live:                                         # NATIVE for every hit, after phase alignment
            if h.id in self.honoured:
                continue
            if h.id in meas:
                self.honoured[h.id] = {"step": NATIVE, "sample": int(meas[h.id].sample),
                                       "confidence": float(meas[h.id].confidence)}
                self._attempt(h, NATIVE, "honoured")
            elif h.id in unc:                                  # WP-13 sees an event; the mix criterion does not
                e, c = unc[h.id]
                self._attempt(h, NATIVE, "rejected", R_NO_CONFIRMED,
                              wp13_error_ms=round((e.sample - h.target) / R * 1000, 3),
                              wp13_bands=list(e.bands), confirm=c.to_dict())
            else:
                self._attempt(h, NATIVE, "rejected", R_NO_EVENT)
        for h in live:
            if h.id in self.honoured or (self.opts.focus_hit is not None and h.id != self.opts.focus_hit):
                continue
            for step in self.steps_for(h)[1:]:
                if self._try(step, h, live):
                    break
            else:
                if self._role(h) == CL.ROLE_PHRASE_MEMBER and h.id not in self.honoured:
                    cr = self.opts.cluster_roles[h.id]
                    self._attempt(h, ACCENT, "rejected", CL.R_PHRASE_MEMBER, cluster_id=cr["cluster_id"],
                                  treatment=cr["treatment"], why="member of a CONTINUOUS_PHRASE cluster: carried by "
                                  "the phrase gesture, no individual accent (treatment fixed before generation)")

    def finish(self) -> dict:
        """After the GPU phase: unverified accent fallbacks, the final cue-level measurement and the outcomes."""
        hits, live = self._hits, self._live
        final_sha = _sha(self.state.music)
        for h in live:                                         # cap reached without confirmation (WP-24)
            if h.id in self.honoured or h.id not in self._fallback:
                continue
            if self._fallback_snap.get(h.id) != final_sha:
                # B037: the ladder trials ran on music that a later step (REPAINT) has since replaced. A trial result
                # is evidence about THAT music only: re-run the ladder on the final music before deciding.
                self.log.append({"re_ladder_on_final_music": h.id})
                self._fallback.pop(h.id, None)
                if self._try_accent(h, live):
                    final_sha = _sha(self.state.music)
                    continue
            if h.id in self._fallback:
                self._place_unverified(h, live)
        self._final_audit(live)
        self._final_unconf = self._measure_detail(self.state, live)[1]
        if self.opts.mode not in ("emotional",) and self.grid_info is None and self.state.n >= 4 * R:
            self._grid(self.state)                             # measured grid facts for the report (item 4)
        for h in hits:
            self.outcomes[h.id] = self._outcome(h)
        return self.outcomes

    def _final_audit(self, live) -> None:
        """B037: HONOURED is reported only when the hit is confirmed on the FINAL cue mix (WP-13 event within tolerance
        AND the mix criterion), whatever an earlier trial said. A hit honoured on an earlier snapshot that the final
        mix does not confirm is demoted (never reported HONOURED) and logged with the reason."""
        meas, unc = self._measure_detail(self.state, live)
        by_id = {x.id: x for x in live}
        for hid in [k for k in self.honoured if k in by_id and k not in meas]:
            why = unc[hid][1].reason if hid in unc else R_NO_EVENT
            self.log.append({"final_audit_demoted": hid, "step": self.honoured[hid]["step"], "reason": why})
            self._attempt(by_id[hid], self.honoured[hid]["step"], "rejected", R_FINAL_MIX,
                          why=f"honoured on an earlier snapshot, not confirmed on the final mix: {why}")
            del self.honoured[hid]
        for hid, e in meas.items():
            if hid in self.honoured:
                self.honoured[hid]["sample"] = int(e.sample)
                self.honoured[hid]["confidence"] = float(e.confidence)
                self.honoured[hid]["final_verified"] = True

    def _try(self, step: str, h: HitSpec, hits) -> bool:
        if step == WARP:
            return self._try_warp(h, hits)
        if step == BAR_EDIT:
            return self._try_bar_edit(h, hits)
        if step == ACCENT:
            return self._try_accent(h, hits)
        if step == REPAINT:
            return self._defer_repaint(h)
        raise ValueError(step)

    def _outcome(self, h: HitSpec) -> dict:
        att = self.attempts.get(h.id, [])
        if not 0 <= h.target < self.state.n:
            return {"step_status": UNRESOLVED, "method": None, "reason_code": R_OUT_OF_CUE, "attempts": att,
                    "step_sample": None}
        hon = self.honoured.get(h.id)
        if not h.in_scope:                 # measured for information only; the mode does not target it
            return {"step_status": EXCLUDED_BY_MODE, "method": None, "reason_code": R_EXCLUDED, "attempts": att,
                    "step_sample": None, "informational_sample": None if hon is None else hon["sample"]}
        if hon is not None:
            return {"step_status": HONOURED, "method": hon["step"], "reason_code": None, "attempts": att,
                    "step_sample": hon["sample"], "step_confidence": round(hon["confidence"], 4)}
        pu = self.placed_unverified.get(h.id)
        if pu is not None:                 # accent placed at the first level; the mix criterion did not confirm it
            return {"step_status": PLACED_NOT_VERIFIED, "method": pu["step"], "reason_code": R_ACCENT_INAUDIBLE,
                    "attempts": att, "step_sample": pu["sample"], "confirm": pu.get("confirm"),
                    "detail": f"{R_ACCENT_INAUDIBLE}: {pu['kind']} accent at {pu['level_db']:g} dB over the local "
                              f"music is not confirmed on the mix; louder levels up to the "
                              f"{sc.ACCENT_MAX_OVER_MUSIC_DB:g} dB cap were not either"}
        uc = self._final_unconf.get(h.id)
        if uc is not None:                 # a WP-13 event lies within tolerance but is not confirmed on the mix
            e, c = uc
            return {"step_status": PLACED_NOT_VERIFIED, "method": None, "reason_code": R_NO_CONFIRMED,
                    "attempts": att, "step_sample": int(e.sample), "confirm": c.to_dict(),
                    "detail": f"{R_NO_CONFIRMED}: {c.reason}"}
        if h.hit_class == "optional":
            return {"step_status": UNRESOLVED, "method": None, "reason_code": R_NOT_TARGETED, "attempts": att,
                    "step_sample": None}
        reason = next((a["reason"] for a in reversed(att) if a["result"] in ("rejected", "failed") and a["reason"]),
                      R_NO_EVENT)
        return {"step_status": UNRESOLVED, "method": None, "reason_code": reason.split(":")[0], "attempts": att,
                "step_sample": None, "detail": reason}

    # -------------------------------------------------------------------------------- phase alignment
    def _phase_align(self, hits: Sequence[HitSpec]) -> None:
        """Choose ONE start trim / pad (no stretch) that maximises honoured hits by class (then smallest total
        error), from shifts that put a confident event onto an in-scope hit. Applied only if it measurably helps."""
        st = self.state
        evs = [e for e in st.music_events if e.confidence >= self.pol.min_hit_confidence]
        if not evs or not hits:
            return
        es = np.asarray([e.sample for e in evs], dtype=np.int64)
        pad_max = int(round(sc.PHASE_MAX_PAD_MS / 1000 * R))
        trim_max = int(round(sc.PHASE_MAX_TRIM_S * R))

        def score(shift: int) -> tuple:
            s = es + shift
            c = [0, 0, 0]
            err = 0.0
            for h in hits:
                tol = int(np.floor(h.tolerance_ms / 1000 * R))
                d = np.abs(s - h.target)
                if d.size and int(d.min()) <= tol:
                    c[h.rank] += 1
                    err += float(d.min())
            return (c[0], c[1], c[2], -err)

        shifts = {0}
        for h in hits[:24]:
            for e in es[np.abs(es - h.target) <= 2 * R]:
                sh = int(h.target - e)
                if -trim_max <= sh <= pad_max:
                    shifts.add(sh)
        best = max(sorted(shifts, key=lambda x: (abs(x), x)), key=score)
        if best == 0 or score(best) <= score(0):
            return
        cand = st.copy()
        cand.base = _shift_start(st.base, best)
        self._render(cand)
        before = len(self._measure_all(st, hits))
        after = len(self._measure_all(cand, hits))
        if after < before:
            self.log.append({"phase_shift_rejected": best, "before": before, "after": after})
            return
        self.state = cand
        self.phase = {"applied": True, "shift_samples": int(best), "shift_ms": round(best / R * 1000, 3)}
        cand.edits.append({"kind": "phase_shift", "samples": int(best), "label": "edit of AI take",
                           "policy": "pad_start_silence" if best > 0 else "trim_start_fade_in"})

    # -------------------------------------------------------------------------------- WARP
    def _protected(self, st: CueState, hits) -> list:
        """Warp nodes that keep every honoured music event where it is (accent hits are on the layer, not pinned)."""
        nodes = []
        for hid, hon in self.honoured.items():
            if hon["step"] in (ACCENT_SYNTH, ACCENT_AI):
                continue
            v = int(hon["sample"])
            nodes.append((st.inv(v), v))
        return nodes

    def _solve(self, nodes: list) -> tuple[Optional[list], Optional[str]]:
        nodes = sorted(set(nodes), key=lambda x: (x[1], x[0]))
        if any(m <= 0 or v <= 0 for m, v in nodes):
            return None, "SEGMENT_TOO_SHORT"
        nd = [(0, 0)] + nodes
        if any(nd[k + 1][0] <= nd[k][0] or nd[k + 1][1] <= nd[k][1] for k in range(len(nd) - 1)):
            return None, "NON_MONOTONIC"
        L, S = self.pol.stretch_limit, self.pol.slew_limit
        for k in range(len(nd) - 1):
            dm, dv = nd[k + 1][0] - nd[k][0], nd[k + 1][1] - nd[k][1]
            if check_warp([0, dm], [0, dv], L, S):
                return None, R_STRETCH
        beat_s = 60.0 / float(self.opts.gen_bpm) if self.opts.gen_bpm else None
        sol = solve_samples(nd, L, S, R, beat_s)
        if sol is None:
            return None, R_SLEW
        ms, vs = [int(x[0]) for x in sol], [int(x[1]) for x in sol]
        viol = check_warp(ms, vs, L, S)
        if viol:                                               # never render a violating warp
            raise RuntimeError(f"solver returned a policy-violating warp: {[v.to_dict() for v in viol]}")
        return [ms, vs], None

    def _try_warp(self, h: HitSpec, hits) -> bool:
        st = self.state
        beat_ms = 60000.0 / float(self.opts.gen_bpm) if self.opts.gen_bpm else None
        win = sc.WARP_SNAP_MAX_MS if beat_ms is None else min(sc.WARP_SNAP_MAX_MS, 0.5 * beat_ms)
        used = {int(v["sample"]) for v in self.honoured.values()}
        cands = sorted([e for e in st.music_events if e.confidence >= self.pol.min_hit_confidence
                        and abs(e.sample - h.target) <= win / 1000 * R and e.sample not in used],
                       key=lambda e: (abs(e.sample - h.target), -e.confidence))[:3]
        if not cands:
            self._attempt(h, WARP, "rejected", R_NO_EVENT, window_ms=round(win, 1))
            return False
        last = None
        for e in cands:
            nodes = self._protected(st, hits) + [(st.inv(int(e.sample)), int(h.target))]
            sol, why = self._solve(nodes)
            if sol is None:
                last = why
                continue
            cand = st.copy()
            cand.warp = (tuple(sol[0]), tuple(sol[1]))
            cand.anchors[h.id] = (st.inv(int(e.sample)), int(h.target))
            self._render(cand)
            ok, why2, meas = self._accept(cand, h, hits)
            if ok:
                r = np.diff(sol[1]) / np.diff(sol[0])
                cand.edits.append({"kind": "warp", "hit_id": h.id, "breakpoints": len(sol[0]),
                                   "max_dev_pct": round(float(np.max(np.abs(r - 1))) * 100, 4),
                                   "label": "edit of AI take"})
                self._commit(cand, h, WARP, meas, hits)
                self._attempt(h, WARP, "honoured", moved_ms=round((h.target - e.sample) / R * 1000, 3))
                return True
            last = why2 or R_NO_ONSET
        self._attempt(h, WARP, "rejected", last or R_NO_EVENT)
        return False

    # -------------------------------------------------------------------------------- BAR_EDIT
    def _grid(self, st: CueState):
        key = id(st.base)
        if self._grid_cache is None or self._grid_cache[0] != key:
            g = E.measure_grid(st.base, R, expected_bpm=self.opts.gen_bpm,
                               expected_beats_per_bar=int(self.opts.beats_per_bar))
            self._grid_cache = (key, g)
            self.grid_info = grid_facts(g, self.opts.gen_bpm, int(self.opts.beats_per_bar))
        return self._grid_cache[1]

    def _try_bar_edit(self, h: HitSpec, hits) -> bool:
        st = self.state
        left = self.pol.max_bar_edits - st.bar_edits_used
        if left <= 0:
            self._attempt(h, BAR_EDIT, "rejected", R_BAR_INFEASIBLE, why="bar-edit budget of the cue used",
                          max_bar_edits=self.pol.max_bar_edits)
            return False
        g = self._grid(st)
        if not g.editable:
            gi = self.grid_info or {}
            self._attempt(h, BAR_EDIT, "rejected", R_BAR_INFEASIBLE, grid_refusal=g.refusal,
                          grid_confidence=round(float(g.confidence), 3), bpm_measured=gi.get("bpm_measured"),
                          gen_bpm=gi.get("gen_bpm"), drift_pct=gi.get("drift_pct"),
                          min_confidence=E.GRID_MIN_CONFIDENCE)
            return False
        m_t = st.inv(h.target)
        lb = max([st.inv(int(v["sample"])) for v in self.honoured.values()
                  if v["step"] not in (ACCENT_SYNTH, ACCENT_AI) and st.inv(int(v["sample"])) < m_t] or [0])
        D = [int(x) for x in g.downbeat_samples]
        points = [i for i, p in enumerate(D) if lb + int(0.1 * R) < p <= m_t + int(0.02 * R) and i >= 1]
        points = points[-sc.BAR_EDIT_MAX_POINTS:][::-1]
        if not points:
            before = [p for p in D if p <= m_t]
            bar = float(np.median(np.diff(D))) if len(D) >= 2 else None
            self._attempt(h, BAR_EDIT, "rejected", R_BAR_INFEASIBLE, why="no measured downbeat between the last "
                          "honoured event and the hit: a whole-bar edit would also move that honoured event",
                          hit_ms=round(m_t / R * 1000, 3), last_honoured_ms=round(lb / R * 1000, 3),
                          gap_ms=round((m_t - lb) / R * 1000, 3),
                          bar_ms=None if bar is None else round(bar / R * 1000, 3),
                          downbeat_before_hit_ms=None if not before else round(before[-1] / R * 1000, 3),
                          downbeat_index_before_hit=len(before) - 1 if before else None,
                          editable_downbeats_in_gap=0, grid_editable=True)
            return False
        ops = [(op, k) for op, k in (("remove", 1), ("insert", 1), ("remove", 2), ("insert", 2)) if k <= left]
        last = None
        for i in points:
            for op, k in ops:
                if op == "remove":
                    res = E.remove_bars(st.base, R, g, i, k, out_len=st.n)
                else:
                    res = E.insert_bars(st.base, R, g, i, k, source="repeat_previous_phrase", out_len=st.n)
                if not res.ok:
                    last = R_CONTINUITY if res.reason == E.CONTINUITY_REJECTED else R_BAR_INFEASIBLE
                    continue
                cand = st.copy()
                cand.base = np.asarray(res.audio, dtype=np.float64)
                cand.bar_edits_used += k
                # every honoured music event stays pinned where it is heard now (mapped through the edit); an event
                # after the edit point moves by whole bars, so the re-solve fails and the edit is not taken
                nodes = []
                for m, v in self._protected(st, hits):
                    mm = res.mapping.map_sample(int(m))
                    if mm:
                        nodes.append((int(mm[0]), int(v)))
                cand.anchors = {}
                for hid, (m, v) in st.anchors.items():
                    mm = res.mapping.map_sample(int(m))
                    if mm:
                        cand.anchors[hid] = (int(mm[0]), int(v))
                if nodes and any(m != v for m, v in nodes):
                    sol, why = self._solve(nodes)
                    if sol is None:
                        last = why
                        continue
                    cand.warp = (tuple(sol[0]), tuple(sol[1]))
                else:
                    cand.warp = None
                self._render(cand)
                ok, why2, meas = self._accept(cand, h, hits)
                if ok:
                    a, b = g.bar_range(i)
                    cand.edits.append({"kind": f"bar_{op}", "hit_id": h.id, "at_bar": i, "bars": k,
                                       "music_range_samples": [a, int(D[min(i + k, len(D) - 1)]) if op == "remove"
                                                               else a],
                                       "label": "edit of AI take", "seams": len(res.log.get("seams", []))})
                    self._commit(cand, h, BAR_EDIT, meas, hits)
                    self._grid_cache = None
                    self._attempt(h, BAR_EDIT, "honoured", op=op, bars=k, at_bar=i)
                    return True
                last = why2 or R_NO_ONSET
        self._attempt(h, BAR_EDIT, "rejected", last or R_BAR_INFEASIBLE)
        return False

    # -------------------------------------------------------------------------------- ACCENT
    def _accent_candidates(self, h: HitSpec) -> list:
        """(step, Accent) candidates: AI-sliced one-shots first only with the explicit opt-in, then the synthetic kinds
        best suited to carry a hit in a mix (sc.ACCENT_CANDIDATE_KINDS; riser first for a dissolve swell)."""
        cands: list = []
        g = self.opts.phrase_gestures.get(h.id)
        if g is not None:                                  # CONTINUOUS_PHRASE resolution: the gesture first
            cands.append((ACCENT_SYNTH, g))
        if self.opts.ai_accents and self.ai_library is not None:
            lib = self.ai_library() or []
            cands += [(ACCENT_AI, a) for a in lib[:2]]
        kinds = list(dict.fromkeys(([accent_kind_for(h)] if h.recipe == "dissolve_swell" else [])
                                   + list(sc.ACCENT_CANDIDATE_KINDS)))
        for kind in kinds:
            cands.append((ACCENT_SYNTH, A.synth_accent(kind, R, seed=stable_seed("accent", h.id, 0))))
        return cands

    def _try_accent(self, h: HitSpec, hits) -> bool:
        """WP-24 adaptive accent: per candidate kind, raise the level step by step (sc.ACCENT_GAIN_LADDER_DB, capped
        at sc.ACCENT_MAX_OVER_MUSIC_DB over the local music RMS and at the peak ceiling) until the conservative mix
        criterion confirms the hit; then the full candidate must pass the normal acceptance (WP-13 + mix criterion,
        no honoured hit lost). Nothing louder than the cap is ever tried."""
        if self.opts.mode == "emotional":                 # unreachable by the ladder; a hard guard anyway
            self._attempt(h, ACCENT, "rejected", R_ACCENT_FORBIDDEN, why="Emotional never places accents")
            return False
        if not h.accent_ok:
            self._attempt(h, ACCENT, "rejected", R_ACCENT_FORBIDDEN, why="accent_ok is false for this hit")
            return False
        st = self.state
        others = [a for a in st.accents if a["hit_id"] != h.id]      # an earlier unverified accent is replaced
        levels = [lv for lv in sc.ACCENT_GAIN_LADDER_DB if lv <= sc.ACCENT_MAX_OVER_MUSIC_DB + 1e-9]
        best = None
        for step, acc in self._accent_candidates(h):
            trials: list = []
            prev_gain = None
            code = R_ACCENT_INAUDIBLE
            for lv in levels:
                entry = {"hit_id": h.id, "target": int(h.target), "accent": acc, "provenance": acc.provenance,
                         "kind": acc.kind, "level_db": float(lv), "verified": True}
                try:
                    probe = self._place(st.music, others + [entry])
                except A.AccentForbidden as ex:
                    self._attempt(h, step, "rejected", R_ACCENT_FORBIDDEN, why=str(ex))
                    return False
                rej = [r for r in probe.rejected if r["target_sample"] == int(h.target)]
                if rej:
                    code = R_ACCENT_DENSITY if rej[0]["reason"] == "DENSITY_CONFLICT" else rej[0]["reason"]
                    if rej[0]["reason"] == "DENSITY_CONFLICT":
                        self._attempt(h, step, "rejected", code, detail=rej[0]["detail"], accent_kind=acc.kind)
                        return False
                    trials.append({"level_db": lv, "placement_rejected": rej[0]["reason"]})
                    break
                if probe.rejected:                        # this accent would push an accepted one out: never
                    self._attempt(h, step, "rejected", R_ACCENT_DENSITY, accent_kind=acc.kind,
                                  detail="would displace an accepted accent of another hit")
                    return False
                rec = next(r for r in probe.records if r.target_sample == int(h.target))
                c = confirm_in_cue(preroll_buffer(as_channels(probe.audio).mean(axis=0)), h.target, h.tolerance_ms,
                                   accent=True)
                trial = {"level_db": lv, "gain_db": rec.gain_db, "peak_dbfs": round(20 * np.log10(max(rec.peak,
                                                                                                    1e-12)), 2),
                         "confirmed": c.confirmed, "reason": c.reason, "step_db": c.step_db, "flux_z": c.flux_z}
                trials.append(trial)
                if best is None or (c.step_db if c.step_db is not None else -1e9) > best[0]:
                    best = (c.step_db if c.step_db is not None else -1e9, step, acc)
                if c.confirmed:
                    cand = st.copy()
                    cand.accents = others + [entry]
                    self._render(cand)
                    ok, why2, meas = self._accept(cand, h, hits)
                    if ok:
                        cand.edits.append({"kind": "accent_ai" if step == ACCENT_AI else "accent_synth",
                                           "hit_id": h.id, "target_sample": int(h.target), "accent_kind": acc.kind,
                                           "level_db": float(lv), "gain_db": rec.gain_db, "label": acc.provenance,
                                           "sha256": acc.sha256, "verified": True})
                        self._commit(cand, h, step, meas, hits)
                        self._fallback.pop(h.id, None)
                        self._attempt(h, step, "honoured", accent_kind=acc.kind, provenance=acc.provenance,
                                      audible_kind=acc.kind, level_db=float(lv), gain_db=rec.gain_db,
                                      trials=trials)
                        return True
                    trial["verify"] = why2 or R_NO_ONSET
                    code = trial["verify"].split(":")[0]      # audible on the mix, but the full acceptance failed
                    if why2 and why2.startswith(R_LOSES_HIT):
                        code = R_LOSES_HIT
                        break                             # louder would not give the other hit back
                if prev_gain is not None and rec.gain <= prev_gain * (1 + 1e-9):
                    trial["capped_by"] = "peak_ceiling"
                    break                                 # the peak ceiling binds: a higher level changes nothing
                prev_gain = rec.gain
            self._attempt(h, step, "rejected", code, accent_kind=acc.kind, trials=trials,
                          cap_db=sc.ACCENT_MAX_OVER_MUSIC_DB, peak_ceiling=sc.ACCENT_PEAK_CEILING)
        if best is not None and sc.ACCENT_KEEP_UNVERIFIED:
            self._fallback[h.id] = (best[1], best[2])
            self._fallback_snap[h.id] = _sha(st.music)
        return False

    def _place_unverified(self, h: HitSpec, hits) -> None:
        """The cap was reached without confirmation: keep the best candidate at the FIRST ladder level (the composed
        accent, never the loud cap level) as PLACED_NOT_VERIFIED, unless it would cost an honoured hit."""
        step, acc = self._fallback.pop(h.id)
        st = self.state
        lv = float(sc.ACCENT_GAIN_LADDER_DB[0])
        entry = {"hit_id": h.id, "target": int(h.target), "accent": acc, "provenance": acc.provenance,
                 "kind": acc.kind, "level_db": lv, "verified": False}
        others = [a for a in st.accents if a["hit_id"] != h.id]
        try:
            probe = self._place(st.music, others + [entry])
        except A.AccentForbidden:
            return
        if probe.rejected:
            self._attempt(h, step, "rejected", R_ACCENT_DENSITY, accent_kind=acc.kind, unverified_fallback=True)
            return
        cand = st.copy()
        cand.accents = others + [entry]
        self._render(cand)
        meas, unc = self._measure_detail(cand, hits)
        by_id = {x.id: x for x in hits}
        lost = [hid for hid in self.honoured if hid not in meas and hid in by_id and by_id[hid].rank <= 1]
        if lost:
            self._attempt(h, step, "rejected", R_LOSES_HIT, accent_kind=acc.kind, unverified_fallback=True,
                          lost=sorted(lost))
            return
        ok = h.id in meas                                  # confirmed after all (e.g. combined with other layers)
        entry["verified"] = ok
        cand.edits.append({"kind": ("accent_ai" if step == ACCENT_AI else "accent_synth") + ("" if ok else "_unverified"),
                           "hit_id": h.id, "target_sample": int(h.target), "accent_kind": acc.kind, "level_db": lv,
                           "label": acc.provenance, "sha256": acc.sha256, "verified": ok})
        if ok:
            self._commit(cand, h, step, meas, hits)
            self._attempt(h, step, "honoured", accent_kind=acc.kind, level_db=lv, audible_kind=acc.kind)
            return
        self.state = cand
        for x in hits:
            if x.id in meas and x.id in self.honoured:
                self.honoured[x.id]["sample"] = int(meas[x.id].sample)
        for hid in [k for k in self.honoured if k not in meas]:
            self.log.append({"lost_optional": hid, "by": h.id, "step": "accent_unverified"})
            del self.honoured[hid]
        conf = unc[h.id][1] if h.id in unc else confirm_in_cue(cand.cbuf, h.target, h.tolerance_ms, accent=True)
        self.placed_unverified[h.id] = {"step": step, "sample": int(h.target), "kind": acc.kind, "level_db": lv,
                                        "confirm": conf.to_dict()}
        self._attempt(h, step, "placed_not_verified", R_ACCENT_INAUDIBLE, accent_kind=acc.kind, level_db=lv)

    # -------------------------------------------------------------------------------- REPAINT
    def _envelope(self, st: CueState) -> dict:
        key = id(st.base)
        if self._env_cache is None or self._env_cache[0] != key:
            self._env_cache = (key, seam_envelope(st.base.mean(axis=0)))
        return self._env_cache[1]

    def _defer_repaint(self, h: HitSpec) -> bool:
        """REPAINT inside the ladder only records the request (WP-25B: all CPU steps of all cues run first)."""
        if self.regen is None or not self.opts.capabilities_repaint:
            self._attempt(h, REPAINT, "rejected", R_REPAINT_UNAVAILABLE,
                          why="repaint is not verified for this model by the capability probe"
                          if self.regen is not None else "no engine available to the arranger")
            return False
        if h not in self._pending:
            self._pending.append(h)
        return False

    def _blocking_conflict(self, h: HitSpec) -> Optional[dict]:
        """The preflight DENSITY_CONFLICT that blocks this hit (a conflict involving a mandatory hit is blocking;
        `blocking` is set by run_project from preflight, else derived from the hit's own class)."""
        for c in self.conflicts:
            if c.get("code") == "DENSITY_CONFLICT" and h.id in (c.get("hit_ids") or []) and (
                    c.get("blocking") or h.hit_class == "mandatory"):
                return c
        return None

    def _window(self, st: CueState, m_t: int) -> tuple[int, int]:
        from ..planner import repaint_window
        g = self._grid(st)
        return repaint_window(m_t, st.n, R, downbeats=(g.downbeat_samples if g.editable else None),
                              bpm=self.opts.gen_bpm, min_window_s=sc.REPAINT_MIN_WINDOW_S)

    @staticmethod
    def _purpose(h: HitSpec) -> str:
        return h.recipe if h.recipe in ("cut_hit", "dissolve_swell") else (h.kind if h.kind in ("impact", "climax")
                                                                           else "accent")

    def regen_jobs(self) -> tuple[list, list]:
        """Triage the collected REPAINT requests BEFORE any GPU call (WP-25B 4.11 item 3) and merge the eligible ones
        per identical window. Returns (jobs, triaged rows); triaged hits get a typed REPAINT attempt with the numbers."""
        from .plan import metric_position
        st = self.state
        g = self._grid(st)
        groups: dict = {}
        triaged: list = []
        for h in self._pending:
            if h.id in self.honoured:
                continue
            m_t = st.inv(h.target)
            if not 0 <= m_t < st.n:
                self._attempt(h, REPAINT, "rejected", R_OUT_OF_CUE)
                continue
            c = self._blocking_conflict(h)
            if c is not None:
                d = {"triaged": True, "conflict_id": c.get("id"), "conflict_code": c.get("code"),
                     "treatments": [x.get("kind") for x in c.get("alternatives", []) if isinstance(x, dict)],
                     "why": "preflight reported this hit in a blocking DENSITY_CONFLICT: no metrical figure gives a "
                            "distinct onset at every cut of the cluster; repaint has no timing control (B027u 0/14). "
                            "Needs a cluster treatment decision by the owner; no GPU call was made"}
                self._attempt(h, REPAINT, "rejected", R_CLUSTER, **d)
                triaged.append({"cue_id": self.cue_id, "hit_id": h.id, "reason": R_CLUSTER, **d})
                continue
            beats_ok = g.editable or bool(getattr(g, "tempo_octave_folded", False))   # folded beats, unsure bars
            mp = metric_position(g.beat_samples, m_t, R, h.tolerance_ms, sc.REPAINT_GRID_DIVISION) \
                if beats_ok else None
            if mp is not None and mp.off_grid:
                d = {"triaged": True, "metric_position": mp.to_dict(), "grid_bpm": round(float(g.bpm), 3),
                     "grid_folded": bool(g.tempo_octave_folded),
                     "why": f"target is {mp.div_error_ms:+.1f} ms from the nearest 1/{sc.REPAINT_GRID_DIVISION} beat "
                            f"of the measured grid (tolerance {h.tolerance_ms:g} ms): a repaint keeps the groove and "
                            "does not place an off-grid onset (B027u 0/14); no GPU call was made"}
                self._attempt(h, REPAINT, "rejected", R_TRIAGED, **d)
                triaged.append({"cue_id": self.cue_id, "hit_id": h.id, "reason": R_TRIAGED, **d})
                continue
            groups.setdefault(self._window(st, m_t), []).append((h, mp))
        jobs = []
        for (a, b), lst in groups.items():
            lst.sort(key=lambda x: (x[0].rank, -x[0].weight, x[0].target, x[0].id))
            hs = [x[0] for x in lst]
            jobs.append(RegenJob(self.cue_id, (int(a), int(b)), tuple(h.id for h in hs),
                                 (hs[0].rank, -max(h.weight for h in hs), hs[0].target),
                                 detail={"metric_positions": {h.id: (None if mp is None else mp.to_dict())
                                                              for h, mp in lst},
                                         "grid_editable": bool(g.editable),
                                         "grid_folded": bool(g.tempo_octave_folded),
                                         "metric_position": "measured" if (g.editable or g.tempo_octave_folded)
                                         else f"unknown (grid not measurable: {g.refusal})"}))
        self._jobs_base = id(st.base)
        return jobs, triaged

    def execute_regen(self, job: RegenJob, k: int) -> str:
        """ONE engine call (seed k) for a job; every still-unresolved target of its window is verified individually.
        Returns honoured | rejected | budget | fatal | nothing_left."""
        by_id = {h.id: h for h in self._live}
        tg = [by_id[t] for t in job.targets if t in by_id and t not in self.honoured]
        if not tg:
            return "nothing_left"
        st = self.state
        if self._jobs_base != id(st.base):             # an earlier window of this cue was accepted: re-derive
            job.window = self._window(st, st.inv(tg[0].target))
            self._jobs_base = id(st.base)
        a, b = job.window
        if not self.budget.can_call("repaint"):
            for h in tg:
                self._attempt(h, REPAINT, "rejected", R_GPU_BUDGET, budget=self.budget.to_dict()["budget"],
                              joint=[x.id for x in tg])
            return "budget"
        seed = stable_seed(self.opts.seed_base, "repaint", "+".join(job.targets), k + self.opts.seed_offset)
        try:
            y, info = self.regen("repaint", st.base, (a, b), self._purpose(tg[0]), seed)
        except Exception as ex:          # noqa: BLE001 - typed engine errors are recorded, never hidden
            code = getattr(getattr(ex, "code", None), "value", None) or ex.__class__.__name__
            self.budget.charge(0.0, "repaint")
            for h in tg:
                self._attempt(h, REPAINT, "failed", R_REPAINT_UNAVAILABLE if code == "UNSUPPORTED_TASK" else code,
                              seed=seed, joint=[x.id for x in tg])
            return "fatal" if code in _FATAL_ENGINE else "rejected"
        self.budget.charge(float(info.get("wall_s", 0.0)), "repaint")
        comp = composite(st.base, y, a, b)
        g = self._grid(st)
        chk = EV.repaint_continuity(st.base, comp, y, R, a, b, xfade=int(round(sc.REPAINT_CROSSFADE_MS / 1000 * R)),
                                    downbeats=g.downbeat_samples if g.editable else None)
        mono = comp.mean(axis=0)
        legacy = [_seam_metrics(mono, p) for p in (a, b)]
        seam_info = [None if s is None else {"loudness_db": round(s[0], 3), "spectral_db": round(s[1], 3)}
                     for s in legacy]
        common = {"seed": seed, "window_samples": [int(a), int(b)], "joint": [x.id for x in tg],
                  "continuity": EV.summary(chk), "seams": seam_info,
                  "seams_note": "100 ms seams vs the 64-position envelope: reported only, not gating (WP-25B RC1)"}
        if not chk["ok"]:
            for h in tg:
                self._attempt(h, REPAINT, "rejected", R_CONTINUITY, failed=list(chk["failed"]), **common)
            return "rejected"
        cand = st.copy()
        cand.base = comp
        self._render(cand)
        meas, unc = self._measure_detail(cand, self._live)
        landed = [h for h in tg if h.id in meas]
        lost = [hid for hid in self.honoured if hid not in meas and hid in by_id and by_id[hid].rank <= 1]
        if landed and not lost:
            cand.edits.append({"kind": "repaint", "hit_id": landed[0].id, "hit_ids": [h.id for h in landed],
                               "music_range_samples": [int(a), int(b)], "seed": seed,
                               "label": "AI generated" if info.get("ai_output") else "FIXTURE stub (not AI)",
                               "gpu": info, "seams": seam_info, "continuity": EV.summary(chk),
                               "composited_over_original": True, "listening_approval": "pending"})
            self._commit_many(cand, landed, REPAINT, meas, self._live)
            self._grid_cache = self._env_cache = None
            self._jobs_base = id(self.state.base)
            for h in tg:
                if h.id in self.honoured:
                    self._attempt(h, REPAINT, "honoured", **common)
                else:
                    self._attempt(h, REPAINT, "rejected", R_NO_EVENT_REPAINT, **common)
            return "honoured"
        for h in tg:
            if lost:
                why = f"{R_LOSES_HIT}: {', '.join(sorted(lost))}"
            elif h.id in unc:
                why = f"{R_NO_CONFIRMED}: {unc[h.id][1].reason}"
            else:
                why = R_NO_EVENT_REPAINT
            self._attempt(h, REPAINT, "rejected", why, **common)
        return "rejected"

    def abandon_regen(self, job: RegenJob, stop: str) -> None:
        """The GPU phase stopped before this job got (all) its calls: typed reason for each unresolved target."""
        code = {"yield_low": R_YIELD_LOW, "budget": R_GPU_BUDGET}.get(stop, R_REPAINT_UNAVAILABLE)
        for t in job.targets:
            h = next((x for x in self._live if x.id == t), None)
            if h is not None and t not in self.honoured:
                self._attempt(h, REPAINT, "rejected", code, stopped=stop,
                              why=f"GPU phase stopped ({stop}) before this window was (fully) tried; "
                                  f"stop rule {sc.REGEN_STOP_AFTER_REJECTIONS} consecutive rejected calls")

    # -------------------------------------------------------------------------------- outputs
    def stretch_stats(self) -> dict:
        if self.state.warp is None:
            return {"max_dev_pct": 0.0, "max_slew_pct": 0.0, "breakpoints": 0, "violations": 0,
                    "stretch_limit_pct": self.pol.stretch_limit * 100, "slew_limit_pct": self.pol.slew_limit * 100}
        ms, vs = self.state.warp
        r = np.diff(np.asarray(vs, dtype=np.float64)) / np.diff(np.asarray(ms, dtype=np.float64))
        slew = np.abs(r[1:] / r[:-1] - 1) if len(r) > 1 else np.zeros(0)
        return {"max_dev_pct": round(float(np.max(np.abs(r - 1))) * 100, 4),
                "max_slew_pct": round(float(slew.max()) * 100 if slew.size else 0.0, 4), "breakpoints": len(ms),
                "violations": len(check_warp(ms, vs, self.pol.stretch_limit, self.pol.slew_limit)),
                "stretch_limit_pct": self.pol.stretch_limit * 100, "slew_limit_pct": self.pol.slew_limit * 100,
                "warp_music": list(ms), "warp_video": list(vs)}

    def cue_report(self) -> dict:
        g = self._grid_cache[1] if self._grid_cache else None
        return {"cue_id": self.cue_id, "phase": dict(self.phase), "edits": list(self.state.edits),
                "bar_edits_used": self.state.bar_edits_used, "max_bar_edits": self.pol.max_bar_edits,
                "accents": [{"hit_id": a["hit_id"], "target_sample": a["target"], "kind": a["kind"],
                             "label": a["provenance"], "level_db": float(a.get("level_db", sc.ACCENT_LEVEL_DB)),
                             "verified": a.get("verified", True) is not False} for a in self.state.accents],
                "stretch": self.stretch_stats(),
                "grid": None if g is None else {"editable": g.editable, "refusal": g.refusal,
                                                "bpm": round(float(g.bpm), 3),
                                                "confidence": round(float(g.confidence), 4)},
                "grid_facts": self.grid_info, "placed_not_verified": sorted(self.placed_unverified),
                **({"regen": self.regen_report} if self.regen_report is not None else {}),
                "audio_sha256": _sha(self.state.music), "log": list(self.log)}


def _shift_start(base: np.ndarray, shift: int) -> np.ndarray:
    """Start trim (shift < 0, 5 ms raised-cosine fade-in) or silence pad (shift > 0); length kept (end padded with
    silence / trimmed)."""
    n = base.shape[1]
    if shift < 0:
        y = base[:, -shift:].copy()
        fz = min(int(round(E.START_FADE_MS / 1000 * R)), y.shape[1])
        y[:, :fz] *= np.sin((np.arange(fz) + 0.5) / fz * np.pi / 2) ** 2
        y = np.concatenate([y, np.zeros((base.shape[0], n - y.shape[1]))], axis=1)
    else:
        y = np.concatenate([np.zeros((base.shape[0], shift)), base], axis=1)[:, :n]
    return y


# ------------------------------------------------------------------------------------------------ phrase extension
def extend_phrase_with_context(base: np.ndarray, *, at_bar: int, n_bars: int, regen: Regen, budget: Budget,
                               gen_bpm: Optional[float], seed: int, out_len: Optional[int] = None) -> dict:
    """Context-conditioned phrase extension (design 6.3 last bullet): insert n placeholder bars at a measured downbeat
    (duplicate of the previous bars, arrange/edit.py), then regenerate exactly that region with both-side context
    (repaint, explicit mask) and composite the new window over the placeholder with crossfades. Continuity-checked
    by the same paired-null guards as REPAINT (arrange/evaluate.py; the 'unedited' reference is the placeholder the
    window replaces). Returns {"ok", "audio", "reason", "window", "info", "continuity"}."""
    g = E.measure_grid(base, R, expected_bpm=gen_bpm, expected_beats_per_bar=4)
    if not g.editable:
        return {"ok": False, "audio": None, "reason": R_BAR_INFEASIBLE, "detail": g.refusal}
    ins = E.insert_bars(base, R, g, at_bar, n_bars, source="repeat_previous_phrase",
                        out_len=out_len if out_len is not None else None)
    if not ins.ok:
        return {"ok": False, "audio": None, "reason": R_CONTINUITY if ins.reason == E.CONTINUITY_REJECTED
                else R_BAR_INFEASIBLE, "detail": ins.reason}
    placeholder = np.asarray(ins.audio, dtype=np.float64)
    a = int(g.downbeat_samples[at_bar])
    bar = int(g.downbeat_samples[at_bar] - g.downbeat_samples[at_bar - 1]) if at_bar >= 1 else int(R * 2)
    b = min(placeholder.shape[1], a + n_bars * bar)
    if not budget.can_call("repaint"):
        return {"ok": False, "audio": None, "reason": R_GPU_BUDGET, "window": [a, b]}
    y, info = regen("repaint", placeholder, (a, b), "phrase", seed)
    budget.charge(float(info.get("wall_s", 0.0)), "repaint")
    comp = composite(placeholder, y, a, b)
    gp = ins.grid if ins.grid is not None else g
    chk = EV.repaint_continuity(placeholder, comp, y, R, a, b, xfade=int(round(sc.REPAINT_CROSSFADE_MS / 1000 * R)),
                                downbeats=gp.downbeat_samples)
    if not chk["ok"]:
        return {"ok": False, "audio": None, "reason": R_CONTINUITY, "window": [a, b], "info": info,
                "continuity": EV.summary(chk)}
    return {"ok": True, "audio": comp, "reason": None, "window": [a, b], "info": info,
            "continuity": EV.summary(chk), "placeholder_log": {"op": ins.op, "status": ins.log.get("status")}}


# ------------------------------------------------------------------------------------------------ state persistence
def save_state(st: CueState, d: Path) -> dict:
    """Persist a cue's arrangement state (base audio + warp + accents) for later single-hit corrections."""
    import soundfile as sf
    d.mkdir(parents=True, exist_ok=True)
    sf.write(str(d / "base.wav"), st.base.T.astype(np.float32), R, subtype="FLOAT")
    acc = []
    for i, a in enumerate(st.accents):
        f = d / f"accent_{i:02d}.npy"
        np.save(f, np.asarray(a["accent"].audio, dtype=np.float64))
        ac = a["accent"]
        acc.append({"hit_id": a["hit_id"], "target": int(a["target"]), "kind": ac.kind,
                    "provenance": ac.provenance, "onset_index": int(ac.onset_index), "seed": ac.seed,
                    "params": ac.params, "file": f.name,
                    "level_db": float(a.get("level_db", sc.ACCENT_LEVEL_DB)),
                    "verified": a.get("verified", True) is not False})
    meta = {"anchors": {k: [int(v[0]), int(v[1])] for k, v in st.anchors.items()},
            "warp": None if st.warp is None else [list(map(int, st.warp[0])), list(map(int, st.warp[1]))],
            "accents": acc, "edits": st.edits, "bar_edits_used": st.bar_edits_used}
    (d / "state.json").write_text(json.dumps(meta, sort_keys=True, default=str), encoding="utf-8")
    return meta


def load_state(d: Path) -> CueState:
    import soundfile as sf
    y, sr = sf.read(str(d / "base.wav"), dtype="float64", always_2d=True)
    if sr != R:
        raise ValueError("stored arrangement state has an unexpected sample rate")
    meta = json.loads((d / "state.json").read_text(encoding="utf-8"))
    st = CueState(y.T.copy())
    st.anchors = {k: (int(v[0]), int(v[1])) for k, v in meta["anchors"].items()}
    st.warp = None if meta["warp"] is None else (tuple(meta["warp"][0]), tuple(meta["warp"][1]))
    for a in meta["accents"]:
        audio = np.load(d / a["file"])
        st.accents.append({"hit_id": a["hit_id"], "target": int(a["target"]), "kind": a["kind"],
                           "provenance": a["provenance"], "level_db": float(a.get("level_db", sc.ACCENT_LEVEL_DB)),
                           "verified": a.get("verified", True) is not False,
                           "accent": A.Accent(kind=a["kind"], provenance=a["provenance"], audio=audio,
                                              onset_index=int(a["onset_index"]), sample_rate=R, seed=a["seed"],
                                              params=a["params"])})
    st.edits = list(meta["edits"])
    st.bar_edits_used = int(meta["bar_edits_used"])
    return st


# ================================================================================================ project level (WP-21)
def _fps_of(sheet, asset: Optional[dict]) -> float:
    from ..sync.duration import parse_fps
    if sheet.fps:
        return float(parse_fps(sheet.fps))
    if asset and asset.get("fps_num"):
        return asset["fps_num"] / max(1, asset.get("fps_den") or 1)
    return 25.0


def preflight_project(sheet, settings, mode: str, fps: float, scenes: Sequence[dict] = ()) -> dict:
    """CPU-only grid planning + typed conflicts with computed alternatives for every cue, BEFORE any GPU work.
    Returns {"ok_for_gpu", "cues": [...], "plans": {cue_id: GridPlan dict}, "blocking_conflicts": [...]}."""
    from .grid import GridRequest, hits_from_models, preflight
    out = {"ok_for_gpu": True, "cues": [], "plans": {}, "blocking_conflicts": [], "conflicts": []}
    for cue in sorted(sheet.cues, key=lambda c: (c.start_us, c.idx)):
        hits = [h for h in sheet.hit_points if h.cue_id == cue.id]
        prior = cue.tempo_bpm or settings.tempo_bpm or 100.0
        prior = float(min(180.0, max(60.0, prior)))
        bounds = tuple(int(s["start_us"]) - cue.start_us for s in scenes
                       if cue.start_us < int(s["start_us"]) < cue.end_us)
        climax = settings.climax_us - cue.start_us if (settings.climax_us is not None and
                                                       cue.start_us <= settings.climax_us <= cue.end_us) else None
        req = GridRequest(cue_id=cue.id, duration_us=cue.end_us - cue.start_us,
                          hits=hits_from_models(hits, cue.start_us), mode=mode, fps=float(fps),
                          tempo_prior_bpm=prior, meters=tuple(sc.PLAN_METERS), scene_boundaries_us=bounds,
                          climax_us=climax)
        pf = preflight(req)
        d = pf.plan.to_dict()
        out["plans"][cue.id] = d
        blocking = [c.to_dict() for c in pf.blocking_conflicts]
        out["blocking_conflicts"] += blocking
        out["conflicts"] += [c.to_dict() for c in pf.conflicts]
        out["ok_for_gpu"] = out["ok_for_gpu"] and pf.ok_for_gpu
        out["cues"].append({"cue_id": cue.id, "ok_for_gpu": pf.ok_for_gpu, "gen_bpm": d["gen_bpm"],
                            "meter": d["meter"], "feasible": d["feasible"], "summary": pf.summary,
                            "blocking_conflicts": [c["id"] for c in blocking],
                            "resolution": d.get("resolution")})
    return out


def _alternatives(h: HitSpec, conflicts: Sequence[dict], mode: str, opts: dict) -> list:
    alts = []
    for c in conflicts:
        if h.id in c.get("hit_ids", []):
            alts.append({"source": "preflight", "conflict_id": c["id"], "code": c["code"],
                         "alternatives": c.get("alternatives", [])})
    if mode == "emotional":
        alts.append({"source": "arranger", "kind": "CHANGE_MODE", "description": "Emotional mode never forces hits; "
                     "use Scene Sync or Precision to target this hit (user action)"})
        return alts
    strategies = ["warp", "bar_edit"] + (["accent"] if h.accent_ok else []) + ["repaint"]
    alts.append({"source": "arranger", "kind": "REQUEST_CORRECTION", "strategies": strategies,
                 "description": "POST /projects/{id}/hits/{hit_id}/correct runs one more ladder pass for this hit "
                                "with neighbours locked"})
    if mode == "scene_sync" and not opts.get("accents"):
        alts.append({"source": "arranger", "kind": "ENABLE_ACCENTS", "description": "turn the accent layer on "
                     "(Scene Sync user toggle, default off)"})
    if h.hit_class == "mandatory":
        alts.append({"source": "arranger", "kind": "ALT_RECLASSIFY", "to": "preferred",
                     "description": "suggestion only; the arranger never changes a class"})
    return alts


def run_project(project_id: str, *, params: dict, adapter, takes_dir: Path, arr_root: Path,
                capabilities=None, job_id: Optional[str] = None, cancel=None, stage=None, actor: str = "job",
                kind: str = "arrange", correction: Optional[dict] = None, repaint_capabilities=None,
                repaint_probe_source: Optional[str] = None) -> dict:
    """vs.arrange / vs.correct_hit. See docs/VID_ARRANGEMENT_API.md for the contract.

    arrange: preflight (CPU) -> base takes on the grid when missing / requested (budgeted, MODEL_TEMPO_DRIFT check
    with at most one regeneration) -> per cue the mode ladder -> arranged takes selected (new revision only when the
    audio changed) + accent stem -> FINAL render through the export path -> every hit measured on it -> report.
    correct: same, but only the hit's cue is re-arranged, from the stored state of the current arrangement, with one
    ladder pass for that hit (strategy-restricted, fresh repaint seeds), neighbours locked by the acceptance rule."""
    import soundfile as sf
    from .. import generate, revisions, rights, store
    from ..cuesheet import validate_cuesheet
    from ..models import CueSheet, ProjectSettings, Take
    from ..planner import DEFAULT_MODEL, PRESETS, plan_context_repaint
    from . import report as RP

    def _stage(name, p):
        if cancel is not None and cancel.is_set():
            from ...l23.errors import ErrorCode, L23Error
            raise L23Error(ErrorCode.CANCELED, "job was cancelled")
        if stage:
            stage(name, p)

    proj = store.get_project(project_id)
    if proj is None:
        from ...l23.errors import ErrorCode, L23Error
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    rights.check_video_attestation(proj["video_id"], "generation", actor)
    mode = proj["mode"]
    settings = ProjectSettings.model_validate(proj["settings"])
    asset = store.get_video_asset(proj["video_id"])
    cur = revisions.current(project_id)
    sheet = CueSheet.model_validate(cur["cuesheet"])
    validate_cuesheet(sheet, mode)
    fps = _fps_of(sheet, asset)
    dur_us = sheet.duration_us or (asset or {}).get("duration_us") or max(c.end_us for c in sheet.cues)
    scenes = store.list_scenes(proj["video_id"])
    model = params.get("model") or DEFAULT_MODEL
    prev = None
    if kind == "correct":
        prev = RP.current_record(project_id, include_dir=True)
        if prev is None:
            from ...l23.errors import ErrorCode, L23Error
            raise L23Error(ErrorCode.INVALID_INPUT, "no current arrangement to correct", status=409,
                           hint="Run POST /projects/{id}/arrange first.")
        params = {**prev["plan"].get("params", {}), **params}
    _stage("preflight", 0.05)
    pre = preflight_project(sheet, settings, mode, fps, scenes)
    plans = pre["plans"]
    # ---- frozen BEFORE generation: hit classes (never changed by the arranger) and the dense-cut cluster treatments
    class_freeze = CL.class_snapshot(sheet.hit_points)
    cl_owner = params.get("cluster_treatments") or {}
    cluster_plans: dict = {}
    for cue in sorted(sheet.cues, key=lambda c: (c.start_us, c.idx)):
        cue_specs = hit_specs([h for h in sheet.hit_points if h.cue_id == cue.id], cue.start_us, mode, fps)
        cluster_plans[cue.id] = CL.plan_cue(cue_specs, cue.id, (plans.get(cue.id) or {}).get("gen_bpm"),
                                            [c for c in pre["conflicts"] if c["id"].startswith(cue.id + ".")],
                                            cl_owner if isinstance(cl_owner, dict) else {}, mode)
    all_cluster_plans = [p for ps in cluster_plans.values() for p in ps]
    known_clusters = {p.id for p in all_cluster_plans}
    cluster_meta = {"rules": CL.rules_dict(), "treatment_plan_sha256": CL.plan_hash(all_cluster_plans),
                    "owner_treatments": dict(cl_owner) if isinstance(cl_owner, dict) else {},
                    "ignored_owner_treatments": sorted(k for k in (cl_owner if isinstance(cl_owner, dict) else {})
                                                       if k not in known_clusters)}
    calls, wall = sc.gpu_budget(dur_us / 1e6)
    gb = params.get("gpu_budget") or {}
    budget = Budget(min(calls, int(gb.get("max_calls", calls))), min(wall, float(gb.get("max_wall_s", wall))))
    rp_mode, rp_strength = params.get("repaint_mode"), params.get("repaint_strength")
    if rp_mode is not None and rp_mode not in sc.REPAINT_MODES:
        from ...l23.errors import ErrorCode, L23Error
        raise L23Error(ErrorCode.INVALID_INPUT, f"repaint_mode must be one of {sc.REPAINT_MODES}")
    if rp_strength is not None:
        try:
            rp_strength = float(rp_strength)
        except (TypeError, ValueError):
            rp_strength = -1.0
        if not 0.0 <= rp_strength <= 1.0:
            from ...l23.errors import ErrorCode, L23Error
            raise L23Error(ErrorCode.INVALID_INPUT, "repaint_strength must be within 0..1")
    base_seed = int(params.get("base_seed", 12345))   # B040: seed family of the base takes (default = historical)
    arr_id = store.new_id()
    arr_dir = Path(arr_root) / arr_id
    arr_dir.mkdir(parents=True, exist_ok=True)
    tempo_checks: dict = {}
    gen_report = None
    caps = capabilities
    # repaint is the documented last resort: available only when a capability probe verified it for this model
    # (generation capabilities unchanged; the probe may come from VS_CAPABILITY_PROBE / the evidence default, jobs.py)
    rcaps = repaint_capabilities if repaint_capabilities is not None else caps
    repaint_ok = bool(rcaps is not None and rcaps.supports(model, "repaint"))
    repaint_probe = {"source": (repaint_probe_source or ("capabilities" if caps is not None else "none"))
                     if rcaps is not None else "none",
                     "probe_kind": getattr(rcaps, "source", "none") if rcaps is not None else "none",
                     "model": model, "repaint_ok": repaint_ok,
                     "probe_utc": (getattr(rcaps, "environment", {}) or {}).get("utc") if rcaps is not None else None,
                     "acceptance": "repaint result accepted only if the WP-13 event AND the WP-24 mix criterion "
                                   "confirm the hit AND the paired-null continuity guards pass (each seam vs the "
                                   "unedited take at the same position, level inside the window; WP-25B). The guards "
                                   "catch gross damage only (B032): listening approval still required",
                     "gpu_budgeted": True, "triage": "WP-25B package 1 (arrange/budget.py)",
                     "repaint_mode": rp_mode, "repaint_strength": rp_strength}

    # ---- base takes on the planned grid (budgeted)
    gen_mode = "none" if kind == "correct" else params.get("generate", "missing")
    if gen_mode not in ("none", "missing", "all"):
        gen_mode = "missing"
    want = [c.id for c in sheet.cues if not c.locked and (gen_mode == "all" or (gen_mode == "missing"
                                                                                  and not c.take_id))]
    if want:
        _stage("generate", 0.1)
        allowed = []
        for cid in want:
            if budget.calls + len(allowed) + 1 <= budget.max_calls:
                allowed.append(cid)
            else:
                budget.refused += 1
        # WP-25B reservation: generation (+ one drift regeneration per cue) is never consumed by repaint
        budget.reserve(len(allowed) * (1 + max(0, sc.DRIFT_REGEN_MAX)))
        if allowed:
            t0 = __import__("time").monotonic()
            gen_report = generate.run_generation(project_id, adapter=adapter, takes_dir=takes_dir, scope="cues",
                                                 cue_ids=allowed, capabilities=caps, actor=actor, cancel=cancel,
                                                 grid_plans=plans, model=model, base_seed=base_seed)
            budget.calls += int(gen_report.get("segments", len(allowed)))
            budget.wall_s += __import__("time").monotonic() - t0
            for cid in allowed:
                tempo_checks[cid] = _tempo_check(project_id, cid, plans.get(cid, {}), mode, budget, adapter,
                                                 takes_dir, caps, actor, cancel, plans, model, base_seed=base_seed)
        budget.release()                     # generation finished: nothing left to reserve
        cur = revisions.current(project_id)
        sheet = CueSheet.model_validate(cur["cuesheet"])

    # ---- AI accent library (explicit opt-in only, one engine call per project, budgeted)
    lib_cache: dict = {}

    def ai_library():
        if "lib" in lib_cache:
            return lib_cache["lib"]
        lib_cache["lib"] = []
        if not budget.can_call():
            lib_cache["error"] = R_GPU_BUDGET
            return []
        bpm = next((p.get("gen_bpm") for p in plans.values() if p.get("gen_bpm")), None)
        preset = PRESETS.get(model, PRESETS[DEFAULT_MODEL])
        req = {"task": "text2music", "caption": sc.AI_ACCENT_CAPTION, "bpm": bpm, "keyscale": "",
               "duration": sc.AI_ACCENT_STEM_S, "seed": stable_seed(project_id, "ai_accent"), "instrumental": True,
               "lyrics": "[Instrumental]", "dit": model, "steps": preset["steps"], "guidance": preset["guidance"],
               "purpose": "accent_stem"}
        try:
            y, info = generate.engine_call(project_id, req, adapter=adapter, out_dir=arr_dir / "engine", sr_out=R,
                                           actor=actor, tag="accent-stem")
        except Exception as ex:          # noqa: BLE001 - recorded, synthetic fallback stays available
            budget.charge(0.0)
            lib_cache["error"] = getattr(getattr(ex, "code", None), "value", ex.__class__.__name__)
            return []
        budget.charge(float(info.get("wall_s", 0.0)))
        lib, rep = A.slice_ai_stem(y, R)
        if not info.get("ai_output"):
            from dataclasses import replace as _rp
            lib = [_rp(a, provenance="FIXTURE stub one-shot (not AI)") for a in lib]
        lib_cache.update(lib=lib, slicer=rep, info=info)
        return lib

    # ---- per cue ladder
    cues = sorted(sheet.cues, key=lambda c: (c.start_us, c.idx))
    prev_cues = {c["cue_id"]: c for c in (prev["report"].get("cues", []) if prev else [])}
    focus_cue = None
    if correction:
        h0 = next((h for h in sheet.hit_points if h.id == correction["hit_id"]), None)
        if h0 is None:
            from ...l23.errors import ErrorCode, L23Error
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown hit id", status=404)
        focus_cue = h0.cue_id
    results: dict = {}
    fresh: dict = {}                     # cue_id -> Arranger that ran run_cpu here (cue order)
    specs_all: list = []
    missing: list = []
    step_out: dict = {}
    for i, cue in enumerate(cues):
        _stage(f"arrange.{i + 1}/{len(cues)}", 0.2 + 0.5 * i / max(1, len(cues)))
        specs = hit_specs([h for h in sheet.hit_points if h.cue_id == cue.id], cue.start_us, mode, fps)
        specs_all += specs
        if not cue.take_id:
            missing.append(cue.id)
            continue
        take = store.get_take(cue.take_id, include_path=True)
        src_id = take["params"].get("source_take_id") if take["params"].get("arranged") else take["id"]
        src = store.get_take(src_id, include_path=True) or take
        gp = plans.get(cue.id, {})
        meter = str(gp.get("meter") or "4/4")
        bpb = int(meter.split("/")[0]) if meter.split("/")[0].isdigit() else 4
        opts = ArrangeOptions(mode=mode, fps=fps, gen_bpm=gp.get("gen_bpm") or src["params"].get("bpm_requested"),
                              beats_per_bar=bpb,
                              accents_enabled=bool(params.get("accents")) or mode == "precision",
                              repaint_enabled=bool(params.get("repaint")),
                              ai_accents=bool(params.get("ai_accents")) and mode != "emotional",
                              seed_base=int(params.get("seed", 12345)), capabilities_repaint=repaint_ok,
                              repaint_mode=rp_mode, repaint_strength=rp_strength)
        if mode == "emotional":
            opts.accents_enabled = False
        opts.cluster_roles = CL.roles_for(cluster_plans.get(cue.id, []))
        for cp in cluster_plans.get(cue.id, []):
            g = cp.gesture
            if g and mode != "emotional":
                opts.phrase_gestures[g["resolution_hit_id"]] = A.render_figure(
                    g["figure"], R, pre_roll_s=g["pre_roll_s"], division_s=g["division_s"],
                    seed=stable_seed("phrase", cp.id), terminal=g["terminal"], tick_db=tuple(g["tick_db"]))

        def regen(kind_, src_audio, window, purpose, seed, _cue=cue, _gp=gp):
            req = plan_context_repaint(_cue, settings, mode, window_samples=window, sr=R,
                                       n_samples=int(src_audio.shape[1]), purpose=purpose, seed=seed, grid=_gp,
                                       model=model)
            if rp_mode is not None:                        # WP-25B: forwarded only when set (harness default else)
                req["repaint_mode"] = rp_mode
            if rp_strength is not None:
                req["repaint_strength"] = rp_strength
            return generate.engine_call(project_id, req, adapter=adapter, out_dir=arr_dir / "engine", sr_out=R,
                                        src_audio=src_audio, src_sr=R, actor=actor, tag=f"repaint-{_cue.idx}")

        blocking_ids = {c["id"] for c in pre["blocking_conflicts"]}
        conflicts = [{**c, "blocking": c["id"] in blocking_ids} for c in pre["conflicts"]
                     if c["id"].startswith(cue.id + ".")]
        pc = prev_cues.get(cue.id)
        if prev is not None and pc is not None:
            state = load_state(Path(prev["dir"]) / "cues" / pc["state_dir"])
            honoured = pc.get("honoured", {})
            if cue.id == focus_cue:
                opts.focus_hit, opts.strategy = correction["hit_id"], correction.get("strategy", "auto")
                opts.seed_offset = 1 + sum(1 for _ in _chain(prev))
                arr = Arranger(cue.id, state.base, R, opts, regen=regen, budget=budget, ai_library=ai_library,
                               preflight_conflicts=conflicts, state=state, honoured=honoured)
                arr.baseline = dict(pc.get("baseline", {}))
                base_keep = dict(arr.baseline)
                arr.run(specs, phase_align=False)
                arr.baseline = base_keep or arr.baseline
            else:
                arr = Arranger(cue.id, state.base, R, opts, regen=regen, budget=budget, ai_library=ai_library,
                               preflight_conflicts=conflicts, state=state, honoured=honoured)
                arr.outcomes = dict(pc.get("step_outcomes", {}))
                arr.baseline = dict(pc.get("baseline", {}))
                arr.phase = dict(pc.get("phase", {}))
                arr.grid_info = pc.get("grid_facts")
        else:
            y, sr = sf.read(src["audio_path"], dtype="float64", always_2d=True)
            arr = Arranger(cue.id, y, int(sr), opts, regen=regen, budget=budget, ai_library=ai_library,
                           preflight_conflicts=conflicts)
            arr.run_cpu(specs)                     # WP-25B: CPU steps of EVERY cue before any repaint call
            fresh[cue.id] = arr
        results[cue.id] = (arr, src, take)

    # ---- WP-25B GPU phase: triage, joint windows, round-robin over cues, early stop; then final cue measurement
    regen_report = None
    if fresh:
        _stage("regen", 0.7)
        if any(a._pending for a in fresh.values()):
            regen_report = run_regen_phase(fresh, budget)
        for a in fresh.values():
            a.finish()
    for cid, (arr, _s, _t) in results.items():
        step_out.update(arr.outcomes)

    # ---- arranged takes, accent stem, states
    _stage("store", 0.75)
    total = int(round(dur_us * R / 1e6))
    layer = np.zeros(total)
    cue_rows = []
    any_ai_take = False
    for cue in cues:
        if cue.id not in results:
            continue
        arr, src, take = results[cue.id]
        y = arr.state.music
        sha = _sha(y)
        any_ai_take = any_ai_take or bool(src["params"].get("ai_output"))
        if take["params"].get("arranged") and take["params"].get("audio_sha256") == sha:
            tid = take["id"]
        else:
            from ..generate import _commit_cue, safe_name
            path = Path(takes_dir) / f"{safe_name('arr', project_id[:8], cue.id, sha[:12])}.wav"
            Path(takes_dir).mkdir(parents=True, exist_ok=True)
            sf.write(str(path), y.T.astype(np.float32), R, subtype="FLOAT")
            label = "edit of AI take" if src["params"].get("ai_output") else "FIXTURE stub arrangement (not AI)"
            t = Take(id=store.new_id(), cue_id=cue.id, project_id=project_id, audio_path=str(path), sample_rate=R,
                     duration_samples=int(y.shape[1]), ace_task=src["ace_task"], ace_model=src["ace_model"],
                     params={"arranged": True, "source_take_id": src["id"], "label": label, "audio_sha256": sha,
                             "ai_output": bool(src["params"].get("ai_output")),
                             "fixture": not bool(src["params"].get("ai_output")),
                             "arrangement_id": arr_id, "edits": [e["kind"] for e in arr.state.edits],
                             "bpm_requested": arr.opts.gen_bpm, "bpm_measured": src["params"].get("bpm_measured"),
                             "adapter": src["params"].get("adapter", "")},
                     seed=src.get("seed"), created_at=store.now_iso())
            tid = store.insert_take(t)["id"]
            _commit_cue(project_id, cue.id, "take.select", {"cue_id": cue.id, "take_id": tid, "arranged": True},
                        {"take_id": tid, "gen_status": "done", "take_ids": (lambda ids, x=tid: [*ids, x])}, actor)
        off = int(round(cue.start_us * R / 1e6))
        lay = arr.state.layer if arr.state.layer is not None else np.zeros(arr.state.n)
        k = max(0, min(lay.size, total - off))
        layer[off:off + k] += lay[:k]
        sdir = generate.safe_name(cue.id) + f"_{cue.idx}"
        save_state(arr.state, arr_dir / "cues" / sdir)
        cr = arr.cue_report()
        cr.update({"state_dir": sdir, "source_take_id": src["id"], "arranged_take_id": tid,
                   "gen_bpm": arr.opts.gen_bpm, "meter": plans.get(cue.id, {}).get("meter"),
                   "honoured": arr.honoured, "step_outcomes": arr.outcomes, "baseline": arr.baseline,
                   "tempo_check": tempo_checks.get(cue.id), "start_us": cue.start_us, "end_us": cue.end_us,
                   "preflight": next((c for c in pre["cues"] if c["cue_id"] == cue.id), None),
                   "corrected": cue.id == focus_cue})
        cue_rows.append(cr)
    has_layer = bool(np.any(layer))
    if has_layer:
        sf.write(str(arr_dir / "accents.wav"), layer.astype(np.float32), R, subtype="FLOAT")
    revision_id = revisions.current(project_id)["revision_id"]
    accent_label = ("synthetic accent" if not any(a.get("label") != A.PROVENANCE_SYNTH for c in cue_rows
                                                  for a in c["accents"]) else "accent layer (mixed provenance)")
    plan_blob = {"plans": plans, "preflight": {k: pre[k] for k in ("ok_for_gpu", "cues", "blocking_conflicts")},
                 "params": {k: v for k, v in params.items() if k in ("accents", "repaint", "ai_accents", "generate",
                                                                     "seed", "model", "gpu_budget", "repaint_mode",
                                                                     "repaint_strength", "cluster_treatments", "base_seed")}}
    rec = RP.save_record(arr_id=arr_id, project_id=project_id, revision_id=revision_id,
                         parent_id=prev["id"] if prev else None, job_id=job_id, kind=kind, status="verifying",
                         mode=mode, plan=plan_blob, report={"accent_label": accent_label, "base_seed": base_seed},
                         directory=arr_dir)
    try:
        _stage("final_render", 0.85)
        from ..jobs import render_project
        if results:
            sr_, _sheet, _p, _a = render_project(project_id, preview=False, actor=actor, purpose="generation",
                                                 arrangement=RP.render_arrangement(project_id, rec_override=rec["id"]))
            measured_on = "final_render"
        else:                    # no cue has a take (e.g. budget refused every generation): nothing to render or claim
            from types import SimpleNamespace
            sr_ = SimpleNamespace(audio=np.zeros((total, 2)), sample_rate=R)
            measured_on = "none (no take)"
        _stage("verify", 0.95)
        alts = {h.id: _alternatives(h, pre["conflicts"], mode, params) for h in specs_all}
        rows = RP.final_hits(sr_.audio, sr_.sample_rate, specs_all, step_out, mode=mode, fps=fps,
                             baseline={k: v for c in cue_rows for k, v in c["baseline"].items()},
                             alternatives=alts, cue_start_us={c.id: c.start_us for c in cues},
                             missing_cues=missing)
        for r in rows:
            if r["status"] == HONOURED:
                r["alternatives"] = []
            elif r["status"] == PLACED_NOT_VERIFIED:
                r["alternatives"] = r["alternatives"] + RP.unverified_alternatives(r, mode)
        CL.annotate_rows(rows, all_cluster_plans)
        class_check = CL.verify_class_snapshot(class_freeze, rows)
        agg = RP.aggregates(rows, mode)
        tols = [r["tolerance_ms"] for r in rows if r["status"] != EXCLUDED_BY_MODE] or [40.0]
        chance = RP.chance_level(sr_.audio, sr_.sample_rate, float(np.median(tols)),
                                 sc.policy_for(mode).min_hit_confidence, confirm=bool(results))
        resolution = _resolution(sr_.audio, sr_.sample_rate, plans, cues, dur_us)
        report = {
            "schema_version": RP.REPORT_SCHEMA_VERSION, "arrangement_id": arr_id, "project_id": project_id,
            "revision_id": revision_id, "job_id": job_id, "kind": kind, "mode": mode,
            "config_hash": sc.config_hash(), "measured_on": measured_on, "sample_rate": int(sr_.sample_rate),
            "detector": "sync.events (WP-13), independent of the planner", "fps": fps,
            "confirmation": {"criterion": CF.CRITERION, "criterion_accent": CF.CRITERION_ACCENT,
                             "params": {**sc.confirm_dict(),
                                        "accent_min_over_context_db": CF.ACCENT_MIN_OVER_CONTEXT_DB},
                             "rule": "HONOURED only if the WP-13 event AND the WP-24 criterion confirm the hit on the "
                                     "final render (an inserted accent must also not be below the surrounding music, "
                                     "B029, and its step must hold against the music of the preceding "
                                     f"{sc.CONFIRM_ACCENT_PRE_GUARD_MS:g} ms guard + window, B034); otherwise "
                                     "PLACED_NOT_VERIFIED (typed reason) or UNRESOLVED"},
            "frame_ms": round(1000.0 / fps, 4), "ladder": list(sc.LADDERS[mode]),
            "options": {"accents": mode == "precision" or (mode == "scene_sync" and bool(params.get("accents"))),
                        "repaint": mode == "precision" or (mode == "scene_sync" and bool(params.get("repaint"))),
                        "ai_accents": mode != "emotional" and bool(params.get("ai_accents")),
                        "repaint_verified_by_probe": repaint_ok, "repaint_probe": repaint_probe,
                        "generate": gen_mode,
                        "requested": {k: bool(params.get(k)) for k in ("accents", "repaint", "ai_accents")}},
            "correction": correction, "hits": rows, "aggregates": agg,
            "baseline": RP.baseline_aggregates(rows), "chance_level": chance, "cues": cue_rows,
            "conflicts": pre["conflicts"], "preflight": plan_blob["preflight"], "gpu": budget.to_dict(),
            "regen": regen_report,
            "generation": None if gen_report is None else {k: gen_report.get(k) for k in (
                "status", "error_code", "segments", "ai_output_takes", "fixture_takes", "adapter")},
            "ai_accent_library": {k: v for k, v in lib_cache.items() if k != "lib"} | (
                {"one_shots": len(lib_cache["lib"])} if "lib" in lib_cache else {}),
            "accent_layer": has_layer, "accent_label": accent_label, "base_seed": base_seed, "resolution": resolution,
            "labels": {"fixture": not any_ai_take, "ai_output_takes": any_ai_take,
                       "adapter": getattr(adapter, "label", "")},
            "continuity": {"listening_approval": "pending",
                           "note": "musical continuity and accent naturalness need independent listening"},
            "missing_takes": missing, "created_at": store.now_iso(),
            "clusters": CL.report_block(all_cluster_plans, rows), "cluster_policy": cluster_meta,
            "class_freeze": {k: class_freeze[k] for k in ("taken", "sha256", "counts")} | {"post_check": class_check}}
        gate_un = [r["hit_id"] for r in rows if r["hit_class"] == "mandatory" and r["status"] != HONOURED]
        report["export_gate"] = {"blocked": bool(gate_un) or not class_check["ok"], "unresolved_mandatory": gate_un,
                                 **({} if class_check["ok"] else {"class_freeze_violation": class_check["mismatches"]})}
        RP.update_record(arr_id, status="done", report=report)
    except BaseException:
        RP.update_record(arr_id, status="failed")
        raise
    return {"arrangement_id": arr_id, "revision_id": revision_id, "kind": kind, "mode": mode,
            "aggregates": agg, "gpu": budget.to_dict(), "export_gate": report["export_gate"],
            "preflight": {"ok_for_gpu": pre["ok_for_gpu"], "blocking_conflicts": [c["id"] for c in
                                                                                  pre["blocking_conflicts"]]},
            "labels": report["labels"], "chance_level": chance}


def _chain(rec):
    """Ids of the arrangement chain (record and its parents) for fresh correction seeds."""
    from . import report as RP
    seen = set()
    while rec is not None and rec["id"] not in seen:
        seen.add(rec["id"])
        yield rec["id"]
        rec = RP.get_record(rec["parent_id"]) if rec.get("parent_id") else None


def _tempo_check(project_id, cue_id, plan, mode, budget, adapter, takes_dir, caps, actor, cancel, plans, model, base_seed=12345):
    """MODEL_TEMPO_DRIFT: measured take tempo vs gen_bpm beyond the mode's stretch limit (octave-folded) or beat
    confidence < 0.3 -> ONE regeneration with a new seed when the budget allows; the better take stays selected."""
    import soundfile as sf
    from .. import generate, revisions, store
    gen = plan.get("gen_bpm")
    if not gen:
        return {"checked": False, "why": "no planned tempo"}

    def meas(tid):
        t = store.get_take(tid, include_path=True)
        y, sr = sf.read(t["audio_path"], dtype="float64", always_2d=True)
        an = detect_events(y.T, int(sr))
        d = min(abs(an.bpm * f / gen - 1) for f in (1.0, 2.0, 0.5)) if an.bpm else 1.0
        return {"take_id": tid, "bpm_measured": round(float(an.bpm), 3), "beat_confidence":
                round(float(an.beat_confidence), 4), "drift": round(float(d), 5)}
    cue = next(c for c in revisions.current(project_id)["cuesheet"]["cues"] if c["id"] == cue_id)
    if not cue.get("take_id"):
        return {"checked": False, "why": "no take"}
    first = meas(cue["take_id"])
    lim = sc.policy_for(mode).stretch_limit
    out = {"checked": True, "gen_bpm": gen, "first": first, "limit": lim, "regenerated": False}
    if first["drift"] <= lim and first["beat_confidence"] >= 0.3:
        out["status"] = "ok"
        return out
    out["status"] = "MODEL_TEMPO_DRIFT"
    if sc.DRIFT_REGEN_MAX < 1 or not budget.can_call():
        out["regen_skipped"] = R_GPU_BUDGET if sc.DRIFT_REGEN_MAX >= 1 else "disabled"
        return out
    import time as _t
    t0 = _t.monotonic()
    rep = generate.regenerate_cue(project_id, cue_id, adapter=adapter, takes_dir=takes_dir, capabilities=caps,
                                  actor=actor, cancel=cancel, grid_plans=plans, model=model, base_seed=base_seed)
    budget.calls += int(rep.get("segments", 1))
    budget.wall_s += _t.monotonic() - t0
    cue2 = next(c for c in revisions.current(project_id)["cuesheet"]["cues"] if c["id"] == cue_id)
    second = meas(cue2["take_id"]) if cue2.get("take_id") else None
    out.update(regenerated=True, second=second)
    if second is not None and (second["drift"], -second["beat_confidence"]) > (first["drift"],
                                                                               -first["beat_confidence"]):
        generate.select_take(project_id, cue_id, first["take_id"], actor)
        out["kept"] = "first"
    else:
        out["kept"] = "second"
    return out


def _resolution(audio, sr: int, plans: dict, cues, dur_us: int) -> dict:
    """Musical resolution at the final frame: the planned resolution bar line of the last cue (grid plan) and the
    confident event measured nearest the video end on the final render (information; the ending style still
    applies)."""
    if not cues:
        return {}
    last = cues[-1]
    p = (plans.get(last.id) or {}).get("resolution")
    a = np.asarray(audio, dtype=np.float64)
    mono = a.mean(axis=1) if a.ndim == 2 and a.shape[0] > a.shape[1] else (a.mean(axis=0) if a.ndim == 2 else a)
    tail = int(min(mono.size, 4 * sr))
    ev = detect_events(mono[mono.size - tail:], sr, track_beats=False).events
    end_s = dur_us / 1e6
    best = None
    for e in ev:
        if e.confidence >= 0.5:
            t = (mono.size - tail + e.sample) / sr
            if best is None or abs(t - end_s) < abs(best - end_s):
                best = t
    return {"cue_id": last.id, "planned": p, "video_end_us": int(dur_us),
            "last_confident_event_before_end_ms": None if best is None else round((best - end_s) * 1000, 3)}
