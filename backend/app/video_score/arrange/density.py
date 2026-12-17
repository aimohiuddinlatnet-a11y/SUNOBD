"""WP-17 transition importance, per-transition recipe scoring and visual -> musical density / tempo prior.

docs/VID_PRECISION_DESIGN.md section 4.1. Pure functions, CPU only, deterministic, no I/O. Scenes and hits are read by
attribute (models.SceneSegment / models.HitPoint or any object with the same fields), so this module has no storage or
pydantic dependency.

Definitions (explicit, so UI / reports can show the same numbers):
  * Transition importance I = 0.4*boundary_conf + 0.3*|delta intensity| + 0.2*motion_peak_norm + 0.1*user_flag,
    clamped to [0, 1]; a user MANDATORY hit on the transition sets I = 1.
  * A transition is MAJOR when I >= MAJOR_THRESHOLD[mode].
  * Visual density of a window = cuts per second + normalised motion (0..1).
  * Musical density classes (target events per bar): sparse <= 1, moderate 2-4, driving >= 8.
  * Events-per-minute cap = events_per_bar_cap * bpm / beats_per_bar.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

MODES = ("emotional", "scene_sync", "precision")
RECIPES = ("cut_hit", "cut_change", "dissolve_swell", "fade_out_in", "hold")
EMOTIONAL_RECIPES = ("cut_change", "dissolve_swell", "fade_out_in", "hold")
MAJOR_THRESHOLD = {"emotional": 0.7, "scene_sync": 0.5, "precision": 0.4}

DENSITY_CLASSES = ("sparse", "moderate", "driving")
VISUAL_DENSITY_EDGES = (0.35, 0.9)            # vd < 0.35 sparse, < 0.9 moderate, else driving
EVENTS_PER_BAR_CAP = {"sparse": 1, "moderate": 4, "driving": 8}
MUSIC_DENSITY_EDGES = (1.5, 6.0)              # measured events/bar: < 1.5 sparse, < 6 moderate, else driving
BPM_PRIOR = {"sparse": (72, 60, 88), "moderate": (100, 84, 124), "driving": (132, 112, 164)}  # (bpm, lo, hi)
INTENSITY_BPM_SPAN = 16                       # bpm shift = round(16 * (intensity - 0.5)), clamped to [lo, hi]
BEATS_PER_BAR = {"4/4": 4, "3/4": 3, "6/8": 2}
CAPTION_HINT = {
    "sparse": "sparse sustained strings, long notes, few rhythmic events",
    "moderate": "steady pulse, moderate rhythmic motion",
    "driving": "driving staccato ostinato with percussion",
}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown scoring mode {mode!r}; expected one of {MODES}")


# ---------------------------------------------------------------- transitions -------------------------------------
@dataclass(frozen=True)
class Transition:
    t_us: int
    boundary_type: str = "cut"            # cut | fade | dissolve
    boundary_conf: float = 1.0
    intensity_delta: float = 0.0          # signed (next scene - previous scene), 0..1 scale
    motion_peak_norm: float = 0.0         # 0..1
    user_flag: bool = False
    hit_class: Optional[str] = None       # class of a hit placed on this transition, if any
    scene_idx: Optional[int] = None


def transition_importance(tr: Transition) -> float:
    if tr.hit_class == "mandatory":
        return 1.0
    i = (0.4 * _clamp(tr.boundary_conf) + 0.3 * _clamp(abs(tr.intensity_delta)) + 0.2 * _clamp(tr.motion_peak_norm)
         + 0.1 * (1.0 if tr.user_flag else 0.0))
    return round(_clamp(i), 6)


@dataclass(frozen=True)
class RecipeScore:
    recipe: str
    score: float
    reason: str


def score_recipes(tr: Transition, mode: str) -> tuple[RecipeScore, ...]:
    """Score every recipe for one transition (explicit table, highest first; ties in RECIPES order).

    cut:      cut_hit = 0.7*I + 0.3*rise (+0.1 Precision, -0.05 Scene Sync); cut_change = 0.25 + 0.45*I*(1 - rise)
    dissolve: dissolve_swell = 0.9; fade: fade_out_in = 0.9 (other recipes for these types: cut_change 0.3*I)
    any:      hold = 0.8*(1 - I)
    rise = clamp(intensity_delta, 0, 1). Emotional never scores cut_hit (score 0, reason excluded_by_mode)."""
    _check_mode(mode)
    i = transition_importance(tr)
    rise = _clamp(tr.intensity_delta)
    bt = tr.boundary_type
    out = []
    for r in RECIPES:
        if r == "cut_hit":
            if mode == "emotional":
                s, why = 0.0, "excluded_by_mode"
            elif bt == "cut":
                s = 0.7 * i + 0.3 * rise + (0.1 if mode == "precision" else -0.05 if mode == "scene_sync" else 0.0)
                why = "cut accent on downbeat"
            else:
                s, why = 0.0, f"not a cut ({bt})"
        elif r == "cut_change":
            s = 0.25 + 0.45 * i * (1.0 - rise) if bt == "cut" else 0.3 * i
            why = "new phrase, no accent"
        elif r == "dissolve_swell":
            s, why = (0.9, "swell over dissolve into downbeat") if bt == "dissolve" else (0.0, f"not a dissolve ({bt})")
        elif r == "fade_out_in":
            s, why = (0.9, "diminuendo, phrase end, new cue") if bt == "fade" else (0.0, f"not a fade ({bt})")
        else:
            s, why = 0.8 * (1.0 - i), "music continues"
        out.append(RecipeScore(r, round(_clamp(s), 6), why))
    order = {r: k for k, r in enumerate(RECIPES)}
    return tuple(sorted(out, key=lambda x: (-x.score, order[x.recipe])))


@dataclass(frozen=True)
class TransitionPlan:
    t_us: int
    importance: float
    major: bool
    recipe: str
    scores: tuple[RecipeScore, ...]
    scene_idx: Optional[int] = None

    def to_dict(self) -> dict:
        return {"t_us": self.t_us, "importance": self.importance, "major": self.major, "recipe": self.recipe,
                "scene_idx": self.scene_idx, "scores": [{"recipe": s.recipe, "score": s.score, "reason": s.reason}
                                                         for s in self.scores]}


def plan_transitions(transitions: Iterable[Transition], mode: str) -> tuple[TransitionPlan, ...]:
    _check_mode(mode)
    out = []
    for tr in sorted(transitions, key=lambda x: x.t_us):
        sc = score_recipes(tr, mode)
        i = transition_importance(tr)
        out.append(TransitionPlan(tr.t_us, i, i >= MAJOR_THRESHOLD[mode], sc[0].recipe, sc, tr.scene_idx))
    return tuple(out)


def transitions_from_scenes(scenes: Sequence, *, user_flag_us: Iterable[int] = (),
                            hit_class_at_us: Optional[dict] = None) -> tuple[Transition, ...]:
    """One Transition per scene start after the first (boundary_type start/end are not transitions).

    intensity_delta = vlm_intensity(scene) - vlm_intensity(previous) when both are known, else 0.
    motion_peak_norm = motion_peak / max(motion_peak over the given scenes) (0 when unknown)."""
    sc = sorted(scenes, key=lambda s: s.start_us)
    peaks = [float(getattr(s, "motion_peak", None) or 0.0) for s in sc]
    pmax = max(peaks) if peaks else 0.0
    flags = set(int(x) for x in user_flag_us)
    classes = hit_class_at_us or {}
    out = []
    for k in range(1, len(sc)):
        s, prev = sc[k], sc[k - 1]
        bt = getattr(s, "boundary_type", "cut")
        if bt in ("start", "end"):
            continue
        a, b = getattr(prev, "vlm_intensity", None), getattr(s, "vlm_intensity", None)
        delta = (float(b) - float(a)) if (a is not None and b is not None) else 0.0
        out.append(Transition(int(s.start_us), bt, float(getattr(s, "boundary_conf", 1.0)), delta,
                              (peaks[k] / pmax) if pmax > 0 else 0.0, int(s.start_us) in flags,
                              classes.get(int(s.start_us)), getattr(s, "idx", k)))
    return tuple(out)


# ---------------------------------------------------------------- density -----------------------------------------
@dataclass(frozen=True)
class TempoPrior:
    bpm: int
    lo: int
    hi: int
    meter: str
    density_class: str
    events_per_bar_cap: int
    events_per_minute_cap: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class DensityEstimate:
    start_us: int
    end_us: int
    cuts_per_s: float
    motion_norm: float
    visual_density: float
    density_class: str
    tempo_prior: TempoPrior
    caption_hint: str

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["tempo_prior"] = self.tempo_prior.to_dict()
        return d


def visual_density(cuts_per_s: float, motion_norm: float) -> float:
    return round(max(0.0, float(cuts_per_s)) + _clamp(float(motion_norm)), 6)


def density_class_of(vd: float) -> str:
    return "sparse" if vd < VISUAL_DENSITY_EDGES[0] else "moderate" if vd < VISUAL_DENSITY_EDGES[1] else "driving"


def tempo_prior(density_class: str, intensity: float = 0.5, meter: str = "4/4") -> TempoPrior:
    if density_class not in BPM_PRIOR:
        raise ValueError(f"unknown density class {density_class!r}")
    if meter not in BEATS_PER_BAR:
        raise ValueError(f"unknown meter {meter!r}")
    base, lo, hi = BPM_PRIOR[density_class]
    bpm = int(min(hi, max(lo, base + round(INTENSITY_BPM_SPAN * (_clamp(intensity) - 0.5)))))
    cap = EVENTS_PER_BAR_CAP[density_class]
    return TempoPrior(bpm, lo, hi, meter, density_class, cap, round(cap * bpm / BEATS_PER_BAR[meter], 6))


def estimate_density(scenes: Sequence, start_us: int, end_us: int, *, motion_scale: Optional[float] = None,
                     intensity: Optional[float] = None, meter: str = "4/4") -> DensityEstimate:
    """Visual density of the window [start_us, end_us) -> musical density class and BPM prior.

    cuts/s = scene starts strictly inside the window / window length; motion_norm = time-weighted mean motion_mean of
    the overlapping scenes / motion_scale (default: max motion_peak, else max motion_mean, over the given scenes)."""
    if end_us <= start_us:
        raise ValueError("density window must have positive length")
    length_s = (end_us - start_us) / 1e6
    cuts = sum(1 for s in scenes if start_us < s.start_us < end_us
               and getattr(s, "boundary_type", "cut") not in ("start", "end"))
    if motion_scale is None:
        vals = [float(getattr(s, "motion_peak", None) or 0.0) for s in scenes]
        if not any(vals):
            vals = [float(getattr(s, "motion_mean", None) or 0.0) for s in scenes]
        motion_scale = max(vals) if vals else 0.0
    acc = wsum = 0.0
    for s in scenes:
        ov = min(end_us, s.end_us) - max(start_us, s.start_us)
        if ov > 0:
            acc += ov * float(getattr(s, "motion_mean", None) or 0.0)
            wsum += ov
    mn = _clamp((acc / wsum) / motion_scale) if (wsum > 0 and motion_scale and motion_scale > 0) else 0.0
    if intensity is None:
        ints = [(min(end_us, s.end_us) - max(start_us, s.start_us), getattr(s, "vlm_intensity", None)) for s in scenes]
        ints = [(w, float(v)) for w, v in ints if w > 0 and v is not None]
        intensity = (sum(w * v for w, v in ints) / sum(w for w, _ in ints)) if ints else 0.5
    cps = cuts / length_s
    vd = visual_density(cps, mn)
    cls = density_class_of(vd)
    return DensityEstimate(int(start_us), int(end_us), round(cps, 6), round(mn, 6), vd, cls,
                           tempo_prior(cls, intensity, meter), CAPTION_HINT[cls])


def music_density_class(events_per_bar: float) -> str:
    e = float(events_per_bar)
    return "sparse" if e < MUSIC_DENSITY_EDGES[0] else "moderate" if e < MUSIC_DENSITY_EDGES[1] else "driving"


def density_mismatch(target_class: str, measured_events_per_bar: float, mode: str) -> dict:
    """Measured music density (confident detector events per bar) vs the planned class. A mismatch of more than one
    class suggests regeneration; the suggestion is never automatic in Emotional mode (only reported)."""
    _check_mode(mode)
    measured = music_density_class(measured_events_per_bar)
    gap = abs(DENSITY_CLASSES.index(measured) - DENSITY_CLASSES.index(target_class))
    return {"target_class": target_class, "measured_class": measured,
            "measured_events_per_bar": float(measured_events_per_bar), "class_distance": gap,
            "suggest_regeneration": gap > 1, "automatic": bool(gap > 1 and mode != "emotional")}
