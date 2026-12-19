"""ACE-Step request planner for a cue sheet (docs/VID_ARCHITECTURE.md section 6 and 8). Pure: no GPU, no DB, no I/O
except reading the optional capability-probe JSON.

Plan = ordered list of Segment plans. One segment is one ACE-Step call. A cue normally maps to one segment; a cue
longer than `max_segment_s` (default 60 s) is split into beat-aligned parts (join points on bar lines of the planned
BPM), which `generate.py` joins with an equal-power crossfade into ONE take per cue. A 180 s project therefore always
yields segments that cover the full duration (VID-043); the exact output length is the sync layer's job (it trims or
pads to the sample), the planner states the target in samples (`target_samples`) and asks the model for
cue length + 4 s tail pad (floor 10 s, ceiling 600 s).

Continuity strategy for segments after the first (VID-038), in order:
  1. always: same bpm and key metadata and a deterministic seed family (identical `bpm` / `keyscale` on all cues).
  2. `cover` of the previous cue's *generated* take (last `tail_s` seconds, strength ~0.4) ONLY if the capability probe
     for the chosen model says cover works. Source audio is never the user's video audio (no code path for that).
  3. otherwise independent `text2music` with matching bpm/key, joined by a beat-matched crossfade. This fallback is
     explicit: the segment plan carries `continuity.strategy = "text2music_crossfade"` and `continuity.reason`.
If a planned cover call later fails at run time, generate.py repeats the segment as text2music and records
`continuity_fallback` in the take params (never silent).
An unprobed model counts as "cover unsupported" (the probe report is the only thing that enables cover).
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..l23.errors import ErrorCode, L23Error
from .cuesheet import map_controls
from .models import Cue, CueSheet, ProjectSettings

OUTPUT_SR = 48000
TAIL_PAD_S = 4.0
MIN_DURATION_S = 10.0
MAX_DURATION_S = 600.0
DEFAULT_MAX_SEGMENT_S = 60.0
COVER_STRENGTH = 0.4
COVER_TAIL_S = 12.0
CONTINUE_TAIL_S = 10.0
TASKS = ("text2music", "cover", "repaint")
DEFAULT_MODEL = "acestep-v15-turbo"
# Sampling presets per DiT folder. Only the turbo preset has been exercised in this repo (scripts/l23_generate.py
# defaults); the others are labelled "unverified" in the plan until a real run records them.
PRESETS = {
    "acestep-v15-turbo": {"steps": 8, "guidance": 1.0, "verified": True},
    "acestep-v15-xl-turbo": {"steps": 8, "guidance": 1.0, "verified": False},
    "acestep-v15-xl-sft": {"steps": 50, "guidance": 7.0, "verified": False},
}


def _bad(msg: str) -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, msg)


# --- capability probe report -----------------------------------------------------------------------------------
@dataclass
class Capabilities:
    """{model: {task: bool}} from scripts/vid_probe_tasks.py; `source` is "probe" or "none" (nothing probed)."""
    models: dict = field(default_factory=dict)
    source: str = "none"
    environment: dict = field(default_factory=dict)

    def supports(self, model: str, task: str) -> bool:
        if task == "text2music":
            return True  # the base task; its real success is recorded per take
        return bool(self.models.get(model, {}).get(task, False))


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]      # source/backend/app/video_score -> workspace root


def resolve_repaint_probe(explicit: Optional[str] = None) -> tuple[Optional[Path], str]:
    """Capability-probe file for the arranger's REPAINT step (WP-24 item 3) and a log-safe label of where it came from
    (never a path). Order: explicit (jobs.config / VS_CAPABILITIES, the generation probe) -> env
    scoring_config.REPAINT_PROBE_ENV -> scoring_config.REPAINT_PROBE_DEFAULT under the workspace root, ONLY when that
    file exists. (None, "none") when nothing is found: repaint then stays REPAINT_UNAVAILABLE."""
    import os
    from . import scoring_config as sc
    if explicit:
        return Path(explicit), "config"
    env = os.environ.get(sc.REPAINT_PROBE_ENV)
    if env:
        return Path(env), "env:" + sc.REPAINT_PROBE_ENV
    d = WORKSPACE_ROOT / sc.REPAINT_PROBE_DEFAULT
    if d.is_file():
        return d, "default:" + sc.REPAINT_PROBE_DEFAULT
    return None, "none"


def load_capabilities(path: Optional[str | Path]) -> Capabilities:
    """Read the probe JSON. Missing or malformed file -> no capabilities (cover/repaint off), never an exception."""
    if not path:
        return Capabilities()
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        models = {}
        for m, tasks in d["models"].items():
            models[str(m)] = {t: bool(isinstance(r, dict) and r.get("ok")) for t, r in tasks.items() if t in TASKS}
        return Capabilities(models, "probe", dict(d.get("environment", {})))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Capabilities()


# --- plan objects ----------------------------------------------------------------------------------------------
@dataclass
class SegmentPlan:
    segment_id: str
    cue_id: str
    part: int
    parts: int
    start_us: int                 # position of this part inside the video
    end_us: int
    requested_duration_s: float   # what ACE-Step is asked to render (includes tail pad and the 10 s floor)
    target_samples: int           # exact length the sync layer must deliver for this segment at OUTPUT_SR
    task: str
    model: str
    seed: int
    steps: int
    guidance: float
    caption: str
    lyrics: str
    instrumental: bool
    bpm: Optional[int]
    keyscale: str
    continuity: dict
    cover_strength: Optional[float] = None
    src: Optional[dict] = None    # {"cue_id", "tail_s"} -> generate.py resolves a take of THIS project; never a path
    join_after_us: Optional[int] = None   # beat/bar-aligned join point to the next part of the same cue
    timesignature: str = ""       # WP-19: "" = engine auto; "4" for a 4/4 GridPlan (ACE-Step GenerationParams)
    grid: Optional[dict] = None   # WP-19: {"gen_bpm", "meter", "requested_duration_s", "pulse_caption"} when grid-driven

    def request(self) -> dict:
        """The engine request (no paths: sources are resolved from stored takes by generate.py)."""
        r = {"task": self.task, "dit": self.model, "caption": self.caption, "lyrics": self.lyrics,
             "instrumental": self.instrumental, "bpm": self.bpm, "keyscale": self.keyscale,
             "duration": self.requested_duration_s, "seed": self.seed, "steps": self.steps,
             "guidance": self.guidance}
        if self.task == "cover":
            r["cover_strength"] = self.cover_strength
        if self.timesignature:
            r["timesignature"] = self.timesignature
        return r

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScorePlan:
    mode: str
    model: str
    strategy: str                 # "per_cue" | "single_pass"
    segments: list[SegmentPlan]
    duration_us: int
    target_samples: int
    capabilities_source: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "model": self.model, "strategy": self.strategy, "duration_us": self.duration_us,
                "target_samples": self.target_samples, "capabilities_source": self.capabilities_source,
                "notes": list(self.notes), "segments": [s.to_dict() for s in self.segments]}

    def covers(self) -> bool:
        """True when parts of every cue tile the cue sheet without gaps (used by tests and sanity checks)."""
        pos = self.segments[0].start_us if self.segments else 0
        for s in self.segments:
            if s.start_us != pos:
                return False
            pos = s.end_us
        return pos == self.duration_us


def stable_seed(base_seed: int, cue_idx: int, variant: int = 0, part: int = 0) -> int:
    """Deterministic seed family: same base -> same seeds; varies per cue, variant and part."""
    h = zlib.crc32(f"{base_seed}:{cue_idx}:{variant}:{part}".encode())
    return int(h % 2_000_000_000)


def requested_duration_s(length_us: int) -> float:
    return float(min(MAX_DURATION_S, max(MIN_DURATION_S, length_us / 1e6 + TAIL_PAD_S)))


def target_samples(length_us: int, sr: int = OUTPUT_SR) -> int:
    return int(round(length_us * sr / 1_000_000))


def _bar_us(bpm: Optional[int], beats: int = 4) -> Optional[int]:
    return int(round(60_000_000 / bpm * beats)) if bpm else None


MIN_GRID_CONFIDENCE = 0.3
SCENE_SEARCH_FRAC = 0.25         # a scene boundary within 25 % of a max-length part of the ideal cut is preferred


def split_cue_ex(start_us: int, end_us: int, bpm: Optional[int], max_segment_s: float, *,
                 beat_confidence: Optional[float] = None, min_confidence: float = MIN_GRID_CONFIDENCE,
                 scene_cuts_us=(), snap_tol_s: Optional[float] = None) -> tuple[list[tuple[int, int]], list[dict]]:
    """split_cue plus one record per interior join (D1b), same order as the joins:
    {"join_us", "mode": "bar"|"beat"|"scene_boundary"|"equal", "snapped_from_us", "offset_ms", "reason"}.

    The ideal cut is the equal division; a scene boundary (`scene_cuts_us`) near it is preferred as the musical
    cut point. The cut is then snapped to the nearest bar line (4 beats from the cue start), else the nearest beat,
    but a SCENE cut is only moved when the beat is within `snap_tol_s` (default one beat); otherwise the scene
    boundary is kept and the reason recorded. Without a bpm, or when `beat_confidence` (when given) is below
    `min_confidence`, nothing is snapped and the reason says so."""
    length = end_us - start_us
    max_us = int(max_segment_s * 1e6)
    if length <= max_us:
        return [(start_us, end_us)], []
    n = -(-length // max_us)
    bar = _bar_us(bpm)
    beat = bar // 4 if bar else None
    tol = int(snap_tol_s * 1e6) if snap_tol_s is not None else (beat or 0)
    grid_ok = bool(bar) and (beat_confidence is None or beat_confidence >= min_confidence)
    scenes = sorted(int(x) for x in scene_cuts_us if start_us < int(x) < end_us)
    cuts, infos = [], []
    for k in range(1, n):
        ideal = length * k / n
        target, scene = int(ideal), False
        near = [x - start_us for x in scenes if abs((x - start_us) - ideal) <= SCENE_SEARCH_FRAC * max_us]
        if near:
            target, scene = min(near, key=lambda x: abs(x - ideal)), True
        info = {"mode": "scene_boundary" if scene else "equal", "reason": ""}
        pos = target
        if not bar:
            info["reason"] = "no bpm: not snapped to a beat"
        elif not grid_ok:
            info["reason"] = (f"beat grid confidence {beat_confidence:.2f} < {min_confidence:.2f}: "
                              + ("scene boundary kept" if scene else "equal division kept"))
        else:
            b_off = int(round(target / bar) * bar)
            t_off = int(round(target / beat) * beat)
            if not scene:
                pos, info["mode"] = b_off, "bar"
            elif abs(b_off - target) <= tol:
                pos, info["mode"] = b_off, "bar"
            elif abs(t_off - target) <= tol:
                pos, info["mode"] = t_off, "beat"
            else:
                info["reason"] = f"no beat within {tol / 1e6:.2f} s of the scene boundary: scene boundary kept"
        pos = max(1, min(length - 1, pos))
        info.update({"join_us": start_us + pos, "snapped_from_us": start_us + int(target),
                     "offset_ms": round((pos - target) / 1000.0, 3)})
        cuts.append(start_us + pos)
        infos.append(info)
    order = sorted(range(len(cuts)), key=lambda i: cuts[i])
    seen, uniq_cuts, uniq_infos = set(), [], []
    for i in order:
        if cuts[i] not in seen:
            seen.add(cuts[i])
            uniq_cuts.append(cuts[i])
            uniq_infos.append(infos[i])
    pts = [start_us] + uniq_cuts + [end_us]
    parts = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if b > a]
    return parts, uniq_infos[:max(0, len(parts) - 1)]


def split_cue(start_us: int, end_us: int, bpm: Optional[int], max_segment_s: float) -> list[tuple[int, int]]:
    """Split [start,end) into parts of <= max_segment_s whose interior join points lie on bar lines (4 beats) counted
    from the cue start. Without a bpm the joins are plain equal divisions."""
    return split_cue_ex(start_us, end_us, bpm, max_segment_s)[0]


# --- planning -------------------------------------------------------------------------------------------------
_METER_TS = {"4/4": "4", "3/4": "3", "6/8": "6"}


def grid_controls(ctl: dict, grid: Optional[dict], mode: str) -> dict:
    """WP-19: apply a cue's GridPlan (arrange/grid.py, as dict) to its creative controls.

    bpm := gen_bpm (the integer the grid was planned for); timesignature from the planned meter; Scene Sync and
    Precision captions additionally request a steady rhythmic pulse (G1: the groove prompt gave measurable 4/4 grids,
    the quiet ambient cue prompts gave none, WP-18 0/13 editable). Emotional keeps its ambient arc caption."""
    if not grid or not grid.get("gen_bpm"):
        return ctl
    from . import scoring_config as sc
    from .cuesheet import compose_caption
    out = dict(ctl)
    out["bpm"] = int(grid["gen_bpm"])
    out["timesignature"] = _METER_TS.get(grid.get("meter") or "", "")
    if mode in sc.PULSE_MODES:
        cap = compose_caption([sc.PULSE_CAPTION, ctl["caption"]])   # pulse first: it must survive truncation
        out["caption"] = cap
        out["pulse_caption"] = True
    return out


def plan_score(sheet: CueSheet, settings: ProjectSettings, mode: str, *, model: str = DEFAULT_MODEL,
               capabilities: Optional[Capabilities] = None, base_seed: int = 12345, variant: int = 0,
               max_segment_s: float = DEFAULT_MAX_SEGMENT_S, single_pass: bool = False,
               cue_ids: Optional[set[str]] = None, allow_cover: bool = True,
               grid_plans: Optional[dict] = None, allow_continue: bool = True,
               scene_cuts_us=(), beat_confidence: Optional[float] = None) -> ScorePlan:
    """Plan every segment of the cue sheet (or only `cue_ids`; continuity then still points at the preceding cue).

    D1: parts after the first of a long cue CONTINUE the previous part (task repaint over the previous part's tail,
    strategy "continue_tail") when the capability probe verified repaint for the model and `allow_continue`; else
    text2music + crossfade with the reason recorded. Join points are snapped to bar/beat lines (`split_cue_ex`) and
    each decision is recorded in `continuity["join_snap"]` of the part that ends at the join.

    single_pass: ONE text2music segment for the whole video (offered for <= 600 s). It still goes through the
    sync layer; its hit accuracy is expected to be worse and is reported there.
    grid_plans: {cue_id: GridPlan dict} (WP-19). A planned cue is requested at the plan's gen_bpm / meter and, for a
    single-part cue, the plan's requested duration (bars + pad, >= 10 s); see `grid_controls` for the caption."""
    caps = capabilities or Capabilities()
    if not sheet.cues:
        raise _bad("the cue sheet has no cues to plan")
    if model not in PRESETS:
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, "unknown ACE-Step model preset", hint="Use one of: "
                       + ", ".join(sorted(PRESETS)))
    cues = sorted(sheet.cues, key=lambda c: (c.start_us, c.idx))
    preset = PRESETS[model]
    notes: list[str] = []
    if not preset["verified"]:
        notes.append(f"sampling preset for {model} is unverified until a real run records it")
    if caps.source == "none":
        notes.append("no capability probe found: cover/repaint are treated as unsupported; continuity falls back "
                     "to text2music + crossfade")
    dur_us = sheet.duration_us or cues[-1].end_us
    segs: list[SegmentPlan] = []

    if single_pass:
        if dur_us / 1e6 + TAIL_PAD_S > MAX_DURATION_S:
            raise _bad("single pass is limited to 600 s of music")
        c0 = cues[0]
        ctl = map_controls(settings, c0)
        segs.append(_segment(f"{c0.id}", c0, 0, 1, 0, dur_us, "text2music", model, preset, ctl, base_seed, variant,
                             {"strategy": "single_pass", "reason": "user selected a single pass for the whole video"},
                             None, None))
        return ScorePlan(mode, model, "single_pass", segs, dur_us, target_samples(dur_us), caps.source, notes)

    prev: Optional[Cue] = None
    cover_ok = allow_cover and caps.supports(model, "cover")
    for cue in cues:
        gp = (grid_plans or {}).get(cue.id)
        ctl = grid_controls(map_controls(settings, cue), gp, mode)
        bpm = ctl["bpm"]
        parts, join_infos = split_cue_ex(cue.start_us, cue.end_us, bpm, max_segment_s,
                                         beat_confidence=beat_confidence, scene_cuts_us=scene_cuts_us)
        for pi, (a, b) in enumerate(parts):
            first = prev is None and pi == 0
            if first:
                cont = {"strategy": "none", "reason": "first segment"}
                task, src, strength = "text2music", None, None
            elif pi > 0 and allow_continue and caps.supports(model, "repaint"):
                pa, pb = parts[pi - 1]
                tail = min(CONTINUE_TAIL_S, (pb - pa) / 1e6)
                cont = {"strategy": "continue_tail", "lead_s": tail, "fallback": "text2music_crossfade",
                        "reason": f"repaint of the previous part's tail verified for {model} by the capability probe"}
                task, src, strength = "repaint", {"part_of": f"{cue.id}#p{pi}", "tail_s": tail,
                                                  "upto_s": (pb - pa) / 1e6, "repaint_start": tail,
                                                  "repaint_end": tail + (b - a) / 1e6 + TAIL_PAD_S}, None
            elif pi > 0:
                why = ("continuation not enabled by the caller" if not allow_continue else
                       "repaint not supported or not probed for this model: continuation unavailable")
                cont = {"strategy": "text2music_crossfade",
                        "reason": f"part of a long cue: same seed family, bpm and key; joined on a bar line ({why})"}
                task, src, strength = "text2music", None, None
            elif cover_ok and prev is not None:
                cont = {"strategy": "cover_tail", "reason": f"cover verified for {model} by the capability probe",
                        "fallback": "text2music_crossfade"}
                task, src, strength = "cover", {"cue_id": prev.id, "tail_s": COVER_TAIL_S}, COVER_STRENGTH
            else:
                why = ("cover not enabled by the caller" if not allow_cover else
                       "cover not supported or not probed for this model")
                cont = {"strategy": "text2music_crossfade", "reason": why}
                task, src, strength = "text2music", None, None
            if cue_ids is not None and cue.id not in cue_ids:
                continue
            seg = _segment(f"{cue.id}" if len(parts) == 1 else f"{cue.id}#p{pi + 1}", cue, pi, len(parts), a, b,
                           task, model, preset, ctl, base_seed, variant, cont, src, strength)
            seg.join_after_us = b if pi < len(parts) - 1 else None
            if seg.join_after_us is not None and pi < len(join_infos):
                seg.continuity = {**seg.continuity, "join_snap": join_infos[pi]}
            if seg.task == "repaint" and seg.src and seg.src.get("part_of"):
                # the engine renders tail + new part (+ pad); requested_duration_s must cover all of it
                seg.requested_duration_s = float(min(MAX_DURATION_S, max(
                    MIN_DURATION_S, seg.src["tail_s"] + (b - a) / 1e6 + TAIL_PAD_S)))
                seg.src["repaint_end"] = seg.requested_duration_s
            if gp and gp.get("gen_bpm"):
                seg.timesignature = ctl.get("timesignature", "")
                seg.grid = {"gen_bpm": int(gp["gen_bpm"]), "meter": gp.get("meter"),
                            "requested_duration_s": gp.get("requested_duration_s"),
                            "pulse_caption": bool(ctl.get("pulse_caption"))}
                if len(parts) == 1 and gp.get("requested_duration_s"):
                    seg.requested_duration_s = float(min(MAX_DURATION_S, max(MIN_DURATION_S, float(
                        gp["requested_duration_s"]), seg.requested_duration_s)))
            segs.append(seg)
        prev = cue
    plan = ScorePlan(mode, model, "per_cue", segs, dur_us, target_samples(dur_us), caps.source, notes)
    return plan


def _segment(seg_id, cue, part, parts, a, b, task, model, preset, ctl, base_seed, variant, cont, src, strength):
    seed = cue.seed if (cue.seed is not None and variant == 0 and part == 0) else \
        stable_seed(base_seed, cue.idx, variant, part)
    return SegmentPlan(segment_id=seg_id, cue_id=cue.id, part=part, parts=parts, start_us=a, end_us=b,
                       requested_duration_s=requested_duration_s(b - a), target_samples=target_samples(b - a),
                       task=task, model=model, seed=seed, steps=preset["steps"], guidance=preset["guidance"],
                       caption=ctl["caption"], lyrics=ctl["lyrics"], instrumental=ctl["instrumental"],
                       bpm=ctl["bpm"], keyscale=ctl["keyscale"], continuity=cont, cover_strength=strength, src=src)


def plan_regeneration(sheet: CueSheet, settings: ProjectSettings, mode: str, cue_id: str, *,
                      model: str = DEFAULT_MODEL, capabilities: Optional[Capabilities] = None, task: str = "text2music",
                      prompt_override: Optional[str] = None, seed: Optional[int] = None, attempt: int = 1,
                      base_seed: int = 12345, repaint_window_s: Optional[tuple[float, float]] = None,
                      max_segment_s: float = DEFAULT_MAX_SEGMENT_S, grid_plans: Optional[dict] = None,
                      scene_cuts_us=(), beat_confidence: Optional[float] = None) -> ScorePlan:
    """Plan ONE cue again. Other cues are untouched (they are not in the plan).

    text2music (default): same bpm/key metadata, new seed (explicit `seed` or the next member of the seed family).
    cover: needs a probed cover capability and a previous cue (source = that cue's take tail).
    repaint: needs a probed repaint capability; source = this cue's current take; window in seconds inside the take
    (default: the whole cue). Unsupported tasks raise UNSUPPORTED_TASK: no silent substitution here, because the user
    asked for that task explicitly."""
    caps = capabilities or Capabilities()
    if task not in TASKS:
        raise _bad("task must be text2music, repaint or cover")
    cue = next((c for c in sheet.cues if c.id == cue_id), None)
    if cue is None:
        raise _bad("unknown cue id")
    if task != "text2music" and not caps.supports(model, task):
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, f"{task} is not verified for {model} by the capability probe",
                       hint="Run scripts/vid_probe_tasks.py on the 5090, or regenerate with text2music.")
    c2 = cue.model_copy()
    if prompt_override is not None:
        c2.prompt = prompt_override
    full = plan_score(CueSheet(video_id=sheet.video_id, duration_us=sheet.duration_us, fps=sheet.fps,
                               cues=[c2 if c.id == cue_id else c for c in sheet.cues]),
                      settings, mode, model=model, capabilities=caps, base_seed=base_seed, variant=attempt,
                      max_segment_s=max_segment_s, allow_cover=False, cue_ids={cue_id}, grid_plans=grid_plans,
                      allow_continue=False, scene_cuts_us=scene_cuts_us, beat_confidence=beat_confidence)
    for s in full.segments:
        if seed is not None:
            s.seed = int(seed) + s.part
        if task == "text2music":
            s.continuity = {"strategy": "regenerate", "reason": "single cue regenerated; neighbours untouched"}
        elif task == "cover":
            prev = [c for c in sorted(sheet.cues, key=lambda c: c.start_us) if c.end_us <= cue.start_us]
            if not prev:
                raise _bad("cover continuity needs a preceding cue")
            s.task, s.cover_strength = "cover", COVER_STRENGTH
            s.src = {"cue_id": prev[-1].id, "tail_s": COVER_TAIL_S}
            s.continuity = {"strategy": "cover_tail", "reason": "explicit cover regeneration"}
        else:
            w = repaint_window_s or (0.0, (cue.end_us - cue.start_us) / 1e6)
            if not (0 <= w[0] < w[1]):
                raise _bad("repaint window must satisfy 0 <= start < end")
            s.task, s.cover_strength = "repaint", None
            s.src = {"cue_id": cue.id, "current_take": True, "repaint_start": float(w[0]), "repaint_end": float(w[1])}
            s.continuity = {"strategy": "repaint", "reason": "explicit repaint of the cue's current take"}
    return full


# --- WP-19: context-conditioned regeneration requests (repaint windows) -------------------------------------------
REPAINT_CAPTIONS = {
    "cut_hit": "strong orchestral hit with timpani and low brass on the downbeat",
    "impact": "strong orchestral hit with timpani and low brass on the downbeat",
    "climax": "big climactic downbeat hit, full orchestra and percussion",
    "accent": "short percussive accent on the beat",
    "dissolve_swell": "swelling crescendo resolving on the downbeat",
    "cadence": "final resolving cadence, ending",
    "phrase": "continue the phrase seamlessly, same instruments and groove",
}


def repaint_caption(base_caption: str, purpose: str) -> str:
    """Cue caption + a purpose descriptor (no artist names: the descriptor table is fixed text)."""
    from .cuesheet import compose_caption
    frag = REPAINT_CAPTIONS.get(purpose, REPAINT_CAPTIONS["accent"])
    return compose_caption([frag, base_caption])


def repaint_window(hit_sample: int, n_samples: int, sr: int, *, downbeats=None, bpm: Optional[float] = None,
                   beats_per_bar: int = 4, min_window_s: float = 2.0) -> tuple[int, int]:
    """Repaint window around a hit (design 6.4): from the downbeat one bar before the hit to the downbeat one bar
    after it (measured downbeats when given, else a declared bar of `bpm`), at least `min_window_s`, clipped to the
    take. Returns (start, end) samples, start < end."""
    if not 0 <= hit_sample < n_samples:
        raise _bad("hit outside the take")
    a = b = None
    margin = int(round(0.5 * sr))            # the hit never sits within 0.5 s of a window edge
    if downbeats is not None and len(downbeats) >= 2:
        db = sorted(int(x) for x in downbeats)
        before = [x for x in db if x <= hit_sample - margin]
        after = [x for x in db if x >= hit_sample + margin]
        if before and after:
            a, b = before[-1], after[0]
    if a is None:
        bar = int(round((60.0 / float(bpm or 120.0)) * beats_per_bar * sr))
        a, b = hit_sample - bar, hit_sample + bar
    half = int(round(min_window_s * sr / 2))
    if b - a < 2 * half:
        c = (a + b) // 2
        a, b = c - half, c + half
    a, b = max(0, a), min(n_samples, b)
    if b <= a:
        raise _bad("empty repaint window")
    return int(a), int(b)


def plan_context_repaint(cue: Cue, settings: ProjectSettings, mode: str, *, window_samples: tuple[int, int],
                         sr: int, n_samples: int, purpose: str, seed: int, grid: Optional[dict] = None,
                         model: str = DEFAULT_MODEL) -> dict:
    """Engine request for a context-conditioned regeneration of one region of a cue take (repaint with explicit mask).

    The source is the cue's CURRENT arranged audio (a take of this project, resolved by the caller, never a path from
    a client); both sides of the window are context. The caller composites the returned window over the ORIGINAL
    samples with a crossfade (outside audio is only ~19 dB-SNR faithful after the codec round trip, STATUS G3/G4)."""
    ctl = grid_controls(map_controls(settings, cue), grid, mode)
    a, b = window_samples
    preset = PRESETS[model]
    return {"task": "repaint", "dit": model, "caption": repaint_caption(ctl["caption"], purpose),
            "lyrics": ctl["lyrics"], "instrumental": ctl["instrumental"], "bpm": ctl["bpm"],
            "keyscale": ctl["keyscale"], "timesignature": ctl.get("timesignature", ""),
            "duration": round(n_samples / sr, 6), "seed": int(seed), "steps": preset["steps"],
            "guidance": preset["guidance"], "repaint_start": round(a / sr, 6), "repaint_end": round(b / sr, 6),
            "chunk_mask_mode": "explicit", "purpose": purpose}


def describe(plan: ScorePlan) -> list[dict[str, Any]]:
    """Compact, log-safe summary (no captions, lyrics or prompts)."""
    return [{"segment": s.segment_id, "task": s.task, "bpm": s.bpm, "keyscale": s.keyscale,
             "duration_s": s.requested_duration_s, "target_samples": s.target_samples,
             "continuity": s.continuity["strategy"]} for s in plan.segments]
