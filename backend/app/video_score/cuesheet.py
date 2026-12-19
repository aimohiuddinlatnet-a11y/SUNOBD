"""Cue sheet drafting, per-mode validation and creative-control mapping (docs/VID_ARCHITECTURE.md sections 3, 6, 7).

Everything here is deterministic and pure (no DB, no GPU, no network) except `apply_cuesheet`, which validates and then
appends a revision through `revisions.commit`.

Inputs of a draft: scene dicts (as returned by `store.list_scenes`), the visual intensity curve (values 0..1 at
`sample_hz`), optional VLM results (`{scene_id: validated scene dict}` from analysis/vlm.py) and the project settings.
If a scene has no VLM result the draft uses the OpenCV heuristics (`visual_fallback`): the curve plus the scene's own
motion statistics. The draft report says which source each scene used.

VLM text is NOT copied into prompts: only validated mood tags (closed vocabulary) and numeric energy/tension are used,
so footage descriptions and any text hidden in frames cannot steer the generator or leak into prompts.

Mode behaviour (acceptance rows VID-028..VID-035):
  emotional   few cues (<=3 for anything up to 60 s), hit points limited to climax + ending (<=2).
  scene_sync  cue boundaries on scene boundaries; one hit per cut whose weight >= (1 - sync_strength) * 0.5, plus
              climax and ending.
  precision   one hit per scene boundary (cuts as `cut`, fades and dissolves as `accent`) plus user-supplied manual
              markers; every hit carries tolerance_ms (one video frame). No automatic climax or ending hit is added
              (the ending is handled by settings.ending in the sync layer); a climax hit exists only if the user set
              settings.climax_us / climax_scene_id (that is a manual marker).
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Optional, Sequence

from pydantic import ValidationError

from ..l23.errors import ErrorCode, L23Error
from .models import HIT_CLASSES, Cue, CueSheet, HitPoint, ProjectSettings

MODES = ("emotional", "scene_sync", "precision")
MIN_CUE_S = 8.0               # scene_sync / precision merge scenes until a cue is at least this long
BPM_RANGE = (60, 180)
MAX_USER_PROMPT = 240
MAX_CAPTION = 480

ROLE_TEXT = {
    "intro": "gentle opening, establishing mood",
    "build": "developing, rising tension",
    "hit": "short sharp accent",
    "climax": "full emotional peak, powerful",
    "release": "resolving, tension falling away",
    "outro": "closing, settling to an ending",
    "ambient": "steady underscore",
}
_MINOR_MOODS = {"dark", "tense", "sad", "melancholic", "eerie", "mysterious", "aggressive"}
_MAJOR_MOODS = {"joyful", "warm", "hopeful", "epic", "romantic", "calm", "energetic"}
# A short, non-exhaustive list: the check is a WARNING that nudges the user, never a claim of copyright clearance.
_ARTIST_HINTS = ("hans zimmer", "john williams", "ennio morricone", "taylor swift", "beyonce", "drake", "eminem",
                 "the beatles", "michael jackson", "billie eilish", "daft punk", "queen", "metallica", "adele")
_STYLE_PHRASES = re.compile(r"\b(in the style of|sounds? like|similar to|imitat\w*|copy of|cover of|feat\.?|"
                            r"ft\.|remix of)\b", re.I)


# --- small helpers ---------------------------------------------------------------------------------------------
def _bad(msg: str, hint: Optional[str] = None) -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, msg, hint=hint)


def clamp01(x: float) -> float:
    return 0.0 if x != x else min(1.0, max(0.0, float(x)))


def frame_ms(fps: str) -> float:
    """Duration of one video frame in ms from "num/den" (40 ms when unknown)."""
    try:
        n, _, d = str(fps).partition("/")
        num, den = float(n), float(d or 1)
        if num > 0 and den > 0:
            return 1000.0 * den / num
    except ValueError:
        pass
    return 40.0


def clean_user_text(text: Any, limit: int = MAX_USER_PROMPT) -> str:
    """Single-line, printable, length-limited text (user prompt or trait)."""
    if not isinstance(text, str):
        return ""
    t = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit]


def detect_named_references(*texts: str) -> list[dict]:
    """Warnings for prompts that name an artist/song or ask to imitate one (architecture 12.3). Warning only."""
    out: list[dict] = []
    for t in texts:
        low = (t or "").lower()
        for name in _ARTIST_HINTS:
            if re.search(r"\b" + re.escape(name) + r"\b", low):
                out.append({"code": "named_reference", "detail": "an artist name was found; describe traits "
                            "(genre, instruments, tempo, mood) instead"})
                break
        if _STYLE_PHRASES.search(low):
            out.append({"code": "imitation_phrase", "detail": "the prompt asks to imitate or copy another work"})
    seen, uniq = set(), []
    for w in out:
        if w["code"] not in seen:
            seen.add(w["code"])
            uniq.append(w)
    return uniq


def energy_words(v: float) -> str:
    v = clamp01(v)
    if v < 0.2:
        return "very quiet, sparse, minimal"
    if v < 0.4:
        return "soft, low energy"
    if v < 0.6:
        return "moderate energy"
    if v < 0.8:
        return "driving, high energy"
    return "intense, powerful, full"


def trend_words(a: float, b: float) -> str:
    d = b - a
    if d > 0.15:
        return "gradually building"
    if d < -0.15:
        return "gradually fading"
    return ""


def _curve_mean(values: Sequence[float], hz: int, a_us: int, b_us: int) -> Optional[float]:
    if not values or hz <= 0:
        return None
    i0 = max(0, int(a_us * hz // 1_000_000))
    i1 = min(len(values), max(i0 + 1, int(math.ceil(b_us * hz / 1_000_000))))
    if i0 >= len(values):
        i0, i1 = len(values) - 1, len(values)
    seg = values[i0:i1]
    return sum(seg) / len(seg) if seg else None


# --- intensity per scene (VLM or visual fallback) ---------------------------------------------------------------
def scene_intensity(scene: dict, curve: Sequence[float], hz: int, vlm: Optional[dict]) -> tuple[float, str]:
    """Return (0..1 intensity, source) for one scene. source is "vlm" or "visual_fallback"."""
    base = _curve_mean(curve, hz, int(scene["start_us"]), int(scene["end_us"]))
    if base is None:
        mp, mm = scene.get("motion_peak"), scene.get("motion_mean")
        parts = [clamp01(x) for x in (mm, mp) if isinstance(x, (int, float)) and not isinstance(x, bool)]
        bd = scene.get("brightness_delta")
        if isinstance(bd, (int, float)) and not isinstance(bd, bool):
            parts.append(clamp01(abs(bd) * 4.0))
        base = sum(parts) / len(parts) if parts else 0.5
    if vlm and isinstance(vlm.get("energy"), (int, float)):
        tension = vlm.get("tension")
        e = float(vlm["energy"])
        v = 0.6 * base + 0.4 * (0.75 * e + 0.25 * float(tension)) if isinstance(tension, (int, float)) \
            else 0.6 * base + 0.4 * e
        return clamp01(v), "vlm"
    return clamp01(base), "visual_fallback"


def _vlm_for(scene: dict, vlm: Optional[dict[str, dict]]) -> Optional[dict]:
    if vlm and scene["id"] in vlm and isinstance(vlm[scene["id"]], dict):
        return vlm[scene["id"]]
    # stored scene fields filled by a real VLM run (vlm_model == "none" means heuristics only)
    vm = scene.get("vlm_model")
    if vm and vm != "none" and scene.get("vlm_intensity") is not None:
        mood = scene.get("vlm_emotion")
        return {"energy": scene["vlm_intensity"], "mood": [mood.strip().lower()] if isinstance(mood, str) and mood
                else []}
    return None


# --- creative controls -> tempo / key / caption ------------------------------------------------------------------
def bpm_from_hit_grid(cue_bounds: Sequence[tuple[int, int]], hits: Sequence[tuple[int, float]],
                      prior_bpm: float = 100.0) -> tuple[int, dict]:
    """Pick one integer BPM for the whole project so hit points fall close to beats of a grid anchored at each cue
    start (each cue is generated as its own take starting at 0). Cost = weighted mean distance (ms) of every hit to
    the nearest beat, plus 1.5 ms per BPM of distance from the intensity-derived prior (tie-break). Deterministic;
    with fewer than 2 hits only the prior counts. Returns (bpm, info)."""
    pts = []
    for t_us, w in hits:
        for a, b in cue_bounds:
            if a <= t_us <= b:
                pts.append(((t_us - a) / 1000.0, max(0.05, float(w))))
                break
    lo, hi = BPM_RANGE
    best = (None, float("inf"), 0.0)
    for bpm in range(lo, hi + 1):
        pms = 60000.0 / bpm
        if len(pts) >= 2:
            tot = sum(w * min(abs(t - round(t / pms) * pms), pms / 2) for t, w in pts)
            err = tot / sum(w for _, w in pts)
        else:
            err = 0.0
        cost = err + 1.5 * abs(bpm - prior_bpm)
        if cost < best[1] - 1e-9:
            best = (bpm, cost, err)
    return int(best[0]), {"source": "hit_grid" if len(pts) >= 2 else "intensity_prior",
                          "hits_used": len(pts), "mean_hit_to_beat_ms": round(best[2], 2),
                          "prior_bpm": round(prior_bpm, 1)}


def key_for_moods(moods: Sequence[str]) -> str:
    lows = [m.strip().lower().replace(" ", "_") for m in moods if isinstance(m, str)]
    minor = sum(1 for m in lows if m in _MINOR_MOODS)
    major = sum(1 for m in lows if m in _MAJOR_MOODS)
    if minor > major:
        return "A minor"
    if major > minor:
        return "C major"
    return "D minor" if not lows else "C major"


def _split_csv(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"[,;\n]+", text or "") if p.strip()]


def compose_caption(fragments: Sequence[str], limit: int = MAX_CAPTION) -> str:
    """Join comma-separated fragments, dropping case-insensitive duplicates, within `limit` characters."""
    seen, out, total = set(), [], 0
    for frag in fragments:
        for p in _split_csv(frag):
            k = p.lower()
            if k in seen:
                continue
            if total + len(p) + 2 > limit:
                return ", ".join(out)
            seen.add(k)
            out.append(p)
            total += len(p) + 2
    return ", ".join(out)


def global_fragments(settings: ProjectSettings) -> list[str]:
    """The project-level creative controls as caption fragments (genre, mood, instrumentation, trait descriptors)."""
    frags = []
    if settings.genre.strip():
        frags.append(clean_user_text(settings.genre, 80))
    if settings.mood.strip():
        frags.append(clean_user_text(settings.mood, 80))
    if settings.instruments:
        frags.append(", ".join(clean_user_text(i, 40) for i in settings.instruments if i.strip()))
    if settings.reference_traits:
        frags.append(", ".join(clean_user_text(t, 60) for t in settings.reference_traits if t.strip()))
    return frags


def cue_prompt(settings: ProjectSettings, role: str, i_start: float, i_end: float, moods: Sequence[str] = (),
               user_prompt: str = "") -> str:
    """Caption text stored in Cue.prompt: global controls + role + energy words + (validated) VLM mood tags."""
    frags = global_fragments(settings)
    frags.append(", ".join(m.replace("_", " ") for m in moods))
    frags.append(ROLE_TEXT.get(role, ""))
    frags.append(energy_words((i_start + i_end) / 2.0))
    frags.append(trend_words(i_start, i_end))
    if not settings.vocal:
        frags.append("instrumental")
    frags.append(clean_user_text(user_prompt))
    return compose_caption(frags)


def map_controls(settings: ProjectSettings, cue: Cue) -> dict:
    """Creative controls -> ACE-Step caption and metadata for one cue (used by the planner).

    caption: global controls first, then the cue prompt, de-duplicated; bpm: the cue's tempo_bpm, else the project
    tempo; keyscale from cue.key; instrumental unless the project/cue is vocal (lyrics come from the user only)."""
    bpm = cue.tempo_bpm if cue.tempo_bpm is not None else settings.tempo_bpm
    vocal = bool(settings.vocal or cue.vocal)
    caption = compose_caption(global_fragments(settings) + [cue.prompt] + ([", ".join(cue.instruments)]
                                                                           if cue.instruments else []))
    if not caption:
        caption = ROLE_TEXT.get(cue.role, "instrumental score")
    return {"caption": caption, "bpm": None if bpm is None else int(round(bpm)),
            "keyscale": cue.key or "", "instrumental": not vocal,
            "lyrics": cue.lyrics if vocal and cue.lyrics.strip() else ("" if vocal else "[Instrumental]"),
            "energy": round((cue.intensity_start + cue.intensity_end) / 2.0, 3)}


# --- hit classes, recipes (WP-16) ---------------------------------------------------------------------------------
def default_hit_class(mode: str, kind: str, origin: str) -> str:
    """Documented per-mode default class (docs/VID_PRECISION_DESIGN.md section 2.2 and 3).
    precision   : user-added / manual markers and climax or ending -> mandatory; scene cuts and accents -> preferred.
    scene_sync  : every drafted hit -> preferred (major transitions and climax / ending); minor cuts are not hits.
    emotional   : climax and ending -> preferred; everything else -> optional (not targeted)."""
    if mode == "precision":
        return "mandatory" if origin == "user" or kind in ("climax", "ending") else "preferred"
    if mode == "scene_sync":
        return "preferred"
    if mode == "emotional":
        return "preferred" if kind in ("climax", "ending") else "optional"
    raise _bad(f"mode must be one of {', '.join(MODES)}")


def default_recipe(mode: str, kind: str, boundary: Optional[str]) -> Optional[str]:
    """Transition recipe of a hit (design section 4.1). Emotional only uses cut_change, dissolve_swell, fade_out_in
    and hold, so it never gets cut_hit."""
    if kind == "ending":
        return "fade_out_in"
    if boundary == "fade":
        return "fade_out_in"
    if boundary == "dissolve":
        return "dissolve_swell"
    if kind == "climax":
        return "cut_change"
    if mode == "precision" and kind in ("cut", "accent", "impact"):
        return "cut_hit"
    return "cut_change"


def _user_owned(h: HitPoint) -> bool:
    return h.class_source == "user" or h.origin == "user" or h.hit_class == "mandatory"


def fill_legacy_hit_classes(sheet: CueSheet, mode: str) -> CueSheet:
    """Give the per-mode default class to hits whose stored payload predates WP-16 (no `hit_class` key). Only hits
    whose field was absent are touched (pydantic `model_fields_set`), so an explicit class is never overwritten.
    The stored revision is not changed: the caller gets the filled sheet, and the next edit persists it."""
    for h in sheet.hit_points:
        if "hit_class" not in h.model_fields_set:
            h.hit_class = default_hit_class(mode, h.kind, h.origin)
    return sheet


def _carry_user_hits(hits: list[HitPoint], previous: CueSheet, cues: list[Cue]) -> tuple[list[HitPoint], dict]:
    """Keep the user's work across a redraft. A previous hit the user owns (set or added its class, or a mandatory
    hit) is matched to a new hit with the same target and kind and passes its class on; an unmatched one is kept as
    it was, so drafting never silently removes it."""
    out = list(hits)
    used: set[int] = set()
    kept = matched = 0
    ids = {h.id for h in out}
    for prev in previous.hit_points:
        if not _user_owned(prev):
            continue
        idx = next((i for i, h in enumerate(out) if i not in used and h.target_us == prev.target_us
                    and h.kind == prev.kind), None)
        if idx is not None:
            used.add(idx)
            matched += 1
            if prev.class_source == "user":
                out[idx] = out[idx].model_copy(update={"hit_class": prev.hit_class, "class_source": "user"})
            continue
        cue = next((c for c in cues if c.start_us <= prev.target_us < c.end_us), cues[-1] if cues else None)
        if cue is None:
            continue
        new_id = prev.id if prev.id not in ids else f"{prev.id}-kept"
        while new_id in ids:
            new_id += "-kept"
        ids.add(new_id)
        out.append(prev.model_copy(update={"id": new_id, "cue_id": cue.id}))
        kept += 1
    return out, {"matched": matched, "kept_unmatched": kept}


# --- drafting ---------------------------------------------------------------------------------------------------
def _nearest(points: Sequence[int], target: float) -> int:
    return min(points, key=lambda p: (abs(p - target), p))


def _climax_time(settings: ProjectSettings, scenes: list[dict], s_int: list[float], curve: Sequence[float], hz: int,
                 dur: int) -> tuple[int, bool]:
    """(climax_us, user_set)."""
    if settings.climax_us is not None:
        return min(int(settings.climax_us), dur), True
    if settings.climax_scene_id:
        for s in scenes:
            if s["id"] == settings.climax_scene_id:
                return int(s["start_us"]), True
    if curve:
        k = max(range(len(curve)), key=lambda i: (curve[i], -i))
        if curve[k] > 0:
            return min(dur, int((k + 0.5) * 1_000_000 / hz)), False
    if scenes and s_int:
        j = max(range(len(scenes)), key=lambda i: (s_int[i], -i))
        return int(scenes[j]["start_us"]), False
    return int(dur * 0.75), False


def _group_scenes(scenes: list[dict], s_int: list[float], min_us: int) -> list[list[int]]:
    groups = [[i] for i in range(len(scenes))]

    def length(g):
        return scenes[g[-1]]["end_us"] - scenes[g[0]]["start_us"]

    def mean_i(g):
        return sum(s_int[i] for i in g) / len(g)

    while len(groups) > 1:
        k = min(range(len(groups)), key=lambda j: (length(groups[j]), j))
        if length(groups[k]) >= min_us:
            break
        cands = [j for j in (k - 1, k + 1) if 0 <= j < len(groups)]
        j = min(cands, key=lambda j: (abs(mean_i(groups[j]) - mean_i(groups[k])), j))
        lo, hi = sorted((j, k))
        groups[lo:hi + 1] = [groups[lo] + groups[hi]]
    return groups


def _emotional_count(dur_us: int) -> int:
    s = dur_us / 1e6
    if s < 8:
        return 1
    if s < 20:
        return 2
    if s <= 60:
        return 3
    return int(math.ceil(s / 60.0))


def _hit_weight(conf: float, d_int: float) -> float:
    return round(0.3 + 0.3 * clamp01(conf) + 0.4 * min(1.0, abs(d_int) * 2.0), 3)


def draft_cuesheet(video_id: str, duration_us: int, fps: str, scenes: Sequence[dict], settings: ProjectSettings,
                   mode: str, *, curve: Sequence[float] = (), curve_hz: int = 10, prompt: str = "",
                   vlm: Optional[dict[str, dict]] = None, markers: Sequence[dict] = (),
                   llm: Optional[Callable[[dict], Any]] = None,
                   previous: Optional[CueSheet] = None) -> tuple[CueSheet, dict]:
    """Draft an editable cue sheet. Returns (sheet, report). Deterministic when `llm` is None.

    markers: manual hit markers [{"t_us", "kind"?, "weight"?}] (precision mode honours all of them; the other modes
    add them as accents with the user's weight). llm: optional callable(context)->list of {"idx", "title"?,
    "prompt_hint"?}; only titles and a short prompt hint are taken from it and the structure is never changed; any
    failure or invalid output falls back to the deterministic draft (report["llm"] says which).

    previous: the sheet being replaced. User-owned hits of it (classes the user set, manual markers, mandatory hits)
    are carried into the draft so a redraft never silently changes or removes them (report["carried_hits"])."""
    if mode not in MODES:
        raise _bad(f"mode must be one of {', '.join(MODES)}")
    scenes = sorted((dict(s) for s in scenes), key=lambda s: (int(s["start_us"]), s.get("idx", 0)))
    dur = int(duration_us) or (int(scenes[-1]["end_us"]) if scenes else 0)
    if dur <= 0:
        raise _bad("duration is required to draft a cue sheet")
    fms = frame_ms(fps)
    vl = {s["id"]: _vlm_for(s, vlm) for s in scenes}
    s_int, s_src = [], []
    for s in scenes:
        v, src = scene_intensity(s, curve, curve_hz, vl[s["id"]])
        s_int.append(v)
        s_src.append(src)
    bias = (settings.intensity - 0.5) * 0.6

    def adj(v: float) -> float:
        return clamp01(v + bias)

    # scene boundaries (interior), cue structure -------------------------------------------------------------
    starts = [max(0, min(int(s["start_us"]), dur)) for s in scenes]
    interior = sorted({t for t in starts if 0 < t < dur})
    flat_single = _flat_single_scene(scenes, curve, settings)
    if mode == "emotional":
        n = 1 if flat_single else _emotional_count(dur)       # VID-119: a flat 1-scene clip is ONE cue (owner decision)
        cuts: list[int] = []
        for k in range(1, n):
            ideal = dur * k / n
            cand = [t for t in interior if t not in cuts] or []
            cuts.append(_nearest(cand, ideal) if cand else int(ideal))
        cuts = sorted(set(cuts))
        bounds = [0] + cuts + [dur]
    else:
        groups = _group_scenes(scenes, s_int, int(MIN_CUE_S * 1e6)) if scenes else []
        bounds = [0] + [starts[g[0]] for g in groups[1:]] + [dur]
        bounds = sorted(set(b for b in bounds if 0 <= b <= dur))
        if bounds[0] != 0 or bounds[-1] != dur:
            bounds = sorted(set([0] + bounds + [dur]))
    if len(bounds) < 2:
        bounds = [0, dur]
    spans = list(zip(bounds[:-1], bounds[1:]))

    climax_us, climax_user = _climax_time(settings, scenes, s_int, curve, curve_hz, dur)
    ci = next((i for i, (a, b) in enumerate(spans) if a <= climax_us < b), len(spans) - 1)
    roles = []
    for i in range(len(spans)):
        if len(spans) == 1:
            roles.append("ambient")
        elif i == ci:
            roles.append("climax")
        elif i == 0:
            roles.append("intro")
        elif i == len(spans) - 1:
            roles.append("outro")
        elif i < ci:
            roles.append("build")
        else:
            roles.append("release")

    # per-cue data -------------------------------------------------------------------------------------------
    tail = lambda a, b: min(2_000_000, (b - a) // 4)  # noqa: E731
    cue_scene_ids, cue_moods, cue_i = [], [], []
    for a, b in spans:
        idxs = [j for j, s in enumerate(scenes) if a <= min(max(int(s["start_us"]), 0), dur) < b
                or (j == 0 and a == 0)]
        idxs = sorted(set(idxs))
        cue_scene_ids.append([scenes[j]["id"] for j in idxs])
        moods: list[str] = []
        for j in idxs:
            v = vl[scenes[j]["id"]]
            for m in (v or {}).get("mood", []) or []:
                if m not in moods:
                    moods.append(m)
        cue_moods.append(moods[:3])
        i0 = _curve_mean(curve, curve_hz, a, a + max(tail(a, b), 1))
        i1 = _curve_mean(curve, curve_hz, b - max(tail(a, b), 1), b)
        if i0 is None or i1 is None:
            vals = [s_int[j] for j in idxs] or [0.5]
            i0, i1 = vals[0], vals[-1]
        cue_i.append((adj(i0), adj(i1)))

    # tempo: setting wins, else from the hit grid ------------------------------------------------------------------
    hits_spec = _hit_specs(mode, scenes, s_int, spans, dur, fms, settings, climax_us, climax_user, markers,
                           flat_single=flat_single)
    if settings.tempo_bpm is not None:
        bpm, bpm_info = float(settings.tempo_bpm), {"source": "setting"}
    else:
        prior = 70.0 + 70.0 * (sum(cue_i[k][0] + cue_i[k][1] for k in range(len(spans))) / (2 * len(spans)))
        bpm, bpm_info = bpm_from_hit_grid(spans, [(h["t"], h["weight"]) for h in hits_spec], prior)
    all_moods = ([settings.mood] if settings.mood else []) + [m for ms in cue_moods for m in ms]
    key = key_for_moods(_split_csv(settings.mood) + [m for ms in cue_moods for m in ms])
    user_prompt = clean_user_text(prompt)

    cues = []
    for k, ((a, b), role) in enumerate(zip(spans, roles)):
        i0, i1 = cue_i[k]
        cues.append(Cue(id=f"cue-{k + 1:03d}", idx=k, start_us=a, end_us=b, scene_ids=cue_scene_ids[k],
                        title=f"{role.capitalize()} {k + 1}", role=role,
                        prompt=cue_prompt(settings, role, i0, i1, cue_moods[k], user_prompt),
                        tempo_bpm=bpm, key=key, instruments=list(settings.instruments),
                        intensity_start=round(i0, 3), intensity_end=round(i1, 3), vocal=settings.vocal))
    hits = []
    for n, h in enumerate(sorted(hits_spec, key=lambda h: (h["t"], h["kind"])), 1):
        cue = next((c for c in cues if c.start_us <= h["t"] < c.end_us), cues[-1])
        hits.append(HitPoint(id=f"hit-{n:03d}", cue_id=cue.id, target_us=int(h["t"]), kind=h["kind"],
                             weight=round(clamp01(h["weight"]), 3), tolerance_ms=int(h["tol"]), snap=h["snap"],
                             origin=h["origin"], hit_class=default_hit_class(mode, h["kind"], h["origin"]),
                             recipe=default_recipe(mode, h["kind"], h.get("boundary")), class_source="default"))
    carried = {"matched": 0, "kept_unmatched": 0}
    if previous is not None:
        hits, carried = _carry_user_hits(hits, previous, cues)

    llm_state = "off"
    if llm is not None:
        cues, llm_state = _apply_llm(cues, llm, scenes, mode)
    sheet = CueSheet(video_id=video_id, duration_us=dur, fps=fps, cues=cues, hit_points=hits,
                     global_={"mode": mode, "tempo_bpm": bpm, "key": key,
                              "intensity_sources": dict(zip([s["id"] for s in scenes], s_src)),
                              "creative_source": "draft", "tempo_source": bpm_info["source"]})
    mapped = {s["id"] for c in cues for s in [{"id": x} for x in c.scene_ids]}
    report = {"mode": mode, "cues": len(cues), "hits": len(hits), "tempo": {"bpm": bpm, **bpm_info}, "key": key,
              "climax_us": climax_us, "llm": llm_state,
              "scene_sources": {"vlm": s_src.count("vlm"), "visual_fallback": s_src.count("visual_fallback")},
              "unmapped_scenes": [s["id"] for s in scenes if s["id"] not in mapped],
              "carried_hits": carried,
              "warnings": detect_named_references(user_prompt, settings.genre, settings.mood,
                                                  " ".join(settings.reference_traits))}
    validate_cuesheet(sheet, mode, scenes=scenes)
    return sheet, report


FLAT_CURVE_RANGE = 0.05      # intensity curve max-min below this = no dynamics (matches acceptance_metrics.FLAT_RANGE)


def _flat_single_scene(scenes, curve, settings) -> bool:
    """VID-119: ONE scene, no user-set climax and a flat (or absent) intensity curve -> the drafted climax position
    would be arbitrary, so no system climax hit is created and the sheet is a single cue."""
    if len(scenes) > 1 or settings.climax_us is not None or settings.climax_scene_id:
        return False
    return (not len(curve)) or (max(curve) - min(curve) < FLAT_CURVE_RANGE)


def _hit_specs(mode, scenes, s_int, spans, dur, fms, settings, climax_us, climax_user, markers, *,
               flat_single: bool = False) -> list[dict]:
    out: list[dict] = []
    strength = settings.sync_strength if mode != "emotional" else min(settings.sync_strength, 0.3)
    thr = (1.0 - strength) * 0.5
    if mode == "emotional":
        if not flat_single:
            out.append({"t": climax_us, "kind": "climax", "weight": 0.9, "tol": max(250.0, 6 * fms),
                        "snap": "downbeat", "origin": "system", "boundary": None})
        out.append({"t": dur, "kind": "ending", "weight": 1.0, "tol": max(250.0, 6 * fms), "snap": "downbeat",
                    "origin": "system", "boundary": None})
    else:
        tol = fms if mode == "precision" else 2 * fms
        for j in range(1, len(scenes)):
            t = int(scenes[j]["start_us"])
            if not 0 < t < dur:
                continue
            btype = scenes[j].get("boundary_type", "cut")
            w = _hit_weight(float(scenes[j].get("boundary_conf", 0.5)), s_int[j] - s_int[j - 1])
            if mode == "precision":
                out.append({"t": t, "kind": "cut" if btype == "cut" else "accent", "weight": w, "tol": tol,
                            "snap": "onset" if btype == "cut" else "beat", "origin": "scene", "boundary": btype})
            elif btype == "cut" and w >= thr:
                out.append({"t": t, "kind": "cut", "weight": w, "tol": tol, "snap": "beat", "origin": "scene",
                            "boundary": btype})
        if mode == "scene_sync":
            near = next((h for h in out if abs(h["t"] - climax_us) <= fms * 1000), None)
            if flat_single:
                pass                                          # VID-119: no spurious system climax on a flat 1-scene clip
            elif near is not None:
                near.update(kind="climax", weight=max(near["weight"], 0.9), snap="downbeat")
            else:
                out.append({"t": climax_us, "kind": "climax", "weight": 0.9, "tol": tol, "snap": "downbeat",
                            "origin": "system", "boundary": None})
            out.append({"t": dur, "kind": "ending", "weight": 1.0, "tol": tol, "snap": "downbeat",
                        "origin": "system", "boundary": None})
        elif climax_user:
            out.append({"t": climax_us, "kind": "climax", "weight": 0.9, "tol": tol, "snap": "downbeat",
                        "origin": "user", "boundary": None})
    for m in markers:
        t = int(m.get("t_us", -1))
        if not 0 <= t <= dur:
            raise _bad("a manual marker lies outside the video")
        kind = m.get("kind", "accent")
        if kind not in ("accent", "impact", "climax", "cut"):
            raise _bad("manual marker kind must be accent, impact, climax or cut")
        out.append({"t": t, "kind": kind, "weight": clamp01(m.get("weight", 0.7)),
                    "tol": int(m.get("tolerance_ms", fms)), "snap": "onset", "origin": "user", "boundary": None})
    return out


def _apply_llm(cues: list[Cue], llm: Callable[[dict], Any], scenes, mode) -> tuple[list[Cue], str]:
    ctx = {"mode": mode, "cues": [{"idx": c.idx, "role": c.role, "start_us": c.start_us, "end_us": c.end_us,
                                   "intensity": [c.intensity_start, c.intensity_end]} for c in cues]}
    try:
        res = llm(ctx)
        if not isinstance(res, list):
            raise ValueError
        patched = [c.model_copy() for c in cues]
        for item in res:
            if not isinstance(item, dict) or not isinstance(item.get("idx"), int) or isinstance(item["idx"], bool):
                raise ValueError
            c = patched[item["idx"]]  # IndexError -> fallback
            if isinstance(item.get("title"), str):
                c.title = clean_user_text(item["title"], 60) or c.title
            if isinstance(item.get("prompt_hint"), str):
                c.prompt = compose_caption([c.prompt, clean_user_text(item["prompt_hint"], 120)])
        return [Cue.model_validate(c.model_dump()) for c in patched], "used"
    except Exception:  # noqa: BLE001 - any LLM failure falls back to the deterministic draft by design
        return cues, "fallback_deterministic"


# --- validation -------------------------------------------------------------------------------------------------
def parse_cuesheet(data: Any) -> CueSheet:
    """dict/CueSheet -> CueSheet, or INVALID_INPUT (unknown fields, wrong types, negative times)."""
    if isinstance(data, CueSheet):
        return data
    try:
        return CueSheet.model_validate(data)
    except ValidationError as e:
        errs = e.errors()
        where = ".".join(str(x) for x in errs[0]["loc"]) if errs else ""
        raise _bad(f"cue sheet is invalid ({errs[0]['type'] if errs else 'error'} at {where})") from None


def check_cuesheet(sheet: CueSheet, mode: str, scenes: Optional[Sequence[dict]] = None,
                   require_coverage: bool = False) -> dict:
    """Return {"errors": [...], "warnings": [...]} without raising."""
    errors: list[str] = []
    warnings: list[str] = []
    cues = sorted(sheet.cues, key=lambda c: (c.start_us, c.idx))
    for a, b in zip(cues, cues[1:]):
        if b.start_us < a.end_us:
            errors.append(f"cues {a.id} and {b.id} overlap")
        elif require_coverage and b.start_us > a.end_us:
            errors.append(f"gap between cues {a.id} and {b.id}")
    if sheet.duration_us:
        for c in cues:
            if c.end_us > sheet.duration_us:
                errors.append(f"cue {c.id} extends past the video duration")
        if require_coverage and cues and (cues[0].start_us != 0 or cues[-1].end_us != sheet.duration_us):
            errors.append("cues do not cover [0, duration]")
    for h in sheet.hit_points:
        if sheet.duration_us and h.target_us > sheet.duration_us:
            errors.append(f"hit {h.id} lies outside the video")
    cue_by = {c.id: c for c in sheet.cues}
    for h in sheet.hit_points:
        c = cue_by.get(h.cue_id)
        if c and not (c.start_us <= h.target_us <= c.end_us):
            warnings.append(f"hit {h.id} is outside its cue {c.id}")
    if mode not in MODES:
        errors.append("unknown mode")
    elif mode == "emotional":
        if len(sheet.hit_points) > 2:
            errors.append("emotional mode allows at most 2 hit points (climax, ending)")
        if any(h.kind not in ("climax", "ending") for h in sheet.hit_points):
            errors.append("emotional mode allows only climax and ending hit points")
        if sheet.duration_us and sheet.duration_us <= 60_000_000 and len(sheet.cues) > 3:
            warnings.append("emotional mode normally uses at most 3 cues up to 60 s")
    elif mode == "precision":
        if any(h.tolerance_ms <= 0 for h in sheet.hit_points):
            errors.append("precision mode needs tolerance_ms > 0 on every hit point")
    if scenes:
        starts = {int(s["start_us"]) for s in scenes}
        cue_starts = {c.start_us for c in sheet.cues if c.start_us != 0}
        if mode in ("scene_sync", "precision") and not cue_starts <= starts:
            warnings.append("some cue boundaries are not on a scene boundary")
        if mode == "precision":
            have = {h.target_us for h in sheet.hit_points}
            missing = [s["id"] for s in scenes if 0 < int(s["start_us"]) and int(s["start_us"]) not in have]
            if missing:
                warnings.append(f"{len(missing)} scene boundaries have no hit point")
        mapped = {sid for c in sheet.cues for sid in c.scene_ids}
        unmapped = [s["id"] for s in scenes if s["id"] not in mapped]
        if unmapped:
            warnings.append(f"{len(unmapped)} scenes are not mapped to a cue")
    return {"errors": errors, "warnings": warnings}


def validate_cuesheet(data: Any, mode: str, scenes: Optional[Sequence[dict]] = None,
                      require_coverage: bool = False) -> dict:
    """Validate or raise INVALID_INPUT; returns {"warnings": [...]} on success."""
    sheet = parse_cuesheet(data)
    rep = check_cuesheet(sheet, mode, scenes, require_coverage)
    if rep["errors"]:
        raise _bad("; ".join(rep["errors"][:5]))
    return {"warnings": rep["warnings"]}


def apply_cuesheet(project_id: str, base_revision_id: str, data: Any, *, author: str = "system",
                   scenes: Optional[Sequence[dict]] = None, actor: str = "ui") -> dict:
    """Validate `data` for the project's mode and append a `cuesheet.draft` revision. An invalid sheet raises
    INVALID_INPUT and creates NO revision."""
    from . import revisions, store
    p = store.get_project(project_id)
    if p is None:
        raise _bad("unknown project id")
    sheet = parse_cuesheet(data)
    validate_cuesheet(sheet, p["mode"], scenes)
    return revisions.commit(project_id, base_revision_id, "cuesheet.draft", {"cues": len(sheet.cues)}, sheet,
                            author=author, actor=actor)  # type: ignore[arg-type]
