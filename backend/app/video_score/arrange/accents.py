"""Separate accent / percussion layer (WP-20, docs/VID_PRECISION_DESIGN.md section 6.5).

CPU only, numpy plus the existing sync helpers (sync.events detector, sync.ducking, sync.intensity_shape limiter).
No GPU, no model, no third-party samples.

Three parts:
  1. synth_accent(): deterministic synthetic one-shots (impact, cymbal, riser, sub_boom, tick). Labelled
     PROVENANCE_SYNTH = "synthetic accent". Never labelled as AI generated.
  2. place_accents(): sample-exact placement into a separate layer, mixed with the music. Accent onset lands on the
     target sample. Gain is relative to the local music level REFERENCE (WP-25B / B029 cause 1: the RMS of the music
     over target +/- scoring_config.ACCENT_REF_CONTEXT_S, i.e. the music around the hit, not the 200 ms after it, which
     can be a decay gap), capped (+3 dB over that reference, absolute peak cap), density limited, optional music
     ducking, and the mix goes through a look-ahead limiter with ceiling DEFAULT_CEILING.
     Mode gating: 'emotional' is never automatic (refused unless forced=True with a reason); 'scene_sync' needs the
     user toggle (user_enabled=True); 'precision' is allowed.
  3. slice_ai_stem(): cuts one-shots from an AI percussion-only stem at confident onsets (sync.events), keeps only
     decaying hits, ranks them by confidence and strength. Labelled PROVENANCE_AI_SLICED = "AI generated accent
     (sliced)". Tested here only on synthetic stems (FIXTURE).

Every placed accent returns an AccentRecord with its measured onset (sync.events on the rendered layer) and the error.
Measurement shows timing only. Musical suitability (accents not distracting, not unnatural) needs human listening.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np

from .. import scoring_config as sc
from ..sync import as_channels, to_mono
from ..sync.ducking import apply_ducking
from ..sync.events import detect_events, nearest_event
from ..sync.intensity_shape import limit_peaks

PROVENANCE_SYNTH = "synthetic accent"
PROVENANCE_AI_SLICED = "AI generated accent (sliced)"

SYNTH_KINDS = ("impact", "cymbal", "riser", "sub_boom", "tick")
MODES = ("emotional", "scene_sync", "precision")

DEFAULT_CEILING = 0.98              # limiter ceiling of the summed mix (linear, about -0.2 dBFS)
PEAK_CAP = 0.6                      # accent peak after gain (linear, about -4.4 dBFS): hard headroom cap
MAX_OVER_MUSIC_DB = 3.0             # accent RMS over its first 200 ms may exceed the music reference by at most this
RMS_WINDOW_S = 0.2                  # accent level window (its first 200 ms)
RMS_FLOOR = 1e-3                    # -60 dBFS: reference floor when the music is (almost) silent locally
MEASURE_WINDOW_MS = 30.0            # a measured onset must lie within this distance of the target
DUCK_WINDOW_S = 0.1
MIN_DECAY_DB = 20.0                 # slicer: energy must fall by this much before the next event / 1.5 s

# kind: (default pitch Hz or None, default decay_s). B037/P1 measurement (scripts/vid_p1_accent_kinds.py, 8 real takes,
# held-out positions): impact decay 0.9 -> 0.5, cymbal 1.5 -> 0.8 and tick 0.02 -> 0.05 together with the brightness
# defaults below raise both-detector agreement, backend-only (the false-positive class) does not rise.
_DEFAULTS = {
    "impact": (110.0, 0.5),
    "cymbal": (None, 0.8),
    "riser": (110.0, 0.9),        # pitch and decay of the terminal hit
    "sub_boom": (48.0, 1.2),
    "tick": (None, 0.05),
}
_DEFAULT_BRIGHTNESS = {"impact": 0.95, "cymbal": 0.95, "tick": 0.95}     # others 0.5


class AccentForbidden(ValueError):
    """Raised when the accent layer is not allowed for the requested mode (code ACCENT_FORBIDDEN)."""
    code = "ACCENT_FORBIDDEN"


@dataclass(frozen=True, eq=False)
class Accent:
    kind: str
    provenance: str
    audio: np.ndarray                 # mono float64, peak-normalised to 1.0 before placement gain
    onset_index: int                  # sample index inside `audio` where the onset sits
    sample_rate: int
    seed: Optional[int] = None
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.audio, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class DensityLimits:
    min_spacing_s: float = 0.5        # no two accents closer than this (roughly one per beat at moderate tempo)
    max_per_10s: int = 6              # design: max_accents_per_10s, Precision default 6
    max_per_minute: int = 24


@dataclass(frozen=True)
class Placement:
    target_sample: int                # hit point, in samples of the music buffer
    accent: Union[str, Accent]        # synthetic kind name, or a prepared Accent (e.g. sliced AI one-shot)
    level_db: float = 0.0             # accent RMS over 200 ms relative to the music reference (capped by MAX_OVER_MUSIC_DB)


@dataclass(frozen=True)
class AccentRecord:
    kind: str
    provenance: str
    target_sample: int
    start_sample: int                 # where the accent buffer starts (target - onset_index)
    onset_nominal_sample: int         # = target_sample by construction
    measured_onset_sample: Optional[int]   # sync.events on the rendered layer, None if not measurable
    error_samples: Optional[int]      # measured - target
    error_ms: Optional[float]
    gain: float
    gain_db: float
    peak: float                       # accent peak after gain (<= PEAK_CAP)
    level_db: float
    pre_roll_samples: int             # onset_index (riser pre-roll length; 0 for hits)
    detector_bias_samples: int        # sync.events onset offset of this accent shape, compensated at placement
    sha256: str
    seed: Optional[int]
    truncated_at_end: bool
    forced: bool
    forced_reason: Optional[str]
    duck_db: float
    status: str = "placed"
    ref_dbfs: Optional[float] = None  # music level reference the gain was set against (RMS over target +/- ref_context_s)
    ref_context_s: Optional[float] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class AccentLayerResult:
    audio: np.ndarray                 # mix = ducked music + accent layer, limited (1-D mono or (ch, n))
    layer: np.ndarray                 # the separate accent stem, mono (n,), before the mix limiter
    sample_rate: int
    mode: str
    records: list                     # AccentRecord, placed accents only, in target order
    rejected: list                    # dicts: target_sample, kind, reason, detail, alternatives
    forced: bool = False
    forced_reason: Optional[str] = None
    ceiling: float = DEFAULT_CEILING
    max_abs_mix: float = 0.0
    clipped_samples: int = 0          # samples with |mix| > ceiling after limiting (must be 0)


# ----------------------------------------------------------------------------------------- synthesis helpers

def _env_decay(n: int, sr: int, decay_s: float) -> np.ndarray:
    """Exponential envelope that is -60 dB at decay_s."""
    return np.exp(-6.9077553 * (np.arange(n) / sr) / decay_s)


def _ramp_in(n: int, sr: int, ms: float) -> np.ndarray:
    env = np.ones(n)
    a = int(round(ms * sr / 1000.0))
    if a > 0:
        k = min(a, n)
        env[:k] = np.arange(k) / a
    return env


def _sweep(n: int, sr: int, f_start: float, f_end: float, tau_s: float) -> np.ndarray:
    """Sine with an exponential pitch glide from f_start to f_end (phase is integrated, so it is continuous)."""
    t = np.arange(n) / sr
    f = f_end + (f_start - f_end) * np.exp(-t / tau_s)
    return np.sin(2.0 * np.pi * np.cumsum(f) / sr)


def _band_noise(rng: np.random.Generator, n: int, sr: int, lo: float, hi: float) -> np.ndarray:
    """Band-limited white noise (FFT brick-wall), peak-normalised to 1."""
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    X[(f < lo) | (f > min(hi, 0.45 * sr))] = 0.0
    y = np.fft.irfft(X, n)
    return y / max(float(np.max(np.abs(y))), 1e-12)


def _impact(sr: int, rng: np.random.Generator, pitch: float, decay: float, brightness: float) -> np.ndarray:
    n = max(int(round(decay * 1.1 * sr)), 16)
    t = np.arange(n) / sr
    body = _sweep(n, sr, 1.6 * pitch, pitch, 0.03) * _env_decay(n, sr, decay)
    stab = (0.5 * np.sin(2 * np.pi * 2.76 * pitch * t) * _env_decay(n, sr, 0.35 * decay)
            + 0.3 * np.sin(2 * np.pi * 5.4 * pitch * t) * _env_decay(n, sr, 0.2 * decay)) * brightness
    click = _band_noise(rng, n, sr, 1000.0, 6000.0) * _env_decay(n, sr, 0.02) * (0.2 + 0.6 * brightness)
    return (body + stab + click) * _ramp_in(n, sr, 0.5)


def _cymbal(sr: int, rng: np.random.Generator, decay: float, brightness: float) -> np.ndarray:
    n = max(int(round(decay * 1.1 * sr)), 16)
    y = _band_noise(rng, n, sr, 3000.0, 6000.0 + 8000.0 * brightness)
    return y * _env_decay(n, sr, decay) * _ramp_in(n, sr, 1.0)


def _riser(sr: int, rng: np.random.Generator, pitch: float, decay: float, brightness: float,
           pre_s: float) -> tuple[np.ndarray, int]:
    pre_n = int(round(pre_s * sr))
    ramp = (np.arange(pre_n) / max(pre_n - 1, 1)) ** 2          # crescendo into the hit
    xs = _band_noise(rng, pre_n, sr, 400.0, 1000.0 + 7000.0 * brightness) * ramp
    hit = _impact(sr, rng, pitch, decay, brightness)
    return np.concatenate([xs, hit]), pre_n


def _sub_boom(sr: int, pitch: float, decay: float) -> np.ndarray:
    n = max(int(round(decay * 1.1 * sr)), 16)
    return _sweep(n, sr, 1.5 * pitch, pitch, 0.04) * _env_decay(n, sr, decay) * _ramp_in(n, sr, 2.0)


def _tick(sr: int, rng: np.random.Generator, decay: float, brightness: float) -> np.ndarray:
    n = max(int(round(decay * 1.1 * sr)), 16)
    t = np.arange(n) / sr
    y = (_band_noise(rng, n, sr, 2000.0, 10000.0) * _env_decay(n, sr, decay)
         + 0.5 * np.sin(2 * np.pi * (1500.0 + 1500.0 * brightness) * t) * _env_decay(n, sr, 0.5 * decay))
    return y * _ramp_in(n, sr, 0.2)


def synth_accent(kind: str, sr: int, *, seed: int = 0, pitch_hz: Optional[float] = None,
                 decay_s: Optional[float] = None, brightness: Optional[float] = None,
                 pre_roll_s: float = 1.0) -> Accent:
    """Deterministic synthetic one-shot. Same (kind, sr, seed, params) gives byte-identical audio.

    pitch_hz: fundamental for impact / riser hit / sub_boom (ignored by cymbal and tick).
    decay_s: time to -60 dB. brightness in 0..1 (partials, noise band; default per kind, _DEFAULT_BRIGHTNESS).
    pre_roll_s: riser crescendo length.
    """
    if kind not in SYNTH_KINDS:
        raise ValueError(f"unknown accent kind {kind!r}; expected one of {SYNTH_KINDS}")
    if sr < 8000:
        raise ValueError("sample rate must be >= 8000 Hz")
    if seed < 0 or int(seed) != seed:
        raise ValueError("seed must be a non-negative integer")
    p0, d0 = _DEFAULTS[kind]
    pitch = p0 if pitch_hz is None else float(np.clip(pitch_hz, 20.0, 400.0))
    decay = d0 if decay_s is None else float(np.clip(decay_s, 0.005, 4.0))
    b = float(np.clip(_DEFAULT_BRIGHTNESS.get(kind, 0.5) if brightness is None else brightness, 0.0, 1.0))
    rng = np.random.default_rng(int(seed))
    onset = 0
    if kind == "impact":
        y = _impact(sr, rng, pitch, decay, b)
    elif kind == "cymbal":
        y = _cymbal(sr, rng, decay, b)
    elif kind == "riser":
        if not 0.2 <= pre_roll_s <= 4.0:
            raise ValueError("riser pre_roll_s must be within 0.2..4.0 s")
        y, onset = _riser(sr, rng, pitch, decay, b, float(pre_roll_s))
    elif kind == "sub_boom":
        y = _sub_boom(sr, pitch, decay)
    else:
        y = _tick(sr, rng, decay, b)
    peak = float(np.max(np.abs(y)))
    if not peak > 0.0:
        raise RuntimeError(f"synthesis produced silence for {kind}")
    params = {"pitch_hz": pitch, "decay_s": decay, "brightness": b}
    if kind == "riser":
        params["pre_roll_s"] = float(pre_roll_s)
    return Accent(kind=kind, provenance=PROVENANCE_SYNTH, audio=(y / peak).astype(np.float64), onset_index=onset,
                  sample_rate=int(sr), seed=int(seed), params=params)


FIGURES = ("roll", "riser")


def render_figure(figure: str, sr: int, *, pre_roll_s: float, division_s: float, seed: int = 0,
                  terminal: str = "impact", tick_db: tuple = (-24.0, -12.0)) -> Accent:
    """One phrase gesture spanning a dense-cut cluster (arrange/cluster.py CONTINUOUS_PHRASE), as ONE Accent whose
    onset_index is the terminal accent (the cluster's resolution cut).

    roll : quiet ticks on the `division_s` grid counted back from the terminal, in crescendo from tick_db[0] to
           tick_db[1] dB relative to the terminal's peak, starting at least one division after the anchor (sample 0)
           and ending at least one division before the terminal (the terminal's onset stays a clean step: B034 guard);
           terminal = synth_accent(terminal).
    riser: synth_accent("riser", pre_roll_s=...) (noise crescendo INTO the hit; only for dissolve recipes - its
           pre-roll masks the step at the terminal, so the arranger does not choose it for cut clusters).
    Deterministic (same args -> byte-identical audio). Labelled PROVENANCE_SYNTH, kind "phrase_<figure>"."""
    if figure not in FIGURES:
        raise ValueError(f"unknown figure {figure!r}; expected one of {FIGURES}")
    if not 0.0 < float(pre_roll_s) <= 4.0:
        raise ValueError("pre_roll_s must be within (0, 4] s")
    if not float(division_s) > 0.0:
        raise ValueError("division_s must be > 0")
    if figure == "riser":
        a = synth_accent("riser", sr, seed=seed, pre_roll_s=float(np.clip(pre_roll_s, 0.2, 4.0)))
        return Accent(kind="phrase_riser", provenance=PROVENANCE_SYNTH, audio=a.audio, onset_index=a.onset_index,
                      sample_rate=int(sr), seed=int(seed), params={**a.params, "figure": "riser"})
    term = synth_accent(terminal, sr, seed=seed)
    n_pre = int(round(float(pre_roll_s) * sr))
    div = int(round(float(division_s) * sr))
    tick = synth_accent("tick", sr, seed=int(seed) + 1).audio
    pos = []
    k = 1
    while n_pre - k * div >= div:
        pos.append(n_pre - k * div)
        k += 1
    pos.sort()
    y = np.zeros(n_pre + term.audio.size, dtype=np.float64)
    y[n_pre:] += term.audio
    lo_db, hi_db = float(tick_db[0]), float(tick_db[1])
    for i, p in enumerate(pos):
        db = lo_db if len(pos) == 1 else lo_db + (hi_db - lo_db) * i / (len(pos) - 1)
        seg = tick[:max(0, min(tick.size, n_pre - p))]          # a tick never reaches into the terminal
        y[p:p + seg.size] += 10.0 ** (db / 20.0) * seg
    peak = float(np.max(np.abs(y)))
    return Accent(kind="phrase_roll", provenance=PROVENANCE_SYNTH, audio=y / peak, onset_index=n_pre,
                  sample_rate=int(sr), seed=int(seed),
                  params={"figure": "roll", "pre_roll_s": float(pre_roll_s), "division_s": float(division_s),
                          "ticks": len(pos), "tick_db": [lo_db, hi_db], "terminal": terminal})


# ----------------------------------------------------------------------------------------- placement

def _count_within(accepted: list, t: int, span: int) -> int:
    return sum(1 for a in accepted if 0 <= t - a < span)


_BIAS_CACHE: dict = {}


def detector_bias_samples(acc: Accent) -> Optional[int]:
    """Detector onset offset of this accent shape: (onset found by sync.events) - (nominal onset), in samples.

    Measured once per accent (cached by content hash) on the accent alone in a silent 1 s lead-in. Placement shifts the
    accent by this amount so the detector's onset lands on the target sample (design 6.5: 'accent onset (detector
    definition) placed sample-exactly'). None when the detector cannot find the onset (the placement is then refused).
    """
    key = (acc.sha256, int(acc.sample_rate), int(acc.onset_index))
    if key not in _BIAS_CACHE:
        sr = int(acc.sample_rate)
        lead = sr
        buf = np.zeros(lead + acc.audio.size + lead, dtype=np.float64)
        buf[lead:lead + acc.audio.size] = acc.audio
        det = detect_events(buf, sr, track_beats=False, min_confidence=0.0)
        ev = nearest_event(det.events, (lead + acc.onset_index) / sr, MEASURE_WINDOW_MS, min_confidence=0.0)
        _BIAS_CACHE[key] = None if ev is None else int(ev.sample - (lead + acc.onset_index))
    return _BIAS_CACHE[key]


def measure_onsets(layer: np.ndarray, sr: int, targets: Sequence[int]) -> list:
    """Measured onset sample for each target (sync.events on the layer), None where no event lies within the window."""
    det = detect_events(np.asarray(layer, dtype=np.float64), sr, track_beats=False, min_confidence=0.0)
    out = []
    for tg in targets:
        ev = nearest_event(det.events, tg / sr, MEASURE_WINDOW_MS, min_confidence=0.0)
        out.append(None if ev is None else int(ev.sample))
    return out


def place_accents(music, sr: int, placements: Sequence[Placement], *, mode: str, forced: bool = False,
                  forced_reason: Optional[str] = None, user_enabled: bool = False,
                  density: DensityLimits = DensityLimits(), duck: bool = False, duck_depth_db: float = 1.5,
                  duck_release_ms: float = 70.0, ceiling: float = DEFAULT_CEILING, peak_cap: float = PEAK_CAP,
                  seed: int = 0, measure: bool = True, max_over_music_db: float = MAX_OVER_MUSIC_DB,
                  ref_context_s: Optional[float] = None) -> AccentLayerResult:
    """Place accents on hit points into a separate layer and mix with the music.

    music: 1-D (n,) mono, or (ch, n) / (n, ch) multichannel. Returns mix in the same layout family (1-D for mono).
    Mode gating: 'emotional' raises AccentForbidden unless forced=True with a non-empty forced_reason (recorded on
    every record). 'scene_sync' raises unless user_enabled=True (user toggle, default off). 'precision' is allowed.
    Rejected placements (out of range, pre-roll before the start, density) are returned in `rejected`, never silently
    dropped and never inserted to satisfy a test.
    max_over_music_db: musical cap of the accent 200 ms RMS over the local music RMS (default MAX_OVER_MUSIC_DB; the
    arranger passes scoring_config.ACCENT_MAX_OVER_MUSIC_DB for its WP-24 adaptive gain ladder). peak_cap still binds.
    ref_context_s: half-width of the music level reference around the target (default
    scoring_config.ACCENT_REF_CONTEXT_S = the WP-24 / B029 context, 0.5 s). B029 cause 1: the reference used to be the
    200 ms AFTER the target; in a decay gap that made "+6 dB over the music" mean +6 dB over near-silence.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "emotional":
        if not forced:
            raise AccentForbidden("ACCENT_FORBIDDEN: emotional mode never places accents automatically "
                                  "(pass forced=True with a reason to override)")
        if not (forced_reason and forced_reason.strip()):
            raise AccentForbidden("ACCENT_FORBIDDEN: forced accents in emotional mode need a recorded forced_reason")
    if mode == "scene_sync" and not user_enabled:
        raise AccentForbidden("ACCENT_FORBIDDEN: scene_sync accent layer is a user toggle (default off)")
    if not 0.0 < ceiling <= 1.0 or not 0.0 < peak_cap <= ceiling:
        raise ValueError("need 0 < peak_cap <= ceiling <= 1")
    src = np.asarray(music)
    ch = as_channels(src)                          # (ch, n) float64
    n = ch.shape[1]
    mono = ch.mean(axis=0)
    w = max(1, int(round(RMS_WINDOW_S * sr)))
    cw = max(1, int(round(float(sc.ACCENT_REF_CONTEXT_S if ref_context_s is None else ref_context_s) * sr)))
    layer = np.zeros(n, dtype=np.float64)
    min_gap = int(round(density.min_spacing_s * sr))
    span10, span60 = int(round(10 * sr)), int(round(60 * sr))

    records_pre: list = []
    rejected: list = []
    accepted_targets: list = []
    order = sorted(range(len(placements)), key=lambda i: (placements[i].target_sample, i))
    for idx in order:
        pl = placements[idx]
        tg = int(pl.target_sample)
        if isinstance(pl.accent, Accent):
            acc = pl.accent
        else:
            acc = synth_accent(str(pl.accent), sr, seed=int(seed) + idx)
        kind = acc.kind

        def reject(reason, detail, alternatives=()):
            rejected.append({"target_sample": tg, "kind": kind, "reason": reason, "detail": detail,
                             "alternatives": list(alternatives)})

        if not 0 <= tg < n:
            reject("TARGET_OUTSIDE_MUSIC", f"target {tg} outside 0..{n - 1}")
            continue
        bias = detector_bias_samples(acc)
        if bias is None:
            reject("ACCENT_NOT_MEASURABLE", "sync.events does not find this accent's onset; not placed",
                   ["use a different accent shape", "report the hit as unresolved"])
            continue
        start = tg - acc.onset_index - bias          # detector onset (start + onset_index + bias) lands on tg
        if start < 0:
            reject("PRE_ROLL_BEFORE_START", f"pre-roll {acc.onset_index} samples starts before sample 0",
                   ["move the hit later", "use a hit accent without pre-roll"])
            continue
        if start >= n:
            reject("TARGET_OUTSIDE_MUSIC", "accent onset (after detector compensation) lies past the music end",
                   ["extend the music", "move the hit earlier"])
            continue
        if accepted_targets and tg - accepted_targets[-1] < min_gap:
            reject("DENSITY_CONFLICT", "closer than min_spacing_s to the previous accent",
                   ["merge with the previous accent", "move to the nearest bar downbeat",
                    "report the hit as unresolved (Precision)"])
            continue
        if _count_within(accepted_targets, tg, span10) >= density.max_per_10s:
            reject("DENSITY_CONFLICT", f"more than {density.max_per_10s} accents in 10 s",
                   ["thin the accent layer", "report the excess hits as unresolved"])
            continue
        if _count_within(accepted_targets, tg, span60) >= density.max_per_minute:
            reject("DENSITY_CONFLICT", f"more than {density.max_per_minute} accents per minute",
                   ["thin the accent layer", "report the excess hits as unresolved"])
            continue
        seg = acc.audio[acc.onset_index:acc.onset_index + w]
        rms_a = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
        peak_a = float(np.max(np.abs(acc.audio)))
        if rms_a <= 0.0 or peak_a <= 0.0:
            reject("SILENT_ACCENT", "accent has no energy in its first 200 ms")
            continue
        m_win = mono[max(0, tg - cw):min(n, tg + cw)]     # the music AROUND the hit (B029 cause 1)
        rms_m = float(np.sqrt(np.mean(m_win ** 2))) if m_win.size else 0.0
        ref = max(rms_m, RMS_FLOOR)
        g_target = ref * 10.0 ** (pl.level_db / 20.0) / rms_a
        g_cap_rms = ref * 10.0 ** (float(max_over_music_db) / 20.0) / rms_a
        g_cap_peak = peak_cap / peak_a
        gain = float(min(g_target, g_cap_rms, g_cap_peak))
        end = min(n, start + acc.audio.size)
        truncated = start + acc.audio.size > n
        lo = max(0, start)
        layer[lo:end] += gain * acc.audio[lo - start:end - start]
        accepted_targets.append(tg)
        records_pre.append({"placement": idx, "acc": acc, "tg": tg, "start": start, "gain": gain, "bias": int(bias),
                            "peak": gain * peak_a, "truncated": truncated, "level_db": float(pl.level_db),
                            "ref_dbfs": round(20.0 * float(np.log10(ref)), 3)})

    # --- measurement on the separate layer (sync.events), never on the mixed buffer
    targets = [r["tg"] for r in records_pre]
    measured = measure_onsets(layer, sr, targets) if (measure and targets) else [None] * len(targets)

    # --- ducking of the music under each accent (optional, music bus only)
    duck_db = 0.0
    if duck and targets:
        regions = [(t / sr, t / sr + DUCK_WINDOW_S) for t in targets]
        music_ducked, _g = apply_ducking(ch, sr, regions, depth_db=duck_depth_db, attack_ms=10.0,
                                         release_ms=duck_release_ms, lookahead_ms=0.0)
        duck_db = float(duck_depth_db)
    else:
        music_ducked = ch

    mix = music_ducked + layer[None, :]
    mix = limit_peaks(mix, sr, ceiling)            # look-ahead limiter, max |mix| <= ceiling
    max_abs = float(np.max(np.abs(mix))) if mix.size else 0.0
    clipped = int(np.count_nonzero(np.abs(mix) > ceiling + 1e-12))

    records = []
    for r, meas in zip(records_pre, measured):
        acc = r["acc"]
        err = None if meas is None else int(meas - r["tg"])
        records.append(AccentRecord(
            kind=acc.kind, provenance=acc.provenance, target_sample=r["tg"], start_sample=int(r["start"]),
            onset_nominal_sample=r["tg"], measured_onset_sample=meas, error_samples=err,
            error_ms=None if err is None else round(err * 1000.0 / sr, 4), gain=round(r["gain"], 9),
            gain_db=round(20.0 * np.log10(max(r["gain"], 1e-12)), 4), peak=round(r["peak"], 6),
            level_db=r["level_db"], pre_roll_samples=int(acc.onset_index), detector_bias_samples=r["bias"],
            sha256=acc.sha256,
            seed=acc.seed, truncated_at_end=r["truncated"], forced=bool(forced and mode == "emotional"),
            forced_reason=forced_reason if (forced and mode == "emotional") else None, duck_db=duck_db,
            ref_dbfs=r["ref_dbfs"], ref_context_s=round(cw / sr, 6)))

    out = mix[0] if ch.shape[0] == 1 else mix
    return AccentLayerResult(audio=out, layer=layer, sample_rate=int(sr), mode=mode, records=records,
                             rejected=rejected, forced=bool(forced and mode == "emotional"),
                             forced_reason=forced_reason if (forced and mode == "emotional") else None,
                             ceiling=float(ceiling), max_abs_mix=max_abs, clipped_samples=clipped)


# ----------------------------------------------------------------------------------------- AI stem slicer

def slice_ai_stem(stem, sr: int, *, max_slices: int = 12, pre_ms: float = 5.0, post_ms: float = 1500.0,
                  min_confidence: float = 0.5, min_decay_db: float = MIN_DECAY_DB, peak_cap: float = 1.0
                  ) -> tuple[list, dict]:
    """Cut one-shots from a percussion-only AI stem at confident onsets (sync.events.detect_events).

    A candidate is kept only if its energy decays by >= min_decay_db before the next detected event or post_ms,
    whichever is first (sustained material is rejected). Returns (accents ranked best first, report). Each accent is
    labelled PROVENANCE_AI_SLICED and has its onset at onset_index = pre-roll.
    """
    mono = to_mono(stem)
    report = {"detected": 0, "candidates": 0, "kept": 0, "rejected": {}}

    def rej(why):
        report["rejected"][why] = report["rejected"].get(why, 0) + 1

    if mono.size < int(0.5 * sr):
        report["notes"] = ["stem_too_short"]
        return [], report
    det = detect_events(mono, sr, track_beats=False, min_confidence=min_confidence)
    report["detected"] = len(det.events)
    evs = sorted(det.events, key=lambda e: e.sample)
    pre = int(round(pre_ms * sr / 1000.0))
    post = int(round(post_ms * sr / 1000.0))
    head_n = max(1, int(round(0.03 * sr)))
    tail_n = max(1, int(round(0.1 * sr)))
    cands = []
    for i, e in enumerate(evs):
        if e.confidence < min_confidence:
            continue
        report["candidates"] += 1
        s = e.sample
        nxt = evs[i + 1].sample if i + 1 < len(evs) else None
        end = s + post
        if nxt is not None:
            end = min(end, nxt)
        if end - s < int(0.3 * sr):
            rej("TOO_SHORT_BEFORE_NEXT_EVENT")
            continue
        if end > mono.size or s - pre < 0:
            rej("WINDOW_OUTSIDE_STEM")
            continue
        head = float(np.max(np.abs(mono[s:s + head_n])))
        tail = float(np.sqrt(np.mean(mono[end - tail_n:end] ** 2)))
        decay = float(20.0 * np.log10(max(head, 1e-12) / max(tail, 1e-12)))
        if decay < min_decay_db:
            rej("NOT_DECAYING")
            continue
        clip = mono[s - pre:end].astype(np.float64).copy()
        fade = min(clip.size, int(round(0.01 * sr)))
        clip[clip.size - fade:] *= np.linspace(1.0, 0.0, fade)
        pk = float(np.max(np.abs(clip)))
        if not pk > 0.0:
            rej("SILENT_CLIP")
            continue
        cands.append((e, s, clip / pk * peak_cap, pre, decay))
    cands.sort(key=lambda c: (-c[0].confidence, -c[0].strength_db, c[1]))
    report["rejected"]["RANKED_OUT"] = max(0, len(cands) - max_slices)
    if report["rejected"]["RANKED_OUT"] == 0:
        del report["rejected"]["RANKED_OUT"]
    out = []
    for rank, (e, s, clip, onset, decay) in enumerate(cands[:max_slices], start=1):
        out.append(Accent(kind="ai_sliced", provenance=PROVENANCE_AI_SLICED, audio=clip, onset_index=onset,
                          sample_rate=int(sr), seed=None,
                          params={"post_ms": post_ms, "pre_ms": pre_ms, "min_decay_db": min_decay_db},
                          meta={"source_sample": int(s), "confidence": round(float(e.confidence), 4),
                                "strength_db": round(float(e.strength_db), 3), "decay_db": round(decay, 2),
                                "rank": rank, "detector_kind": e.kind}))
    report["kept"] = len(out)
    return out, report
