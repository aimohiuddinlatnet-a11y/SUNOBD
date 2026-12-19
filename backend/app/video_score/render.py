"""Offline render of a cue sheet + music takes through the WP-06 sync layer (WP-07).

Deterministic and offline: no network, no GPU. The heavy lifting is ``sync.render_plan.render_plan``; this module
adds (1) the cue sheet -> segments/hit-points/duration plumbing, (2) the exact-duration guarantee, (3) cue stems that
partition the final music so they sum back to it, (4) the dialogue + music float mix (dialogue never altered except
by a single documented peak-protection gain) and (5) ffmpeg based decoding of the source audio.

FIXTURE tests only prove the maths and the container handling, not AI music quality.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from . import media
from .media import IN_ARGS, MediaError
from .models import CueSheet, HitPoint
from .sync import as_channels
from .sync.duration import parse_fps, target_samples
from .sync.metrics import SyncReport
from .sync.render_plan import MusicSegment, RenderResult, RenderSettings, render_plan

PEAK_CEILING_DB = -1.0          # VID-081: no clipping, peak <= -1 dBFS
STEM_XFADE_S = 0.02             # complementary linear cross-fade between neighbouring cue stems


# ----------------------------------------------------------------------------- decode helpers

def video_duration_s(path: Union[str, Path], *, roots=None) -> float:
    """Exact video duration in seconds (video stream duration, else container duration)."""
    p = media.confine(path, roots=roots)
    d = media.ffprobe_json(p, ["-show_entries", "stream=codec_type,duration,nb_frames,avg_frame_rate:format=duration"])
    for s in d.get("streams", []):
        if s.get("codec_type") == "video":
            if s.get("duration") not in (None, "N/A"):
                return float(s["duration"])
            break
    return float(d["format"]["duration"])


def decode_audio(path: Union[str, Path], sr: int, channels: int, *, roots=None, timeout: float = 300.0) -> Optional[np.ndarray]:
    """Decode the first audio stream to float64 (n, channels) at ``sr``; None if the file has no audio stream."""
    p = media.confine(path, roots=roots)
    d = media.ffprobe_json(p, ["-select_streams", "a", "-show_entries", "stream=index"])
    if not d.get("streams"):
        return None
    info = media.find_ffmpeg()
    r = media.run_tool([info.ffmpeg, "-hide_banner", "-nostdin", "-v", "error", *IN_ARGS, "-i", str(p), "-map", "0:a:0",
                        "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "pipe:1"],
                       timeout=timeout, max_stdout=1 << 30)
    if r.returncode != 0 or r.truncated:
        raise MediaError("TOOL_FAILED", "audio could not be decoded", (r.stderr.strip().splitlines() or [""])[-1][:200])
    a = np.frombuffer(r.stdout, dtype="<f4").astype(np.float64)
    return a[: (len(a) // channels) * channels].reshape(-1, channels)


# ----------------------------------------------------------------------------- cue sheet render

TakeLike = Union[MusicSegment, tuple]

TAIL_GUARD_S = 0.005            # VID-064: the last 50 samples of a fade/ring-out must sit below -90 dBFS
TAIL_GUARD_FLOOR = 10 ** (-100 / 20)


def tail_guard(a: np.ndarray, sr: int, ending: str) -> np.ndarray:
    """Cubic 5 ms taper to exact zero on the last samples of a fade / ring-out ending.

    The sync layer's 2 s equal-power fade is still at about -68 dBFS 50 samples before the end (cosine law); this
    brings the final samples below -90 dBFS without a step (the taper starts from an already inaudible level).
    Hard-stop endings and silent tails are returned untouched."""
    if ending not in ("fade", "ring_out") or a.shape[0] < 8:
        return a
    n = min(int(round(TAIL_GUARD_S * sr)), a.shape[0])
    if float(np.max(np.abs(a[-n:]))) <= TAIL_GUARD_FLOOR:
        return a
    out = np.array(a, copy=True)
    out[-n:] *= ((np.arange(n)[::-1] / n) ** 3)[:, None]
    return out


def _as_segment(t: TakeLike) -> MusicSegment:
    if isinstance(t, MusicSegment):
        return t
    audio, sr, *rest = t
    return MusicSegment(np.asarray(audio), int(sr), rest[0] if rest else None)


@dataclass(eq=False)
class ScoreRender:
    audio: np.ndarray                     # (n, channels) float64, exactly round(duration_s * sample_rate) samples
    sample_rate: int
    duration_s: float
    report: SyncReport
    hit_points: list
    cue_windows: list = field(default_factory=list)   # [(cue_id, start_s, end_s)] in cue order
    used_cues: list = field(default_factory=list)
    # WP-19/21 arrangement (None when the project is not arranged): music part and the separate accent stem.
    # music_audio + accent_stem == audio exactly (the accent stem carries the limiter's gain change around accents).
    music_audio: Optional[np.ndarray] = None
    accent_stem: Optional[np.ndarray] = None
    arrangement: Optional[dict] = None    # {"arrangement_id", "revision_id", "accent_layer": bool, ...}

    @property
    def samples(self) -> int:
        return int(self.audio.shape[0])


@dataclass(eq=False)
class RenderArrangement:
    """What the arranger hands to the render (WP-21). The arranged takes already carry the policy-checked warp,
    phase alignment, bar edits and composited repaints, so the render joins them at their EXACT cue starts and does
    not warp them again (no hit points go to the sync layer: re-anchoring would move verified events). The accent
    layer (mono, output timeline, at `accent_sr`) is mixed after the music render as a separate, labelled stem."""
    arrangement_id: str
    revision_id: str
    accent_layer: Optional[np.ndarray] = None
    accent_sr: int = 48000
    end_marker_s: Optional[float] = None
    labels: dict = field(default_factory=dict)


def _join_at_cue_starts(cues, takes: Mapping[str, TakeLike], sr: int, ch: int) -> np.ndarray:
    """Arranged takes placed at their exact cue starts (crossfade_at: unity from the cue start, previous take faded
    out underneath over 250 ms). Returns (ch, n)."""
    import librosa
    from .sync import as_channels as _ac
    from .sync.crossfade import crossfade_at
    music = None
    for c in cues:
        seg = _as_segment(takes[c.id])
        a = _ac(np.asarray(seg.audio, dtype=np.float64))
        if seg.sample_rate != sr:
            a = np.stack([librosa.resample(x.astype(np.float32), orig_sr=seg.sample_rate, target_sr=sr)
                          for x in a]).astype(np.float64)
        if ch == 1 and a.shape[0] > 1:
            a = a.mean(axis=0, keepdims=True)
        elif ch == 2 and a.shape[0] == 1:
            a = np.repeat(a, 2, axis=0)
        a = a[:ch]
        st = c.start_us / 1e6
        if music is None:
            pad = int(round(st * sr))
            music = np.concatenate([np.zeros((ch, pad)), a], axis=1) if pad > 0 else a
        else:
            music, _ = crossfade_at(music, a, st, sr, int(0.25 * sr))
    return music


def _render_arranged(cuesheet: CueSheet, cues, used, takes, dur: float, s: RenderSettings, dialogue_regions,
                     arr: RenderArrangement) -> ScoreRender:
    from .sync.intensity_shape import limit_peaks
    sr, ch = s.sample_rate, s.channels
    music = _join_at_cue_starts(used, takes, sr, ch)
    end_hit = next((h for h in cuesheet.hit_points if h.kind == "ending"), None)
    s2 = replace(s, end_marker_s=s.end_marker_s if s.end_marker_s is not None else
                 (arr.end_marker_s if arr.end_marker_s is not None else
                  (end_hit.target_us / 1e6 if end_hit else None)))
    res: RenderResult = render_plan([MusicSegment(music, sr, None, "arranged")], [], list(dialogue_regions),
                                    float(dur), s2)
    res.report.warnings.append({"code": "ARRANGED", "arrangement_id": arr.arrangement_id,
                                "detail": "hits are verified in the arrangement report (measured on this render)"})
    for c in cues:
        if c.id not in takes:
            res.report.warnings.append({"code": "CUE_WITHOUT_TAKE", "cue_id": c.id})
    m = np.asarray(res.audio, dtype=np.float64)
    m = m[:, None] if m.ndim == 1 else m
    n = target_samples(float(dur), res.sample_rate)
    if m.shape[0] != n:
        raise MediaError("TOOL_FAILED", f"render length {m.shape[0]} != expected {n} samples")
    m = tail_guard(m, res.sample_rate, s.ending)
    stem = None
    out = m
    if arr.accent_layer is not None and np.any(arr.accent_layer):
        layer = np.asarray(arr.accent_layer, dtype=np.float64).reshape(-1)
        if arr.accent_sr != sr:
            import librosa
            layer = librosa.resample(layer.astype(np.float32), orig_sr=arr.accent_sr, target_sr=sr).astype(np.float64)
        lay = np.zeros(n)
        k = min(n, layer.size)
        lay[:k] = layer[:k]
        mix = limit_peaks((m + lay[:, None]).T, sr, s.ceiling).T      # look-ahead limiter: timing unchanged
        out = np.asarray(mix, dtype=np.float64)
        stem = out - m                                                  # music_audio + accent_stem == audio
    wins = [(c.id, c.start_us / 1e6, c.end_us / 1e6) for c in cues]
    return ScoreRender(out, res.sample_rate, float(dur), res.report, list(cuesheet.hit_points), wins,
                       [c.id for c in used], music_audio=(m if stem is not None else None), accent_stem=stem,
                       arrangement={"arrangement_id": arr.arrangement_id, "revision_id": arr.revision_id,
                                    "accent_layer": stem is not None, **arr.labels})


def render_cuesheet(cuesheet: CueSheet, takes: Mapping[str, TakeLike], *, duration_s: Optional[float] = None,
                    settings: Optional[RenderSettings] = None, dialogue_regions: Sequence = (),
                    arrangement: Optional[RenderArrangement] = None) -> ScoreRender:
    """Render the music of ``cuesheet`` to the exact video duration.

    ``takes`` maps cue id -> (audio, sample_rate[, tempo_bpm]) or MusicSegment; cues without a take are skipped (and
    listed in ``report.warnings``). ``duration_s`` defaults to ``cuesheet.duration_us``; one of them is required.
    ``dialogue_regions`` is a list of (start_s, end_s): the music is ducked there (WP-06 ducking).
    """
    dur = duration_s if duration_s is not None else (cuesheet.duration_us / 1e6 if cuesheet.duration_us else None)
    if not dur or dur <= 0:
        raise MediaError("BAD_ARGUMENT", "a positive video duration is required (cue sheet duration_us or duration_s)")
    cues = sorted(cuesheet.cues, key=lambda c: (c.start_us, c.idx))
    used = [c for c in cues if c.id in takes]
    if not used:
        raise MediaError("BAD_ARGUMENT", "no music take is available for any cue")
    if arrangement is not None:
        return _render_arranged(cuesheet, cues, used, takes, float(dur),
                                settings or RenderSettings(channels=2, fps=cuesheet.fps or "25/1"), dialogue_regions,
                                arrangement)
    # each take starts at its cue start (it was generated with a tail pad; joining at the end of the previous take
    # would start the next cue several seconds late - found on the first real run, B018)
    segs = [replace(_as_segment(takes[c.id]), start_s=(c.start_us / 1e6 if k else None)) for k, c in enumerate(used)]
    s = settings or RenderSettings(channels=2, fps=cuesheet.fps or "25/1")
    res: RenderResult = render_plan(segs, list(cuesheet.hit_points), list(dialogue_regions), float(dur), s)
    for c in cues:
        if c.id not in takes:
            res.report.warnings.append({"code": "CUE_WITHOUT_TAKE", "cue_id": c.id})
    a = np.asarray(res.audio, dtype=np.float64)
    a = a[:, None] if a.ndim == 1 else a
    n = target_samples(float(dur), res.sample_rate)
    if a.shape[0] != n:                                   # defensive: the sync layer already forces this
        raise MediaError("TOOL_FAILED", f"render length {a.shape[0]} != expected {n} samples")
    a = tail_guard(a, res.sample_rate, s.ending)
    return ScoreRender(a, res.sample_rate, float(dur), res.report, res.hit_points,
                       [(c.id, c.start_us / 1e6, c.end_us / 1e6) for c in cues], [c.id for c in used])


# ----------------------------------------------------------------------------- stems

def stem_weights(n: int, sr: int, windows: Sequence[tuple]) -> np.ndarray:
    """(k, n) weights, one per cue window, that sum to exactly 1 at every sample (telescoping cross-fades)."""
    k = len(windows)
    if k == 0:
        return np.zeros((0, n))
    t = np.arange(n) / sr
    bounds = [(windows[i][2] + windows[i + 1][1]) / 2.0 for i in range(k - 1)]
    bounds = list(np.maximum.accumulate(bounds)) if bounds else []

    def step(b):                                          # 0 before b, 1 after, linear over STEM_XFADE_S
        return np.clip((t - b) / STEM_XFADE_S + 0.5, 0.0, 1.0)

    s = [np.ones(n)] + [1.0 - step(b) for b in bounds] + [np.zeros(n)]   # s[i] = 1 while cue i-1 not yet over
    return np.stack([s[i] - s[i + 1] for i in range(k)])


def cue_stems(render: ScoreRender) -> list[tuple[str, np.ndarray]]:
    """Per-cue music stems (post sync + ducking). They sum to ``render.audio`` (float precision). Music only."""
    wins = [w for w in render.cue_windows if w[0] in set(render.used_cues)]
    w = stem_weights(render.samples, render.sample_rate, wins)
    music = render.audio if render.music_audio is None else render.music_audio   # accents are their own stem
    return [(wins[i][0], music * w[i][:, None]) for i in range(len(wins))]


# ----------------------------------------------------------------------------- dialogue + music mix

@dataclass
class MixResult:
    audio: np.ndarray            # (n, ch) mixed float64, peak <= PEAK_CEILING_DB
    gain: float                  # single scalar applied to the whole mix for peak protection (1.0 = untouched)
    peak_dbfs: float


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def match_channels(a: np.ndarray, ch: int) -> np.ndarray:
    if a.shape[1] == ch:
        return a
    if ch == 1:
        return a.mean(axis=1, keepdims=True)
    return np.repeat(a[:, :1], ch, axis=1) if a.shape[1] == 1 else a[:, :ch]


def mix_dialogue_and_music(music: np.ndarray, dialogue: Optional[np.ndarray], *, dialogue_gain_db: float = 0.0) -> MixResult:
    """music (already ducked by the sync layer) + original dialogue/audio, in float.

    The dialogue is only multiplied by ``dialogue_gain_db`` (default 0 dB). If the sum would exceed -1 dBFS the whole
    mix gets ONE scalar gain (reported); nothing else touches the dialogue, so a null test against it holds exactly
    (when gain == 1; the null test is done on the written file, see tests). Without dialogue the music passes through with the same peak protection.
    """
    m = np.asarray(music, dtype=np.float64)
    if dialogue is None:
        mix, d = m.copy(), None
    else:
        d = match_channels(np.asarray(dialogue, dtype=np.float64), m.shape[1]) * 10 ** (dialogue_gain_db / 20)
        if d.shape[0] < m.shape[0]:
            d = np.vstack([d, np.zeros((m.shape[0] - d.shape[0], m.shape[1]))])
        d = d[: m.shape[0]]
        mix = m + d
    ceil = 10 ** (PEAK_CEILING_DB / 20)
    pk = float(np.max(np.abs(mix))) if mix.size else 0.0
    gain = 1.0 if pk <= ceil else ceil / pk
    out = mix * gain
    return MixResult(out, gain, _db(float(np.max(np.abs(out))) if out.size else 0.0))
