"""Deterministic DSP mashup of two library tracks (REM-015). CPU only, no model, no GPU.

Pipeline: load a section of each source (full mix or one Demucs stem) as 44.1 kHz stereo, estimate tempo and key with
music_tools.estimate_tempo_key, time-stretch the follower to the reference tempo (librosa phase vocoder, octave-folded
so a half/double-time estimate does not cause a 2x stretch) and pitch-shift it to the reference key (relative major/
minor aware, within +-6 semitones), then either layer the two (mode 'layer') or play A then B with an equal-power
crossfade (mode 'crossfade'). The result is peak-limited to -1 dBFS by gain only (no clipping, no dynamics).

The rights gate lives in app/api/routes_mashup.py; this module only does audio. The tempo/key figures are DSP
estimates (see music_tools), so the plan records them and the ratio actually applied.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

SR = 44100
MAX_SECTION_S = 300.0
MODES = ("layer", "crossfade")
TEMPO_RATIO_LIMIT = (0.5, 2.0)
MAX_KEY_SHIFT = 6
PEAK_CEILING = 10 ** (-1.0 / 20)  # -1 dBFS


class MashupError(ValueError):
    pass


def _load(path: Path, start_s: float, end_s: Optional[float]) -> np.ndarray:
    import librosa

    dur = None if end_s is None else max(0.0, end_s - start_s)
    if dur is not None and dur < 0.5:
        raise MashupError("a section must be at least 0.5 s long")
    try:
        y, _ = librosa.load(str(path), sr=SR, mono=False, offset=float(start_s), duration=dur if dur else MAX_SECTION_S)
    except Exception as exc:  # noqa: BLE001 - decoder failures are the caller's bad input
        raise MashupError("the audio could not be decoded") from exc
    y = np.atleast_2d(y).astype(np.float32)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    y = y[:2]
    if y.shape[1] < SR // 2:
        raise MashupError("the selected section is too short (under 0.5 s)")
    if y.shape[1] > MAX_SECTION_S * SR:
        y = y[:, : int(MAX_SECTION_S * SR)]
    return y


def parse_key(key: Optional[str]) -> Optional[tuple[int, str]]:
    from .music_tools import NOTE_NAMES

    if not key:
        return None
    try:
        name, mode = key.split()
        return NOTE_NAMES.index(name), mode
    except (ValueError, AttributeError):
        return None


def key_shift_semitones(ref_key: Optional[str], other_key: Optional[str]) -> Optional[int]:
    """Semitones to move `other` so its tonal centre matches `ref` (minor is compared via its relative major)."""
    a, b = parse_key(ref_key), parse_key(other_key)
    if a is None or b is None:
        return None
    pa = (a[0] + (3 if a[1] == "minor" else 0)) % 12
    pb = (b[0] + (3 if b[1] == "minor" else 0)) % 12
    d = (pa - pb) % 12
    return d - 12 if d > 6 else d


def tempo_rate(ref_bpm: Optional[float], other_bpm: Optional[float]) -> Optional[float]:
    """Stretch rate for `other` so it matches `ref` (rate>1 = faster), octave-folded into [0.7071, 1.4142)."""
    if not ref_bpm or not other_bpm or ref_bpm <= 0 or other_bpm <= 0:
        return None
    r = ref_bpm / other_bpm
    while r >= math.sqrt(2):
        r /= 2
    while r < 1 / math.sqrt(2):
        r *= 2
    return r


def _analyse_array(y: np.ndarray) -> dict[str, Any]:
    import soundfile as sf

    from .music_tools import MusicToolError, estimate_tempo_key

    with tempfile.TemporaryDirectory(prefix="l23mash_") as d:
        p = Path(d) / "sec.wav"
        sf.write(str(p), y.T, SR, subtype="PCM_16")
        try:
            return estimate_tempo_key(p)
        except MusicToolError as exc:
            raise MashupError(str(exc)) from None


def _stretch(y: np.ndarray, rate: float) -> np.ndarray:
    import librosa

    return np.stack([librosa.effects.time_stretch(c, rate=rate) for c in y]).astype(np.float32)


def _shift(y: np.ndarray, n: int) -> np.ndarray:
    import librosa

    return np.stack([librosa.effects.pitch_shift(c, sr=SR, n_steps=n) for c in y]).astype(np.float32)


def _fit_peak(y: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    return y * (PEAK_CEILING / pk) if pk > PEAK_CEILING else y


def _fades(y: np.ndarray, ms: float = 8.0) -> np.ndarray:
    n = min(int(SR * ms / 1000), y.shape[1] // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y = y.copy()
        y[:, :n] *= ramp
        y[:, -n:] *= ramp[::-1]
    return y


def make_mashup(a_path: Path, b_path: Path, *, a_range=(0.0, None), b_range=(0.0, None), mode: str = "layer",
                crossfade_s: float = 4.0, reference: str = "a", match_tempo: bool = True, match_key: bool = True,
                analyse: Callable[[np.ndarray], dict[str, Any]] = _analyse_array) -> tuple[np.ndarray, dict[str, Any]]:
    """Returns (stereo float32 array at SR, plan). `plan` records every estimate and operation that was applied."""
    if mode not in MODES:
        raise MashupError(f"mode must be one of {list(MODES)}")
    if reference not in ("a", "b"):
        raise MashupError("reference must be 'a' or 'b'")
    if not (0.0 <= crossfade_s <= 8.0):
        raise MashupError("crossfade_s must be between 0 and 8")
    a = _load(a_path, float(a_range[0]), a_range[1])
    b = _load(b_path, float(b_range[0]), b_range[1])
    ana_a, ana_b = analyse(a), analyse(b)
    plan: dict[str, Any] = {"mode": mode, "reference": reference, "sr": SR,
                            "a": {"tempo_bpm": ana_a.get("tempo_bpm"), "key": ana_a.get("key"), "seconds": round(a.shape[1] / SR, 3)},
                            "b": {"tempo_bpm": ana_b.get("tempo_bpm"), "key": ana_b.get("key"), "seconds": round(b.shape[1] / SR, 3)},
                            "estimates_note": "tempo and key are DSP estimates (librosa); verify by ear before relying on them",
                            "tempo_rate_applied": None, "key_shift_applied": None, "skipped": []}
    ref, oth, ref_a, oth_a = (a, b, ana_a, ana_b) if reference == "a" else (b, a, ana_b, ana_a)
    if match_tempo:
        rate = tempo_rate(ref_a.get("tempo_bpm"), oth_a.get("tempo_bpm"))
        if rate is None:
            plan["skipped"].append("tempo: no estimate for one of the sources")
        elif not (TEMPO_RATIO_LIMIT[0] <= rate <= TEMPO_RATIO_LIMIT[1]):
            plan["skipped"].append(f"tempo: rate {rate:.3f} outside {TEMPO_RATIO_LIMIT}")
        elif abs(rate - 1.0) > 0.005:
            oth = _stretch(oth, rate)
            plan["tempo_rate_applied"] = round(rate, 5)
    if match_key:
        n = key_shift_semitones(ref_a.get("key"), oth_a.get("key"))
        if n is None:
            plan["skipped"].append("key: no estimate for one of the sources")
        elif abs(n) > MAX_KEY_SHIFT:
            plan["skipped"].append(f"key: shift {n} outside +-{MAX_KEY_SHIFT}")
        elif n != 0:
            oth = _shift(oth, n)
            plan["key_shift_applied"] = n
    a2, b2 = (ref, oth) if reference == "a" else (oth, ref)
    if mode == "layer":
        n = max(a2.shape[1], b2.shape[1])
        out = np.zeros((2, n), dtype=np.float32)
        out[:, : a2.shape[1]] += a2 * 0.6
        out[:, : b2.shape[1]] += b2 * 0.6
    else:
        x = min(int(crossfade_s * SR), a2.shape[1], b2.shape[1])
        n = a2.shape[1] + b2.shape[1] - x
        out = np.zeros((2, n), dtype=np.float32)
        out[:, : a2.shape[1]] += a2
        if x:
            t = np.linspace(0.0, math.pi / 2, x, dtype=np.float32)
            out[:, a2.shape[1] - x: a2.shape[1]] *= np.cos(t)
            b2 = b2.copy()
            b2[:, :x] *= np.sin(t)
        out[:, a2.shape[1] - x:] += b2
        plan["crossfade_samples"] = x
    out = _fades(_fit_peak(out))
    plan["duration_s"] = round(out.shape[1] / SR, 3)
    plan["peak_dbfs"] = round(20 * math.log10(max(float(np.max(np.abs(out))), 1e-9)), 2)
    return out, plan
