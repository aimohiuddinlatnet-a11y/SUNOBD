"""CPU-only abstract analysis of a reference recording.

Only coarse, human-readable descriptors leave this module (tempo, key, spectral shape, rhythm density, section
layout). The decoded samples, spectrogram frames and any fingerprint that could rebuild the recording are never
returned and never stored. No model, no GPU, no network.
"""
from __future__ import annotations

import io
import os
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

# librosa's numba cache inside site-packages can be unreadable (seen: corrupt .nbc); keep our own cache under the data dir.
try:
    from ..config import DATA_DIR as _DD
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(_DD) / "numba_cache"))
except Exception:  # pragma: no cover
    pass

ANALYSIS_SR = 22050
MAX_SECONDS = 600
MIN_SECONDS = 3.0
HOP = 512
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class AnalysisError(ValueError):
    pass


def decode_audio(data: bytes, suffix: str = ".wav") -> tuple[np.ndarray, int]:
    """Decode uploaded bytes to mono float32 at ANALYSIS_SR. wav/flac/ogg via soundfile, others via a fixed ffmpeg call."""
    import librosa
    import soundfile as sf

    if not data:
        raise AnalysisError("empty audio")
    y = None
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        y = None
    if y is None:
        ff = shutil.which("ffmpeg")
        if not ff:
            raise AnalysisError("could not decode audio (not wav/flac/ogg and ffmpeg is not on PATH)")
        with tempfile.TemporaryDirectory(prefix="l23style_") as td:
            src = Path(td) / ("in" + (suffix if suffix.lower() in (".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg") else ".bin"))
            src.write_bytes(data)
            r = subprocess.run([ff, "-v", "error", "-nostdin", "-i", str(src), "-t", str(MAX_SECONDS), "-ac", "1",
                                "-ar", str(ANALYSIS_SR), "-f", "f32le", "-"], capture_output=True, timeout=120)
        if r.returncode != 0 or not r.stdout:
            raise AnalysisError("could not decode audio")
        return np.frombuffer(r.stdout, dtype="<f4").copy(), ANALYSIS_SR
    if sr != ANALYSIS_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=ANALYSIS_SR)
    return y.astype(np.float32), ANALYSIS_SR


def _estimate_tempo(onset_env: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (bpm, confidence 0..1) from onset-envelope autocorrelation with a mild 120 BPM prior."""
    ac = np.correlate(onset_env - onset_env.mean(), onset_env - onset_env.mean(), mode="full")[len(onset_env) - 1:]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    fps = sr / HOP
    lo, hi = int(fps * 60 / 200), int(fps * 60 / 55)
    hi = min(hi, len(ac) - 2)
    if hi <= lo + 2:
        return 0.0, 0.0
    lags = np.arange(lo, hi)
    bpms = 60.0 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpms / 110.0) / 0.9) ** 2)
    score = ac[lags] * prior
    k = int(np.argmax(score))
    lag = float(lags[k])
    if 1 <= k < len(lags) - 1:  # parabolic refine
        a, b, c = ac[lags[k] - 1], ac[lags[k]], ac[lags[k] + 1]
        d = a - 2 * b + c
        if d != 0:
            lag += 0.5 * (a - c) / d
    return 60.0 * fps / lag, float(max(0.0, min(1.0, ac[lags[k]])))


def _estimate_key(y: np.ndarray, sr: int) -> dict:
    import librosa
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP * 2, n_chroma=12, fmin=librosa.note_to_hz("C2"))
    prof = chroma.mean(axis=1)
    if prof.sum() <= 0:
        return {"tonic": None, "mode": None, "confidence": 0.0}
    best = (-2.0, 0, "major")
    scores = []
    for mode, ref in (("major", _MAJOR), ("minor", _MINOR)):
        for t in range(12):
            r = float(np.corrcoef(prof, np.roll(ref, t))[0, 1])
            scores.append(r)
            if r > best[0]:
                best = (r, t, mode)
    scores.sort(reverse=True)
    margin = best[0] - scores[1] if len(scores) > 1 else 0.0
    return {"tonic": NOTE_NAMES[best[1]], "mode": best[2], "correlation": round(best[0], 3),
            "confidence": round(float(max(0.0, min(1.0, best[0] * 0.7 + margin * 2.0))), 3)}


def _bucket(v: float, edges: list[float], names: list[str]) -> str:
    for e, n in zip(edges, names):
        if v < e:
            return n
    return names[-1]


def _structure(y: np.ndarray, sr: int, duration: float) -> dict:
    """Coarse sections by novelty on beat-agnostic MFCC+chroma self-similarity; only counts and relative lengths."""
    import librosa
    if duration < 20:
        return {"sections": 1, "boundaries_sec": [], "section_energy": ["steady"], "form": "single section"}
    hop = 2048
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
    f = (mf - mf.mean(1, keepdims=True)) / (mf.std(1, keepdims=True) + 1e-6)  # timbre only: chord changes are not sections
    fps = sr / hop
    w = max(2, int(6 * fps))
    n = f.shape[1]
    nov = np.zeros(n)
    for i in range(w, n - w):
        nov[i] = np.linalg.norm(f[:, i - w:i].mean(1) - f[:, i:i + w].mean(1))
    if nov.max() <= 0:
        return {"sections": 1, "boundaries_sec": [], "section_energy": ["steady"], "form": "single section"}
    thr = nov.mean() + 1.3 * nov.std()
    min_gap = int(8 * fps)
    peaks: list[int] = []
    for i in np.argsort(-nov):
        if nov[i] < thr:
            break
        if all(abs(i - p) >= min_gap for p in peaks) and i > min_gap and i < n - min_gap:
            peaks.append(int(i))
    peaks.sort()
    edges = [0] + peaks + [n]
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    secs = [float(rms[a:b].mean()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    mean = float(np.mean(secs)) or 1.0
    energy = ["high" if s > 1.15 * mean else "low" if s < 0.85 * mean else "mid" for s in secs]
    return {"sections": len(secs), "boundaries_sec": [round(p / fps, 1) for p in peaks],
            "section_energy": energy, "form": f"{len(secs)} sections"}


def _py(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def analyze(y: np.ndarray, sr: int = ANALYSIS_SR) -> dict:
    return _py(_analyze(y, sr))


def _analyze(y: np.ndarray, sr: int) -> dict:
    """Abstract descriptor dict. Raises AnalysisError for audio that is too short or silent."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.size > MAX_SECONDS * sr:
        y = y[: MAX_SECONDS * sr]
    duration = y.size / sr
    if duration < MIN_SECONDS:
        raise AnalysisError(f"audio too short ({duration:.1f}s; need at least {MIN_SECONDS}s)")
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-4:
        raise AnalysisError("audio is silent")
    y = y / peak
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    bpm, tconf = _estimate_tempo(onset_env, sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    density = len(onsets) / duration
    key = _estimate_key(y, sr)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tot = float(S.sum()) + 1e-12
    bands = {"low": float(S[freqs < 250].sum() / tot), "mid": float(S[(freqs >= 250) & (freqs < 4000)].sum() / tot),
             "high": float(S[freqs >= 4000].sum() / tot)}
    centroid = float(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr).mean())
    rolloff = float(librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=sr, roll_percent=0.85).mean())
    flat = float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean())
    H, P = librosa.decompose.hpss(np.sqrt(S))
    perc = float((P ** 2).sum() / ((H ** 2).sum() + (P ** 2).sum() + 1e-12))
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    rdb = 20 * np.log10(rms + 1e-6)
    dyn_range = float(np.percentile(rdb, 95) - np.percentile(rdb, 10))
    brightness = _bucket(centroid, [1200, 2400, 3600], ["dark", "warm", "bright", "very bright"])
    texture = "sparse" if density < 1.5 else "moderate" if density < 3.5 else "busy" if density < 6 else "dense"
    return {
        "duration_sec": round(duration, 1),
        "tempo": {"bpm": round(bpm, 1), "confidence": round(tconf, 3)},
        "key": key,
        "spectral": {"centroid_hz": round(centroid, 0), "rolloff_hz": round(rolloff, 0), "flatness": round(flat, 4),
                     "band_energy": {k: round(v, 3) for k, v in bands.items()}, "brightness": brightness},
        "rhythm": {"onsets_per_sec": round(density, 2), "texture": texture, "percussive_ratio": round(perc, 3),
                   "pulse_strength": round(tconf, 3)},
        "dynamics": {"range_db": round(dyn_range, 1), "character": "dynamic" if dyn_range > 18 else "compressed" if dyn_range < 9 else "moderate"},
        "structure": _structure(y, sr, duration),
    }


def traits_from_analysis(a: dict) -> dict:
    """Editable broad traits (words + numbers) derived from the descriptors. This is all a profile keeps."""
    sp, rh, dy, key = a["spectral"], a["rhythm"], a["dynamics"], a["key"]
    be = sp["band_energy"]
    desc: list[str] = [sp["brightness"] + " tone", rh["texture"] + " rhythmic texture"]
    if rh["percussive_ratio"] > 0.55:
        desc.append("percussion-forward")
    elif rh["percussive_ratio"] < 0.25:
        desc.append("sustained, harmonic-led")
    if be["low"] > 0.45:
        desc.append("heavy low end")
    elif be["low"] < 0.12:
        desc.append("light low end")
    if sp["flatness"] > 0.05:
        desc.append("noisy / distorted texture")
    desc.append(dy["character"] + " dynamics")
    bpm = a["tempo"]["bpm"]
    tempo_word = "slow" if bpm < 80 else "mid-tempo" if bpm < 112 else "upbeat" if bpm < 140 else "fast"
    return {
        "bpm": bpm if a["tempo"]["confidence"] >= 0.1 else None,
        "tempo_word": tempo_word,
        "key": f"{key['tonic']} {key['mode']}" if key.get("tonic") and key.get("confidence", 0) >= 0.2 else None,
        "descriptors": desc,
        "density": rh["texture"],
        "brightness": sp["brightness"],
        "structure": a["structure"]["form"],
        "mood_hint": ("bright, open" if key.get("mode") == "major" else "darker, introspective") if key.get("mode") else "",
    }


def tags_from_analysis(a: dict) -> dict:
    """REF-006: instrument and mood tags estimated from the same spectral / rhythm features. Heuristic, CPU only:
    these are labelled as estimates in the UI, never as ground truth."""
    sp, rh, dy, key, tempo = a["spectral"], a["rhythm"], a["dynamics"], a["key"], a["tempo"]
    be = sp["band_energy"]
    inst: list[str] = []
    if (tempo["confidence"] >= 0.5 and rh["onsets_per_sec"] >= 1.5) or rh["percussive_ratio"] > 0.45:
        inst.append("drums / percussion (steady pulse)")
    if be["low"] > 0.85:
        inst.append("bass-heavy low end")
    if rh["percussive_ratio"] < 0.3 and rh["onsets_per_sec"] < 3.0:
        inst.append("sustained harmonic instruments (pads, strings, keys)")
    if be["high"] > 0.12:
        inst.append("cymbals / hi-hats / bright top end")
    if sp["flatness"] > 0.05:
        inst.append("distorted guitar or noisy texture")
    if not inst:
        inst.append("mixed ensemble")
    bpm, mode, conf = tempo["bpm"], key.get("mode"), key.get("confidence", 0.0)
    mood: list[str] = []
    if mode == "minor" and conf >= 0.2:
        mood.append("dark / introspective")
    elif mode == "major" and conf >= 0.2:
        mood.append("bright / open")
    mood.append("high energy" if bpm >= 125 and rh["texture"] in ("busy", "dense") else "calm" if bpm < 85 and rh["texture"] in ("sparse", "moderate") else "moderate energy")
    if dy["character"] == "dynamic":
        mood.append("expressive dynamics")
    return {"instruments": inst, "mood": mood, "estimated": True,
            "note": "Estimated from tempo, key, spectrum and rhythm; not a label from a listener."}
