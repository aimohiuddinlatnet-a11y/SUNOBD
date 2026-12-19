"""WP-03 audio profile from the extracted 48 kHz WAV: loudness, speech-like activity regions, music presence, silence.

Everything here is a HEURISTIC on signal statistics. There is no speech recognition and no transcription: the
"dialogue regions" are time ranges of *speech-like activity* (energy above the noise floor, tonal/voiced spectrum,
syllabic 2..8 Hz amplitude modulation). Audio samples and content are never stored, returned or logged; only
region times, scalar statistics and flags leave this module.

* integrated loudness: ``pyloudnorm`` ITU-R BS.1770 (``None`` if the clip is shorter than 0.4 s or silent);
* speech-like frame score: 25 ms frames / 10 ms hop; a frame is "active" when its level is at least
  ``ACTIVE_DB`` above the clip's 10th-percentile noise floor AND it is voiced-like (spectral flatness below
  ``FLATNESS_MAX``, zero-crossing rate below ``ZCR_MAX``) in the speech band; the active mask is median filtered,
  gaps shorter than ``MERGE_GAP_S`` merged, regions shorter than ``MIN_REGION_S`` dropped, and a region is kept only
  when its envelope has syllabic modulation (``MOD_MIN``) in 2..8 Hz;
* existing-music presence (flag): sustained tonal energy outside speech regions or a clear steady beat in the
  onset envelope; reported with its raw scores, as ``music_presence_heuristic``;
* silence regions: frames more than ``SILENCE_DB`` below the clip's loudest 95th-percentile level, at least
  ``MIN_SILENCE_S`` long.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

from ..media import MediaError, confine

SR_TARGET = 48000
MAX_SECONDS = 4 * 3600
FRAME_S, HOP_S = 0.025, 0.010
ACTIVE_DB = 12.0          # dB above the 10th percentile frame level
FLATNESS_MAX = 0.35       # spectral flatness (0 tonal .. 1 noise) in 80..4000 Hz
ZCR_MAX = 0.25            # zero crossings per sample
MERGE_GAP_S = 0.35
MIN_REGION_S = 0.30
MOD_MIN = 0.15            # normalised 2..8 Hz envelope modulation power needed for a region
METRONOME_AC = 0.92       # envelope autocorrelation peak (0.1..1.0 s lag) at/above which a region is a pulse train, not speech
METRONOME_MIN_PERIODS = 3
SILENCE_DB = -50.0        # relative to the loud level
MIN_SILENCE_S = 0.5


@dataclass
class Region:
    start_us: int
    end_us: int
    conf: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AudioProfile:
    duration_s: float
    sample_rate: int
    channels: int
    loudness_lufs: Optional[float]
    dialogue_regions: list[Region] = field(default_factory=list)       # speech-like activity, NOT transcription
    speech_ratio: float = 0.0
    silence_regions: list[Region] = field(default_factory=list)
    music_presence_likely: bool = False
    music_presence_score: float = 0.0
    music_presence_heuristic: bool = True
    speech_label: str = "speech-like activity (heuristic, not transcription)"

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def load_mono(path, roots=None, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, int, int]:
    import soundfile as sf
    p = confine(path, roots=roots)
    try:
        info = sf.info(str(p))
    except Exception:
        raise MediaError("CORRUPT", "audio file could not be read") from None
    if info.duration > max_seconds:
        raise MediaError("TOO_LONG", "audio exceeds the duration limit")
    data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return data.mean(axis=1).astype(np.float32), int(sr), int(data.shape[1])


def _frames(x: np.ndarray, sr: int) -> np.ndarray:
    n, h = int(FRAME_S * sr), int(HOP_S * sr)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    cnt = 1 + (len(x) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(cnt)[:, None]
    return x[idx]


def _medfilt_bool(b: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return b
    pad = k // 2
    c = np.convolve(np.pad(b.astype(np.float32), pad, mode="edge"), np.ones(k, np.float32), mode="valid")
    return c > k / 2


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _speech_features(x: np.ndarray, sr: int):
    fr = _frames(x, sr) * np.hanning(int(FRAME_S * sr)).astype(np.float32)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    spec = np.abs(np.fft.rfft(fr, axis=1)) + 1e-10
    freqs = np.fft.rfftfreq(fr.shape[1], 1.0 / sr)
    band = (freqs >= 80) & (freqs <= 4000)
    sb = spec[:, band]
    flat = np.exp(np.mean(np.log(sb), axis=1)) / np.mean(sb, axis=1)
    sgn = np.signbit(_frames(x, sr))
    zcr = np.mean(sgn[:, 1:] != sgn[:, :-1], axis=1)
    return rms, db, flat, zcr


def _modulation(env: np.ndarray, hop_hz: float) -> float:
    """Share of envelope variance that sits in 2..8 Hz (syllabic rate) over a segment."""
    if len(env) < 16:
        return 0.0
    e = env - env.mean()
    tot = float(np.sum(e ** 2))
    if tot <= 1e-12:
        return 0.0
    sp = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2
    fq = np.fft.rfftfreq(len(e), 1.0 / hop_hz)
    return float(sp[(fq >= 2) & (fq <= 8)].sum() / max(1e-12, sp[(fq >= 0.5)].sum()))


def _metronomic(env: np.ndarray, hop_hz: float) -> bool:
    """True for a click / pulse train: the level envelope repeats almost exactly (autocorrelation peak >= METRONOME_AC
    at a lag of 0.1..1.0 s over at least METRONOME_MIN_PERIODS periods). Speech syllables vary in length and level
    (measured on the FIXTURE bursts: <= 0.88; synthetic click tracks at 150..300 BPM: >= 0.96)."""
    lo, hi = int(0.1 * hop_hz), int(1.0 * hop_hz)
    if len(env) < METRONOME_MIN_PERIODS * lo + hi // 4:
        return False
    e = env - env.mean()
    e0 = float(np.dot(e, e))
    if e0 <= 1e-12:
        return False
    best_lag, best = 0, 0.0
    for lag in range(lo, min(hi, len(e) - 1) + 1):
        c = float(np.dot(e[:-lag], e[lag:])) / e0                 # biased: short regions cannot score high
        if c > best:
            best_lag, best = lag, c
    return best >= METRONOME_AC and len(env) >= METRONOME_MIN_PERIODS * best_lag


def analyze_audio(path, roots=None) -> AudioProfile:
    x, sr, ch = load_mono(path, roots=roots)
    dur = len(x) / sr
    prof = AudioProfile(duration_s=round(dur, 4), sample_rate=sr, channels=ch, loudness_lufs=None)
    if len(x) < int(0.1 * sr):
        return prof
    peak = float(np.max(np.abs(x)))
    if dur >= 0.4 and peak > 1e-6:
        import pyloudnorm as pyln
        lufs = float(pyln.Meter(sr).integrated_loudness(x))
        prof.loudness_lufs = round(lufs, 2) if np.isfinite(lufs) else None
    hop_hz = 1.0 / HOP_S
    rms, db, flat, zcr = _speech_features(x, sr)
    n = len(db)
    loud = float(np.percentile(db, 95))
    floor = float(np.percentile(db, 10))

    # silence regions
    sil = db < loud + SILENCE_DB
    min_sil = int(MIN_SILENCE_S / HOP_S)
    prof.silence_regions = [Region(int(a * HOP_S * 1e6), int(min(b * HOP_S, dur) * 1e6), 1.0)
                            for a, b in _runs(sil) if b - a >= min_sil]

    # speech-like activity
    active = (db >= floor + ACTIVE_DB) & (flat <= FLATNESS_MAX) & (zcr <= ZCR_MAX)
    active = _medfilt_bool(active, 5)
    gap = int(MERGE_GAP_S / HOP_S)
    runs = _runs(active)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    env = rms / max(1e-9, float(rms.max()))
    regions: list[Region] = []
    for a, b in merged:
        if (b - a) * HOP_S < MIN_REGION_S:
            continue
        mod = _modulation(env[a:b], hop_hz)
        if mod < MOD_MIN:
            continue
        if _metronomic(env[a:b], hop_hz):      # click track / metronome: periodic, not speech
            continue
        lvl = float(np.clip((db[a:b].mean() - floor) / 30.0, 0.0, 1.0))
        conf = round(float(np.clip(0.4 * min(1.0, mod / 0.5) + 0.4 * lvl + 0.2 * (1.0 - float(flat[a:b].mean())), 0, 1)), 3)
        regions.append(Region(int(a * HOP_S * 1e6), int(min(b * HOP_S, dur) * 1e6), conf))
    prof.dialogue_regions = regions
    covered = sum(r.end_us - r.start_us for r in regions) / 1e6
    prof.speech_ratio = round(float(covered / dur), 4) if dur > 0 else 0.0

    # existing-music presence heuristic: steady beat or sustained tonal energy outside speech-like regions
    outside = np.ones(n, bool)
    for a, b in merged:
        outside[a:b] = False
    loudish = (db >= floor + 6.0)
    sus = loudish & outside & (flat <= 0.2)
    sustained = float(sus.mean())
    beat = _beat_strength(x, sr)
    score = float(np.clip(max(sustained * 2.0, beat), 0.0, 1.0))
    prof.music_presence_score = round(score, 3)
    prof.music_presence_likely = bool(score >= 0.5)
    return prof


def _beat_strength(x: np.ndarray, sr: int) -> float:
    """Autocorrelation peak (0..1) of the onset envelope at tempo lags 40..200 BPM: steady pulse indicator."""
    import librosa
    y = x
    if len(y) > sr * 120:
        y = y[: sr * 120]
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    if len(oenv) < 64 or float(oenv.std()) < 1e-6:
        return 0.0
    o = oenv - oenv.mean()
    ac = np.correlate(o, o, mode="full")[len(o) - 1:]
    ac = ac / max(1e-12, ac[0])
    fr = sr / 512.0
    lo, hi = int(fr * 60 / 200), int(fr * 60 / 40)
    return float(max(0.0, ac[lo:hi].max())) if hi > lo else 0.0
