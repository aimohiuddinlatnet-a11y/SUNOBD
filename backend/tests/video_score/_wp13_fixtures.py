"""WP-13 FIXTURES (synthetic, deterministic, exact ground truth). NOT music-quality evidence, NOT AI output.

Every generator returns `Fixture(name, y, sr, truth_s, category)`; `truth_s` lists the exact start time (s) of every
note / hit that a listener would hear as an attack (sample-exact: notes start at round(t * sr)). Fixtures whose truth is
empty (silence, sustained, swells, crossfades, stationary noise) are the false-positive probes: any detected event there
is an error. Notes closer than 50 ms to each other are merged in the truth (min separation of the detector).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000


@dataclass
class Fixture:
    name: str
    y: np.ndarray
    sr: int
    truth_s: list
    category: str          # silence | sustained | piano | percussion | sparse | dense | noise | loudness


def _t(n, sr):
    return np.arange(n) / sr


def _merge(truth, min_sep=0.05):
    out = []
    for t in sorted(truth):
        if not out or t - out[-1] >= min_sep:
            out.append(t)
    return out


def _place(y, x, t, sr):
    i = int(round(t * sr))
    n = min(len(x), len(y) - i)
    if n > 0:
        y[i:i + n] += x[:n]


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


# --------------------------------------------------------------------------------------------- sound sources

def string_pad(f0, dur, sr, *, attack=0.6, release=0.6, vib_hz=5.5, vib_depth=0.006, trem_hz=0.0, trem_depth=0.0,
               n_harm=10, seed=0, level=0.2):
    """Bowed-string-like sustained tone: sawtooth-ish harmonics, slow attack/release, vibrato, optional tremolo."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = _t(n, sr)
    ph_v = rng.uniform(0, 2 * np.pi)
    inst = f0 * (1 + vib_depth * np.sin(2 * np.pi * vib_hz * t + ph_v))
    phase = 2 * np.pi * np.cumsum(inst) / sr
    y = np.zeros(n)
    for h in range(1, n_harm + 1):
        if f0 * h > 0.45 * sr:
            break
        y += np.sin(h * phase + rng.uniform(0, 2 * np.pi)) / h
    env = np.ones(n)
    na, nr = int(attack * sr), int(release * sr)
    if na:
        env[:na] = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)        # smooth slow attack
    if nr:
        env[-nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    if trem_depth:
        env *= 1 - trem_depth * (0.5 + 0.5 * np.sin(2 * np.pi * trem_hz * t))
    return level * y * env / np.max(np.abs(y) + 1e-12)


def piano_note(f0, dur, sr, *, vel=1.0, seed=0):
    """Piano-like: 2 ms attack, slightly inharmonic partials with frequency-dependent exponential decay."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = _t(n, sr)
    B = 2e-4
    y = np.zeros(n)
    for h in range(1, 13):
        fh = f0 * h * np.sqrt(1 + B * h * h)
        if fh > 0.45 * sr:
            break
        dec = 1.5 + 0.9 * h
        y += np.sin(2 * np.pi * fh * t + rng.uniform(0, 2 * np.pi)) * np.exp(-dec * t) / h ** 1.1
    na = int(0.002 * sr)
    y[:na] *= np.arange(na) / na
    nr = int(0.02 * sr)
    y[-nr:] *= np.linspace(1, 0, nr)
    return 0.3 * vel * y / np.max(np.abs(y) + 1e-12)


def _tail(y, sr, ms=30.0):
    """Fade the last `ms` so a truncated decay does not leave a click (an unintended transient)."""
    n = min(len(y), int(ms / 1000 * sr))
    y[-n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    return y


def kick(sr, vel=1.0):
    n = int(0.35 * sr)
    t = _t(n, sr)
    f = 50 + 100 * np.exp(-t * 30)
    y = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 9)
    y[:int(0.001 * sr)] *= np.linspace(0, 1, int(0.001 * sr))
    return _tail(0.8 * vel * y, sr, 80.0)


def snare(sr, seed=0, vel=1.0):
    rng = np.random.default_rng(seed)
    n = int(0.25 * sr)
    t = _t(n, sr)
    noise = sosfilt(butter(2, [1500, 9000], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(n))
    y = 0.6 * noise * np.exp(-t * 18) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return _tail(0.5 * vel * y / np.max(np.abs(y)), sr, 60.0)


def hat(sr, seed=0, vel=1.0):
    rng = np.random.default_rng(seed)
    n = int(0.08 * sr)
    t = _t(n, sr)
    y = sosfilt(butter(4, 7000, btype="highpass", fs=sr, output="sos"), rng.standard_normal(n)) * np.exp(-t * 60)
    return _tail(0.25 * vel * y / np.max(np.abs(y)), sr, 20.0)


def pluck(f0, dur, sr, seed=0, vel=1.0):
    """Short plucked / marcato note (1 ms attack, fast decay)."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = _t(n, sr)
    y = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28)) * np.exp(-t * (4 + 3 * h)) / h for h in range(1, 8))
    y[:int(0.001 * sr)] *= np.linspace(0, 1, int(0.001 * sr))
    return _tail(0.25 * vel * y / np.max(np.abs(y)), sr, 50.0)


def pink(n, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    X = np.fft.rfft(w)
    f = np.arange(len(X)) + 1.0
    y = np.fft.irfft(X / np.sqrt(f), n)
    return y / np.std(y)


# --------------------------------------------------------------------------------------------- fixtures

def silence(sr=SR):
    return Fixture("silence", np.zeros(int(5 * sr)), sr, [], "silence")


def silence_dither(sr=SR):
    rng = np.random.default_rng(1)
    return Fixture("silence_dither_-90dBFS", 10 ** (-90 / 20) * rng.standard_normal(int(5 * sr)), sr, [], "silence")


def sustained_strings(sr=SR):
    """Chord of four string pads with 0.6-0.9 s attacks entering at different times, vibrato, long release."""
    dur = 10.0
    y = np.zeros(int(dur * sr))
    for i, (m, t0) in enumerate([(48, 0.0), (55, 1.3), (60, 2.9), (64, 4.4)]):
        _place(y, string_pad(_midi(m), dur - t0, sr, attack=0.6 + 0.1 * i, seed=i), t0, sr)
    return Fixture("sustained_strings_slow_attack_vibrato", y, sr, [], "sustained")


def strings_tremolo(sr=SR):
    """Strong vibrato (6 Hz, +/-1.2 %) and 5 Hz tremolo at 50 % depth on a held chord."""
    dur = 8.0
    y = np.zeros(int(dur * sr))
    for i, m in enumerate((57, 61, 64)):
        y += string_pad(_midi(m), dur, sr, attack=0.8, vib_hz=6.0, vib_depth=0.012, trem_hz=5.0, trem_depth=0.5,
                        seed=10 + i)
    return Fixture("strings_vibrato_tremolo", y, sr, [], "sustained")


def swell(sr=SR):
    """Crescendo 0.15 -> 1.0 over 4 s then diminuendo, on a held chord (no new note)."""
    dur = 9.0
    n = int(dur * sr)
    y = sum(string_pad(_midi(m), dur, sr, attack=0.5, seed=20 + i) for i, m in enumerate((50, 57, 62)))
    t = _t(n, sr)
    g = np.interp(t, [0, 1, 5, 8, 9], [0.15, 0.15, 1.0, 0.3, 0.3])
    return Fixture("swell_crescendo", y * g, sr, [], "sustained")


def crossfade(sr=SR):
    """Chord A (Dm) equal-power crossfades into chord B (Bb) over 300 ms at 4.0 s: a slow change, no attack."""
    dur = 8.0
    n = int(dur * sr)
    a = sum(string_pad(_midi(m), dur, sr, attack=0.7, seed=30 + i) for i, m in enumerate((50, 53, 57)))
    b = sum(string_pad(_midi(m), dur, sr, attack=0.0, seed=40 + i) for i, m in enumerate((46, 53, 58)))
    t = _t(n, sr)
    x = np.clip((t - 4.0) / 0.3, 0, 1)
    return Fixture("crossfade_300ms", a * np.cos(x * np.pi / 2) + b * np.sin(x * np.pi / 2), sr, [], "sustained")


def stationary_noise(sr=SR):
    return Fixture("stationary_pink_noise", 0.1 * pink(int(6 * sr), seed=5), sr, [], "noise")


def piano(sr=SR):
    """Melody + chords: 2 ms attacks, velocities 0.3-1.0, repeated notes, chords counted once."""
    rng = np.random.default_rng(7)
    dur = 12.0
    y = np.zeros(int(dur * sr))
    truth = []
    t = 0.4
    while t < dur - 1.0:
        m = int(rng.integers(55, 80))
        v = float(rng.uniform(0.3, 1.0))
        _place(y, piano_note(_midi(m), 1.6, sr, vel=v, seed=int(t * 1000)), t, sr)
        if rng.random() < 0.3:                                # chord: two more notes at the same instant
            for d in (4, 7):
                _place(y, piano_note(_midi(m - 12 + d), 1.6, sr, vel=v * 0.7, seed=int(t * 1000) + d), t, sr)
        truth.append(t)
        t = round(t + float(rng.choice([0.18, 0.25, 0.33, 0.5, 0.75])), 4)
    return Fixture("piano_melody_chords", y, sr, _merge(truth), "piano")


def percussion(sr=SR, bpm=120.0, bars=8):
    """Kick on 1 and 3 (accented on 1), snare on 2 and 4, eighth hats; plus two off-grid hats. Ground truth = all."""
    beat = 60.0 / bpm
    start = 0.5
    y = np.zeros(int((start + bars * 4 * beat + 1.0) * sr))
    truth = []
    for b in range(bars * 4):
        t = start + b * beat
        if b % 4 in (0, 2):
            _place(y, kick(sr, 1.0 if b % 4 == 0 else 0.7), t, sr)
        else:
            _place(y, snare(sr, seed=b), t, sr)
        _place(y, hat(sr, seed=100 + b, vel=0.6), t + beat / 2, sr)
        truth += [t, t + beat / 2]
    for t in (start + 5 * beat + 0.37, start + 13 * beat + 0.12):
        _place(y, hat(sr, seed=int(t * 100)), t, sr)
        truth.append(t)
    return Fixture("percussion_kick_snare_hat_120bpm", y, sr, _merge(truth), "percussion")


def sparse(sr=SR):
    """Long string pad bed (slow attack, vibrato) with only five plucks / piano notes. Truth = the five attacks."""
    dur = 14.0
    y = np.zeros(int(dur * sr))
    for i, m in enumerate((45, 52, 57)):
        y += string_pad(_midi(m), dur, sr, attack=1.2, seed=50 + i, level=0.15)
    truth = [2.1, 5.35, 7.9, 10.02, 12.6]
    for i, t in enumerate(truth):
        src = piano_note(_midi(69 + 2 * i), 1.5, sr, vel=0.8, seed=60 + i) if i % 2 == 0 else \
            pluck(_midi(64 + i), 0.8, sr, seed=70 + i, vel=0.9)
        _place(y, src, t, sr)
    return Fixture("sparse_pad_with_5_notes", y, sr, truth, "sparse")


def dense_orchestration(sr=SR):
    """String pad bed + ~10 notes/s of overlapping piano, pluck and marcato notes at -14..0 dB; bass on the bar."""
    rng = np.random.default_rng(11)
    dur = 12.0
    y = np.zeros(int(dur * sr))
    for i, m in enumerate((41, 48, 53, 57, 60)):
        y += string_pad(_midi(m), dur, sr, attack=1.0, seed=80 + i, level=0.08)
    truth = []
    t = 0.6
    while t < dur - 0.8:
        m = int(rng.integers(52, 88))
        v = float(10 ** (rng.uniform(-14, 0) / 20))
        kind = rng.integers(0, 3)
        if kind == 0:
            src = piano_note(_midi(m), 1.2, sr, vel=v, seed=int(t * 997))
        elif kind == 1:
            src = pluck(_midi(m), 0.5, sr, seed=int(t * 991), vel=v)
        else:
            src = piano_note(_midi(m - 12), 0.9, sr, vel=v * 0.8, seed=int(t * 983))
        _place(y, src, t, sr)
        truth.append(t)
        t = round(t + float(rng.uniform(0.06, 0.16)), 4)
    for bar in np.arange(0.6, dur - 1.0, 2.0):
        _place(y, piano_note(_midi(33), 1.8, sr, vel=0.9, seed=int(bar * 10)), float(bar), sr)
        truth.append(float(bar))
    return Fixture("dense_orchestration", y, sr, _merge(truth), "dense")


def percussion_in_noise(sr=SR):
    """Percussion pattern + pink noise at about 10 dB below the hits' peak RMS."""
    f = percussion(sr, bpm=100.0, bars=4)
    y = f.y + 0.03 * pink(len(f.y), seed=9)
    return Fixture("percussion_in_pink_noise", y, sr, f.truth_s, "noise")


def loudness_variation(sr=SR):
    """Piano phrase repeated at 0, -12 and -24 dB, then a fade over a final phrase. Truth = every note."""
    base = [0.0, 0.25, 0.5, 0.875, 1.25, 1.5]
    y = np.zeros(int(9.5 * sr))
    truth = []
    for blk, g_db in enumerate((0.0, -12.0, -24.0)):
        for i, d in enumerate(base):
            t = 0.5 + blk * 2.5 + d
            _place(y, piano_note(_midi(60 + 2 * i), 1.2, sr, vel=10 ** (g_db / 20), seed=blk * 10 + i), t, sr)
            truth.append(t)
    return Fixture("loudness_0_-12_-24dB", y, sr, _merge(truth), "loudness")


ALL = (silence, silence_dither, sustained_strings, strings_tremolo, swell, crossfade, stationary_noise, piano,
       percussion, sparse, dense_orchestration, percussion_in_noise, loudness_variation)


def all_fixtures(sr=SR):
    return [f(sr) for f in ALL]
