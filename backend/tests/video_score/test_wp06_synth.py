"""Synthetic audio generators for the WP-06 tests (FIXTURE only; never evidence of AI music quality)."""
from __future__ import annotations

import numpy as np

SR = 48000


def click_track(bpm: float, dur_s: float, sr: int = SR, accent_every: int = 4) -> np.ndarray:
    """Decaying tone bursts exactly on the beat grid (t = k * 60/bpm, first at t=0.5 s*)."""
    y = np.zeros(int(round(dur_s * sr)))
    p = 60.0 / bpm
    k, t = 0, p
    n = int(0.01 * sr)
    tt = np.arange(n) / sr
    while t < dur_s - 0.06:
        i = int(round(t * sr))
        strong = k % accent_every == 0
        y[i:i + n] += (0.9 if strong else 0.6) * np.sin(2 * np.pi * (1500 if strong else 1000) * tt) * np.exp(-tt * 400)
        t += p
        k += 1
    return y


def tone(freq: float, dur_s: float, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(int(round(dur_s * sr))) / sr)


def noise_bed(dur_s: float, amp: float = 0.2, sr: int = SR, seed: int = 7) -> np.ndarray:
    return amp * np.random.default_rng(seed).standard_normal(int(round(dur_s * sr)))


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(max(float(np.sqrt(np.mean(np.square(x)))), 1e-12)))
