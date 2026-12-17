"""Deterministic synchronisation layer of the Cinematic Score Studio (WP-06).

The AI music model is never assumed to hit a timestamp. These modules analyse generated audio, choose musically valid
anchors for video hit points, build a capped monotone time-warp, stretch (pitch preserved, no GPL rubberband), join,
shape, duck, end and force an exact output length, then report the measured error. Everything is pure numpy/scipy/
librosa: same inputs give byte-identical output. Layout is (channels, samples) float32/float64 internally.
"""
from __future__ import annotations

import numpy as np


def as_channels(y) -> np.ndarray:
    """Return float64 (channels, samples). 1-D is mono; 2-D (n, ch) with n > ch is treated as samples-first."""
    a = np.asarray(y, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :]
    if a.ndim != 2:
        raise ValueError("audio must be 1-D or 2-D")
    if a.shape[0] > a.shape[1] and a.shape[1] <= 8:
        a = a.T
    return np.ascontiguousarray(a)


def to_mono(y) -> np.ndarray:
    return as_channels(y).mean(axis=0)


def from_channels(a: np.ndarray, *, samples_first: bool = False) -> np.ndarray:
    """(ch, n) -> 1-D for mono, else (n, ch) when samples_first else (ch, n)."""
    if a.shape[0] == 1:
        return a[0]
    return a.T if samples_first else a
