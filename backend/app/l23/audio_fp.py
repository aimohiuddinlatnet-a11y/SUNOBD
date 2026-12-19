"""Perceptual audio fingerprint (SYS-007 risk 3, lossy re-encodes).

Haitsma-Kalker style: mono at ~5.5 kHz, 33 log-spaced bands between 300 and 2000 Hz, one 32-bit word per ~11.6 ms frame
(the sign of the band-energy difference across neighbouring bands and frames). A lossy re-encode (mp3 / ogg) or a trim of
a file changes the samples but keeps most bits; unrelated audio agrees on about half. A 3 s excerpt is slid over the
reference fingerprint and the lowest bit-error rate is returned. Pure measurement: it can only ADD a refusal to
`refuse_own_claim_on_library_upload`, never grant anything, and it cannot recognise audio that is not in the library."""
from __future__ import annotations

import io
import os
from math import gcd
from typing import Any, Optional

import numpy as np

FP_SR = 5512
FRAME = 2048
HOP = 64
BANDS = 33
MAX_SECONDS = 90.0
MIN_SECONDS = 3.0
EXCERPT_FRAMES = 258           # ~3 s of fingerprint words
MATCH_BER = 0.30               # unrelated audio sits near 0.5; a lossy re-encode is typically < 0.2
_POP = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
_CACHE: dict = {}


def _decode(src: Any) -> Optional[np.ndarray]:
    import soundfile as sf
    from scipy.signal import resample_poly
    try:
        data, sr = sf.read(io.BytesIO(bytes(src)) if isinstance(src, (bytes, bytearray)) else str(src), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - undecodable: no fingerprint, the other checks stand
        return None
    m = data.mean(axis=1)
    if sr != FP_SR:
        g = gcd(int(sr), FP_SR)
        m = resample_poly(m, FP_SR // g, int(sr) // g)
    return m[: int(MAX_SECONDS * FP_SR)].astype(np.float64)


def fingerprint(src: Any) -> Optional[np.ndarray]:
    """uint32 words, one per frame; None when too short (< MIN_SECONDS), silent or undecodable."""
    key = None
    if not isinstance(src, (bytes, bytearray)):
        try:
            st = os.stat(src)
            key = (str(src), st.st_size, int(st.st_mtime_ns))
        except OSError:
            return None
        if key in _CACHE:
            return _CACHE[key]
    fp = _fp(_decode(src))
    if key is not None:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = fp
    return fp


def _fp(m: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if m is None or len(m) < MIN_SECONDS * FP_SR or float(np.sqrt(np.mean(m ** 2))) < 1e-4:
        return None
    nfr = 1 + (len(m) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(nfr)[:, None]
    spec = np.abs(np.fft.rfft(m[idx] * np.hanning(FRAME), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1.0 / FP_SR)
    edges = np.geomspace(300.0, 2000.0, BANDS + 1)
    e = np.stack([spec[:, (freqs >= edges[i]) & (freqs < edges[i + 1])].sum(axis=1) for i in range(BANDS)], axis=1)
    d = e[:, :-1] - e[:, 1:]
    bits = (d[1:] - d[:-1]) > 0                                   # [nfr-1, 32]
    return (bits.astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32)


def _ber(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-error rate of excerpt `a` (n words) against every aligned window of `b`; shape [len(b) - n + 1]."""
    n = len(a)
    win = np.lib.stride_tricks.sliding_window_view(b, n)           # [positions, n]
    x = win ^ a[None, :]
    bits = _POP[(x & 0xFFFF).astype(np.uint16)].astype(np.int32) + _POP[(x >> 16).astype(np.uint16)]
    return bits.sum(axis=1) / (32.0 * n)


def best_match(blob: Any, reference: Any) -> Optional[float]:
    """Lowest bit-error rate of three 3 s excerpts of `blob` (start, middle, end) against `reference`; None when either
    cannot be fingerprinted (too short / silent / undecodable)."""
    fa, fb = fingerprint(blob), fingerprint(reference)
    if fa is None or fb is None or len(fa) < EXCERPT_FRAMES or len(fb) < EXCERPT_FRAMES:
        return None
    n = EXCERPT_FRAMES
    starts = sorted({0, max(0, (len(fa) - n) // 2), len(fa) - n})
    best = 1.0
    for s in starts:
        best = min(best, float(_ber(fa[s:s + n], fb).min()))
    return best
