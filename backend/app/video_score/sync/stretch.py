"""Constrained time-stretch of audio by a WarpMap. Pitch is preserved. NO rubberband (GPL).

Engines
  "librosa" (default): STFT phase vocoder (librosa.effects.time_stretch, n_fft 1024). Pure python, deterministic.
  "ffmpeg": chained `atempo` (LGPL build located by media.find_ffmpeg(), run as a separate process only).
Method: every warp segment is rendered as [verbatim guard | stretched interior | verbatim guard]. The guards (25 ms) keep
the hit transient at the anchor sample-exact (phase vocoders smear transients); only the interior is stretched, by the
ratio that makes the segment length exact. Neighbouring pieces are joined with a 4 ms complementary (sin^2/cos^2)
crossfade so there is no chunk-boundary click (the pieces are correlated, so amplitude-complementary, not equal-power).
Known artefacts (documented, expected): phase-vocoder 'phasiness' on sustained chords, slight transient softening and
pre-echo inside stretched interiors at ratios beyond ~+/-8 %; ffmpeg atempo (WSOLA) is smoother on speech-like
material but can flutter on tonal pads. Ratios are clamped to [1/(1+max_ratio_clamp), ...] by `clamp_rate`.
"""
from __future__ import annotations

import os
import tempfile

import librosa
import numpy as np

from .warp import WarpMap

GUARD_MS = 25.0
XFADE_MS = 4.0
CONTEXT = 4096
MAX_CLAMP = 0.15           # absolute refusal beyond 15 % (architecture 7.6)


def clamp_rate(rate: float, limit: float = MAX_CLAMP) -> float:
    return float(min(max(rate, 1.0 / (1.0 + limit)), 1.0 + limit))


def atempo_chain(rate: float) -> str:
    """ffmpeg filter string for an arbitrary tempo (each atempo stage is limited to 0.5..2.0)."""
    parts = []
    r = float(rate)
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.9f}")
    return ",".join(parts)


def _stretch_librosa(x: np.ndarray, rate: float, sr: int) -> np.ndarray:
    return librosa.effects.time_stretch(x.astype(np.float32), rate=rate, n_fft=1024).astype(np.float64)


def _stretch_ffmpeg(x: np.ndarray, rate: float, sr: int) -> np.ndarray:
    import soundfile as sf
    from .. import media
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "i.wav"), os.path.join(d, "o.wav")
        sf.write(src, x.T.astype(np.float32), sr, subtype="FLOAT")
        res = media.run_ffmpeg(["-y", "-i", src, "-af", atempo_chain(rate), "-c:a", "pcm_f32le", dst], timeout=120)
        if res.returncode != 0:
            raise RuntimeError("ffmpeg atempo failed")
        out, _ = sf.read(dst, dtype="float64", always_2d=True)
    return out.T


def stretch_array(x: np.ndarray, rate: float, sr: int, engine: str = "librosa") -> np.ndarray:
    """Stretch (ch, n) by tempo `rate` (>1 shorter). Output length ~ n / rate."""
    rate = clamp_rate(rate)
    if engine == "ffmpeg":
        return _stretch_ffmpeg(x, rate, sr)
    return _stretch_librosa(x, rate, sr)


def _slice(y: np.ndarray, a: int, b: int) -> np.ndarray:
    """y[:, a:b] with zero padding outside."""
    out = np.zeros((y.shape[0], b - a))
    lo, hi = max(a, 0), min(b, y.shape[1])
    if hi > lo:
        out[:, lo - a:hi - a] = y[:, lo:hi]
    return out


def _piece(y, sr, o0, o1, m_o0, ratio, h, out_len, engine):
    """Signal for output samples [o0-h, o1+h) of a piece that maps music m_o0 at o0 with out/music = ratio."""
    a, b = max(o0 - h, 0), min(o1 + h, out_len)
    if abs(ratio - 1.0) < 1e-9:
        s = int(round(m_o0 + (a - o0)))
        return a, _slice(y, s, s + (b - a))
    ms = m_o0 + (a - o0) / ratio
    me = m_o0 + (b - o0) / ratio
    s0, s1 = int(np.floor(ms)) - CONTEXT, int(np.ceil(me)) + CONTEXT
    st = stretch_array(_slice(y, s0, s1), 1.0 / ratio, sr, engine)
    off = int(round((ms - s0) * ratio))
    seg = st[:, off:off + (b - a)]
    if seg.shape[1] < b - a:
        seg = np.pad(seg, ((0, 0), (0, b - a - seg.shape[1])))
    return a, seg


def apply_warp(y, sr: int, wmap: WarpMap, out_len: int, engine: str = "librosa") -> np.ndarray:
    """Render music `y` (ch, n) through `wmap` into exactly (ch, out_len). Anything past the take is silence."""
    from . import as_channels
    y = as_channels(y)
    g = int(round(GUARD_MS / 1000 * sr))
    h = int(round(XFADE_MS / 2000 * sr))
    m = np.round(wmap.music_s * sr).astype(np.int64)
    v = np.round(wmap.video_s * sr).astype(np.int64)
    pieces = []  # (o0, o1, music_at_o0, ratio)
    for i in range(len(m) - 1):
        o0, o1, m0, m1 = int(v[i]), int(v[i + 1]), int(m[i]), int(m[i + 1])
        if o1 <= o0 or m1 <= m0:
            continue
        r = (o1 - o0) / (m1 - m0)
        if abs(r - 1.0) < 1e-4:
            pieces.append((o0, o1, float(m0), 1.0))
        elif o1 - o0 > 6 * g and m1 - m0 > 6 * g:
            ri = (o1 - o0 - 2 * g) / (m1 - m0 - 2 * g)
            pieces += [(o0, o0 + g, float(m0), 1.0), (o0 + g, o1 - g, float(m0 + g), ri),
                       (o1 - g, o1, float(m1 - g), 1.0)]
        else:
            pieces.append((o0, o1, float(m0), r))
    if len(m):  # tail beyond the last node HOLDS the last ratio (policy: no snap back to 1.0); anchor guard kept verbatim
        o0 = int(v[-1])
        hold = float(wmap.hold_ratio)
        end = max(out_len, o0)
        if abs(hold - 1.0) < 1e-4 or end - o0 <= 6 * g:
            pieces.append((o0, end, float(m[-1]), 1.0 if abs(hold - 1.0) < 1e-4 else hold))
        else:
            pieces += [(o0, o0 + g, float(m[-1]), 1.0), (o0 + g, end, float(m[-1] + g), hold)]
    out = np.zeros((y.shape[0], out_len))
    for k, (o0, o1, mo, ratio) in enumerate(pieces):
        if o0 >= out_len:
            break
        o1 = min(o1, out_len)
        a, seg = _piece(y, sr, o0, o1, mo, ratio, h, out_len, engine)
        n = seg.shape[1]
        w = np.ones(n)
        if k > 0 and a == o0 - h and n >= 2 * h:
            w[:2 * h] *= np.sin(np.linspace(0, np.pi / 2, 2 * h)) ** 2
        if k < len(pieces) - 1 and a + n == o1 + h and n >= 2 * h:
            w[n - 2 * h:] *= np.cos(np.linspace(0, np.pi / 2, 2 * h)) ** 2
        out[:, a:a + n] += seg * w
    return out
