"""Objective audio measurements and CPU-only edit primitives for stems / remix / remaster (REM-*, STEM-*, STU-029).

Pure numpy/scipy/librosa/pyloudnorm; no model, no GPU, no network. Everything here MEASURES or does plain DSP and says
so: nothing is a perceptual verdict (listening stays with the owner). Arrays are float32, shape (channels, samples).
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

EPS = 1e-12
CONTINUE_PRE_FADE_MS = 150.0  # a continuation blends the last 150 ms of the original into the engine take (smooth join)
PathOrBytes = Union[str, Path, bytes]


# ------------------------------------------------------------------ io
def load_audio(src: PathOrBytes, sr: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Decode to float32 (channels, samples); resample to `sr` when given. soundfile first, librosa/ffmpeg fallback."""
    import soundfile as sf

    try:
        data, file_sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src),
                                dtype="float32", always_2d=True)
        y = data.T
    except Exception:  # noqa: BLE001 - mp3 on an old libsndfile, etc.
        import librosa

        if isinstance(src, (bytes, bytearray)):
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
                tmp.write(src)
            try:
                y, file_sr = librosa.load(tmp.name, sr=None, mono=False)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        else:
            y, file_sr = librosa.load(str(src), sr=None, mono=False)
        y = np.atleast_2d(y).astype(np.float32)
    if sr is not None and file_sr != sr:
        import librosa

        y = np.stack([librosa.resample(c, orig_sr=file_sr, target_sr=sr) for c in y]).astype(np.float32)
        file_sr = sr
    return np.ascontiguousarray(y), int(file_sr)


def write_wav(path: Path, y: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y.T, -1.0, 1.0), sr, subtype=subtype)


def to_stereo(y: np.ndarray) -> np.ndarray:
    y = np.atleast_2d(y)
    return np.vstack([y, y]) if y.shape[0] == 1 else y[:2]


def mono(y: np.ndarray) -> np.ndarray:
    return np.atleast_2d(y).mean(axis=0)


def db(x: float) -> float:
    return float(20.0 * math.log10(max(float(x), EPS)))


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0


# ------------------------------------------------------------------ alignment / null test
def best_lag(ref: np.ndarray, other: np.ndarray, sr: int, max_s: float = 0.1) -> int:
    """Lag in samples (positive: `other` is late) maximising the cross-correlation of the mono signals, within +-max_s."""
    from scipy.signal import fftconvolve

    a, b = mono(ref).astype(np.float64), mono(other).astype(np.float64)
    n = min(len(a), len(b), sr * 60)
    a, b = a[:n], b[:n]
    if n < 16 or not a.any() or not b.any():
        return 0
    cc = fftconvolve(a, b[::-1], mode="full")
    centre = n - 1
    m = int(max_s * sr)
    seg = cc[centre - m: centre + m + 1]
    return int(m - np.argmax(seg))  # index m is lag 0; larger index = other earlier -> negative


def apply_lag(y: np.ndarray, lag: int, n: int) -> np.ndarray:
    """Shift `y` earlier by `lag` samples (lag>0) or later (lag<0) and fit to length n."""
    if lag > 0:
        y = y[:, lag:]
    elif lag < 0:
        y = np.pad(y, ((0, 0), (-lag, 0)))
    if y.shape[1] < n:
        y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
    return y[:, :n]


def null_test(mix: np.ndarray, parts: list[np.ndarray], sr: int) -> dict[str, Any]:
    """Sum of the parts against the mix: residual level in dB relative to the mix RMS (more negative = closer to an
    exact reconstruction), after compensating a measured lag. Demucs reconstructs the mix only approximately."""
    mix = to_stereo(mix)
    n = min(mix.shape[1], *(p.shape[1] for p in parts))
    total = np.zeros((2, n), np.float64)
    for p in parts:
        total += to_stereo(p)[:, :n]
    total = total.astype(np.float32)
    lag = best_lag(mix[:, :n], total, sr)
    total = apply_lag(total, lag, n)
    res = mix[:, :n] - total
    return {"lag_samples": lag, "lag_ms": round(lag * 1000.0 / sr, 3),
            "residual_db": round(db(rms(res) / max(rms(mix[:, :n]), EPS)), 2),
            "mix_rms_db": round(db(rms(mix[:, :n])), 2), "samples": n}


def remainder(mix: np.ndarray, target: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    """remainder = mix - target after aligning the target to the mix. Returns (remainder, qc). The leakage QC is the
    normalised correlation between remainder and target (0 = nothing of the target is left in the remainder) and the
    residual energy ratio; both are heuristics on a Demucs approximation, not a ground-truth separation score."""
    mix = to_stereo(mix)
    target = to_stereo(target)
    n = min(mix.shape[1], target.shape[1])
    lag = best_lag(mix[:, :n], target[:, :n], sr)
    t = apply_lag(target[:, :n], lag, n)
    rem = (mix[:, :n] - t).astype(np.float32)
    a, b = mono(rem).astype(np.float64), mono(t).astype(np.float64)
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))
    qc = {"lag_ms": round(lag * 1000.0 / sr, 3), "target_rms_db": round(db(rms(t)), 2),
          "remainder_rms_db": round(db(rms(rem)), 2), "leakage_correlation": round(corr, 4),
          "check_sum_db": round(db(rms(mix[:, :n] - (rem + t)) / max(rms(mix[:, :n]), EPS)), 2)}
    return rem, qc


def stem_leakage(vocals: np.ndarray, instrumental: np.ndarray, sr: int) -> dict[str, Any]:
    """Cross-leakage between the vocal and instrumental outputs: normalised correlation (lower is cleaner) and the
    vocals' share of total energy. Disclosure data for the UI, not a quality verdict."""
    n = min(vocals.shape[1], instrumental.shape[1])
    a, b = mono(vocals[:, :n]).astype(np.float64), mono(instrumental[:, :n]).astype(np.float64)
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))
    ev, ei = float(np.sum(a * a)), float(np.sum(b * b))
    return {"vocal_instrumental_correlation": round(corr, 4),
            "vocal_energy_share": round(ev / max(ev + ei, EPS), 4)}


# ------------------------------------------------------------------ splice / seam (REM-005, REM-007)
def splice_repaint(src: np.ndarray, out: np.ndarray, sr: int, start_s: float, end_s: float,
                   fade_ms: float = 30.0, pre_fade_ms: float = 0.0) -> np.ndarray:
    """Original audio everywhere outside [start_s, end_s]; the repainted `out` inside it, cross-faded over `fade_ms`
    INSIDE the interval at each edge, so every sample outside is bit-identical to `src`. Length = len(src), or the engine's
    when it is longer (an extension): samples past the end of `src` are always the engine's."""
    src, out = to_stereo(src), to_stereo(out)
    n_src = src.shape[1]
    n = max(n_src, out.shape[1])  # an extension (continue) is longer than the source: its tail is the engine's, never cut
    if src.shape[1] < n:
        src = np.pad(src, ((0, 0), (0, n - src.shape[1])))
    if out.shape[1] < n:
        out = np.pad(out, ((0, 0), (0, n - out.shape[1])))
    out = out[:, :n]
    a = max(0, min(n, int(round(start_s * sr))))
    b = max(a, min(n, int(round(end_s * sr))))
    w = np.zeros(n, np.float32)
    w[a:b] = 1.0
    w[n_src:] = 1.0  # past the end of the original there is nothing to keep
    f = min(int(fade_ms / 1000.0 * sr), (b - a) // 2)
    if f > 0:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f, endpoint=False))).astype(np.float32)
        if a < n_src:  # a repaint starts inside the original: blend in; an extension starts at its end: a plain join
            w[a:a + f] = ramp
        if b < n_src:  # ... and blends back out only where the original continues
            w[b - f:b] = ramp[::-1]
    pf = min(int(pre_fade_ms / 1000.0 * sr), a)
    if pf > 0:  # a continuation: the last pf samples of the ORIGINAL are blended into the engine's version, so the join is smooth
        up = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, pf, endpoint=False))).astype(np.float32)
        w[a - pf:a] = up
        w[a:a + f] = 1.0
    res = src * (1.0 - w) + out * w
    res[:, : a - pf] = src[:, : a - pf]
    res[:, b:n_src] = src[:, b:n_src]
    return res.astype(np.float32)


def outside_difference(src: np.ndarray, out: np.ndarray, sr: int, start_s: float, end_s: float) -> dict[str, Any]:
    """How far `out` differs from `src` OUTSIDE the repainted interval: RMS difference in dB re src RMS (-inf-ish
    = identical) plus max absolute sample difference and whether it is bit-identical. Inside is reported too."""
    src, out = to_stereo(src), to_stereo(out)
    n = min(src.shape[1], out.shape[1])
    a, b = int(round(start_s * sr)), int(round(end_s * sr))
    mask = np.ones(n, bool)
    mask[max(0, a):min(n, b)] = False
    d = (src[:, :n] - out[:, :n])[:, mask]
    di = (src[:, :n] - out[:, :n])[:, ~mask]
    ref = max(rms(src[:, :n]), EPS)
    return {"outside_diff_db": round(db(rms(d) / ref), 2) if d.size else None,
            "outside_max_abs": float(np.max(np.abs(d))) if d.size else 0.0,
            "outside_bit_identical": bool(d.size == 0 or not d.any()),
            "inside_diff_db": round(db(rms(di) / ref), 2) if di.size else None,
            "length_src": int(src.shape[1]), "length_out": int(out.shape[1])}


def seam_metric(y: np.ndarray, sr: int, boundary_s: float, win_ms: float = 40.0) -> dict[str, Any]:
    """Objective seam check around a join: (1) click ratio, the largest 2nd-difference at the boundary over the 99th
    percentile of the surrounding 2 s; (2) spectral jump, the log-magnitude distance between the 40 ms windows either
    side of the join over the median distance between adjacent windows elsewhere in the surrounding 4 s.
    ratio ~1 = indistinguishable from the rest of the music; >> 1 = an audible-risk jump. Not a listening verdict."""
    y = mono(y).astype(np.float64)
    c = int(round(boundary_s * sr))
    w = int(win_ms / 1000.0 * sr)
    if w < 8 or c - w < 0 or c + w > len(y):
        return {"available": False, "reason": "the boundary is outside the audio"}
    lo, hi = max(w, c - 2 * sr), min(len(y) - 2 * w, c + 2 * sr)
    if hi - lo < 6 * w:
        return {"available": False, "reason": "not enough audio around the boundary"}
    d2 = np.abs(np.diff(y, n=2))
    near = d2[max(0, c - 8): c + 8]
    ctx = np.concatenate([d2[lo:max(lo, c - 64)], d2[c + 64:hi]]) if c + 64 < hi else d2[lo:hi]
    click = float(near.max() / max(np.percentile(ctx, 99), EPS)) if near.size and ctx.size else 1.0
    win = np.hanning(w)

    def spec(i: int) -> np.ndarray:
        return np.log1p(np.abs(np.fft.rfft(y[i:i + w] * win)) * 50.0)

    jump = float(np.linalg.norm(spec(c - w) - spec(c)))
    steps = [float(np.linalg.norm(spec(i) - spec(i + w))) for i in range(lo, hi - 2 * w, w)
             if abs(i - (c - w)) > 2 * w]
    base = float(np.median(steps)) if steps else 1.0
    return {"available": True, "click_ratio": round(click, 3), "spectral_jump_ratio": round(jump / max(base, EPS), 3),
            "boundary_s": round(boundary_s, 3)}


# ------------------------------------------------------------------ loop export (REM-016)
def make_seamless_loop(y: np.ndarray, sr: int, crossfade_ms: float = 40.0, snap_zero: bool = True) -> tuple[np.ndarray, dict]:
    """Loop-point crossfade: the last `crossfade_ms` is blended into the first, so playing the result end-to-start is
    continuous. The loop length is shortened by the fade; start/end are nudged to the nearest rising zero crossing.
    Returns (loop, measurements incl. the wrap discontinuity in dB re RMS before and after)."""
    y = to_stereo(y).astype(np.float32)
    n = y.shape[1]
    f = int(min(crossfade_ms / 1000.0 * sr, n // 4))
    if f < 8:
        return y, {"crossfade_samples": 0, "note": "audio too short to crossfade"}
    before = wrap_discontinuity_db(y)
    if snap_zero:  # start on a rising zero-crossing near the head so the wrap point carries no DC step
        m = mono(y[:, :min(n // 8, sr // 4)])
        zc = np.where((m[:-1] <= 0) & (m[1:] > 0))[0]
        s0 = int(zc[0]) if zc.size else 0
    else:
        s0 = 0
    body = y[:, s0:]
    f = min(f, body.shape[1] // 4)
    head, tail = body[:, :f], body[:, -f:]
    t = np.linspace(0, math.pi / 2, f, endpoint=False, dtype=np.float32)
    # equal-power blend: loop[0:f] = tail fading out -> head fading in, so loop end flows straight into loop start
    mixed = tail * np.cos(t) + head * np.sin(t)
    loop = np.concatenate([mixed, body[:, f:-f]], axis=1)
    after = wrap_discontinuity_db(loop)
    return loop, {"crossfade_samples": int(f), "start_offset_samples": s0, "before_wrap_db": before,
                  "after_wrap_db": after, "loop_seconds": round(loop.shape[1] / sr, 3)}


def wrap_discontinuity_db(y: np.ndarray) -> float:
    """Wrap error in dBFS: how far the first sample is from the linear extrapolation of the last two (the click a
    looping player would produce; 0 = perfectly smooth continuation). Lower is better, -60 dBFS is inaudible."""
    m = mono(y).astype(np.float64)
    pred = 2 * m[-1] - m[-2]
    return round(db(abs(float(m[0] - pred))), 2)


def loop_wrap_ratio(y: np.ndarray) -> float:
    """Wrap step over the 99th-percentile ordinary neighbouring-sample step: <=1 means the join is not a click."""
    m = mono(y).astype(np.float64)
    step = abs(float(m[0] - m[-1]))
    p99 = float(np.percentile(np.abs(np.diff(m)), 99)) + EPS
    return round(step / p99, 4)


# ------------------------------------------------------------------ loudness (REM-012)
def loudness(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Integrated loudness (ITU-R BS.1770 via pyloudnorm), sample peak and a 3-band spectral balance (dB re total)."""
    import pyloudnorm as pyln

    yy = to_stereo(y)
    lufs = float(pyln.Meter(sr).integrated_loudness(yy.T.astype(np.float64)))
    spec = np.abs(np.fft.rfft(mono(yy).astype(np.float64)))
    freqs = np.fft.rfftfreq(len(mono(yy)), 1.0 / sr)
    p = spec ** 2
    tot = max(float(p.sum()), EPS)
    bands = {"low_lt_250": (0, 250), "mid_250_4k": (250, 4000), "high_gt_4k": (4000, sr / 2)}
    out = {k: round(10 * math.log10(max(float(p[(freqs >= lo) & (freqs < hi)].sum()), EPS) / tot), 2)
           for k, (lo, hi) in bands.items()}
    return {"lufs": round(lufs, 2) if math.isfinite(lufs) else None, "peak_dbfs": round(db(float(np.max(np.abs(yy)))), 2),
            "balance_db": out}


# ------------------------------------------------------------------ preservation (REM-002/003/007)
def _tempo(y: np.ndarray, sr: int) -> float:
    import librosa

    t, _ = librosa.beat.beat_track(y=librosa.resample(mono(y), orig_sr=sr, target_sr=22050) if sr != 22050 else mono(y), sr=22050)
    return float(np.atleast_1d(t)[0])


def _fold(ratio: float) -> float:
    """Octave-fold a tempo ratio into [0.75, 1.5): a half/double-time estimate is not a tempo change."""
    while ratio >= 1.5:
        ratio /= 2
    while ratio < 0.75:
        ratio *= 2
    return ratio


def structure_boundaries(y: np.ndarray, sr: int, k: int = 4) -> list[float]:
    """k-1 internal section boundaries (seconds) from agglomerative clustering of chroma+MFCC frames."""
    import librosa

    yy = librosa.resample(mono(y), orig_sr=sr, target_sr=22050) if sr != 22050 else mono(y)
    hop = 2048
    chroma = librosa.feature.chroma_cqt(y=yy, sr=22050, hop_length=hop)
    mf = librosa.feature.mfcc(y=yy, sr=22050, hop_length=hop, n_mfcc=12)
    feat = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mf, axis=1)])
    # pool to ~0.5 s frames, then merge neighbouring segments bottom-up (Ward cost, time-contiguous) down to k segments
    # (no scikit-learn: it is not reliable in every install)
    pool = max(1, int(round(0.5 * 22050 / hop)))
    n = feat.shape[1] // pool
    if n < 4:
        return []
    f = feat[:, : n * pool].reshape(feat.shape[0], n, pool).mean(axis=2).T  # (n, d)
    k = max(2, min(k, n // 2))
    segs = [[i, i + 1] for i in range(n)]

    def cost(a_, b_):
        x, y_ = f[a_[0]:a_[1]], f[b_[0]:b_[1]]
        na, nb = len(x), len(y_)
        return na * nb / (na + nb) * float(np.sum((x.mean(0) - y_.mean(0)) ** 2))

    while len(segs) > k:
        j = min(range(len(segs) - 1), key=lambda i: cost(segs[i], segs[i + 1]))
        segs[j] = [segs[j][0], segs[j + 1][1]]
        del segs[j + 1]
    return [round(seg[0] * pool * hop / 22050, 3) for seg in segs[1:]]


def ssm_correlation(src: np.ndarray, out: np.ndarray, sr: int) -> Optional[float]:
    """Structure preservation without picking boundaries: Pearson correlation of the two songs' self-similarity
    matrices (1 s pooled chroma+MFCC, cosine). Same repetition / section layout over time -> near 1."""
    import librosa

    mats = []
    for y in (src, out):
        yy = librosa.resample(mono(y), orig_sr=sr, target_sr=22050) if sr != 22050 else mono(y)
        hop = 2048
        feat = np.vstack([librosa.util.normalize(librosa.feature.chroma_cqt(y=yy, sr=22050, hop_length=hop), axis=1),
                          librosa.util.normalize(librosa.feature.mfcc(y=yy, sr=22050, hop_length=hop, n_mfcc=12)[1:], axis=1)])
        pool = max(1, int(round(22050 / hop)))
        n = feat.shape[1] // pool
        if n < 4:
            return None
        f = feat[:, : n * pool].reshape(feat.shape[0], n, pool).mean(axis=2).T
        f = f - f.mean(0)
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + EPS)
        mats.append(f @ f.T)
    n = min(m.shape[0] for m in mats)
    iu = np.triu_indices(n, k=1)
    a, b = mats[0][:n, :n][iu], mats[1][:n, :n][iu]
    if a.std() < EPS or b.std() < EPS:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def preservation(src: np.ndarray, out: np.ndarray, sr: int, tol_s: float = 2.0) -> dict[str, Any]:
    """Tempo, structure and harmony preservation of `out` relative to `src` (cover / repaint / extend checks).
    tempo_ratio folded to octave; section_boundary_match = share of src boundaries with an out boundary within tol_s;
    structure_ssm_corr = correlation of the self-similarity matrices (the section/repetition layout; the primary structure
    figure). section_boundary_match is a coarse cross-check from a simple clustering and is noisy on short clips.
    chroma_corr = mean per-frame correlation of 12-bin chroma (key/harmony kept ~1; a genre change keeps harmony roughly);
    rms_envelope_corr = Pearson of 0.5 s energy envelopes (dynamics / structure shape)."""
    import librosa

    s22 = librosa.resample(mono(src), orig_sr=sr, target_sr=22050)
    o22 = librosa.resample(mono(out), orig_sr=sr, target_sr=22050)
    n = min(len(s22), len(o22))
    ts, to = _tempo(src, sr), _tempo(out, sr)
    cs = librosa.feature.chroma_cqt(y=s22[:n], sr=22050, hop_length=2048)
    co = librosa.feature.chroma_cqt(y=o22[:n], sr=22050, hop_length=2048)
    m = min(cs.shape[1], co.shape[1])
    cs, co = cs[:, :m], co[:, :m]
    num = (cs * co).sum(0)
    den = np.linalg.norm(cs, axis=0) * np.linalg.norm(co, axis=0) + EPS
    chroma_corr = float(np.mean(num / den))
    # global key-profile (mean chroma) similarity
    gk = float(np.dot(cs.mean(1), co.mean(1)) / (np.linalg.norm(cs.mean(1)) * np.linalg.norm(co.mean(1)) + EPS))
    hop = 11025
    es = librosa.feature.rms(y=s22[:n], frame_length=hop * 2, hop_length=hop)[0]
    eo = librosa.feature.rms(y=o22[:n], frame_length=hop * 2, hop_length=hop)[0]
    mm = min(len(es), len(eo))
    env = float(np.corrcoef(es[:mm], eo[:mm])[0, 1]) if mm > 3 and es[:mm].std() > 0 and eo[:mm].std() > 0 else None
    k = 4
    bs, bo = structure_boundaries(src, sr, k), structure_boundaries(out, sr, k)
    matched = sum(1 for b in bs if bo and min(abs(b - c) for c in bo) <= tol_s)
    ratio = _fold(to / ts) if ts > 0 else None
    return {"tempo_src_bpm": round(ts, 2), "tempo_out_bpm": round(to, 2),
            "tempo_ratio_folded": round(ratio, 4) if ratio else None,
            "tempo_change_pct": round(abs(ratio - 1) * 100, 2) if ratio else None,
            "chroma_corr_framewise": round(chroma_corr, 4), "key_profile_similarity": round(gk, 4),
            "rms_envelope_corr": round(env, 4) if env is not None else None,
            "structure_ssm_corr": ssm_correlation(src, out, sr),
            "boundaries_src_s": bs, "boundaries_out_s": bo,
            "section_boundary_match": round(matched / len(bs), 3) if bs else None, "tolerance_s": tol_s,
            "duration_src_s": round(src.shape[-1] / sr, 2), "duration_out_s": round(out.shape[-1] / sr, 2)}


def onset_alignment(a: np.ndarray, b: np.ndarray, sr: int, tol_ms: float = 70.0) -> dict[str, Any]:
    """Share of onsets of `a` that have an onset of `b` within tol_ms (backing vs original vocal etc.) and the median offset."""
    import librosa

    a22, b22 = (librosa.resample(mono(x), orig_sr=sr, target_sr=22050) for x in (a, b))
    oa = librosa.onset.onset_detect(y=a22, sr=22050, units="time", backtrack=False)
    ob = librosa.onset.onset_detect(y=b22, sr=22050, units="time", backtrack=False)
    if not len(oa) or not len(ob):
        return {"available": False, "onsets_a": int(len(oa)), "onsets_b": int(len(ob))}
    off = np.array([np.min(np.abs(ob - t)) for t in oa])
    return {"available": True, "onsets_a": int(len(oa)), "onsets_b": int(len(ob)),
            "aligned_share": round(float(np.mean(off <= tol_ms / 1000.0)), 3),
            "median_offset_ms": round(float(np.median(off) * 1000), 1), "tolerance_ms": tol_ms}


def mix_distinctness(mix: np.ndarray, sources: list[np.ndarray], sr: int) -> dict[str, Any]:
    """REM-015: a mashup must differ from either source. Per source: spectral-envelope (log-mel mean) cosine and the
    time-aligned waveform correlation of the mono signals over the shared length."""
    import librosa

    res = []
    m = librosa.resample(mono(mix), orig_sr=sr, target_sr=22050)
    for s in sources:
        s22 = librosa.resample(mono(s), orig_sr=sr, target_sr=22050)
        n = min(len(m), len(s22))
        a, b = m[:n].astype(np.float64), s22[:n].astype(np.float64)
        wc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))
        alpha = float(np.dot(a, b) / (np.dot(b, b) + EPS))
        resid = float(np.sum((a - alpha * b) ** 2) / (np.sum(a ** 2) + EPS))
        res.append({"waveform_corr": round(wc, 4), "unexplained_by_this_source_db": round(10 * math.log10(max(resid, EPS)), 2)})
    return {"per_source": res}


def splice_repaint_bytes(ref_path: Path, out_data: bytes, ext: str, start_s: float, end_s: float,
                         fade_ms: float = 30.0) -> tuple[bytes, dict[str, Any]]:
    """Generation post-process (REM-007): the engine's repaint take is decoded, the original is spliced back everywhere
    outside [start_s, end_s] (sample exact, cross-fade only inside), and the result is re-encoded losslessly in the same
    container. Only wav/flac: a lossy mp3 round trip cannot keep samples, so such takes are reported, not spliced.
    Returns (bytes, report); the original bytes come back unchanged when splicing does not apply."""
    import soundfile as sf

    ext = (ext or "").lower().lstrip(".")
    if ext not in ("wav", "flac"):
        return out_data, {"applied": False, "reason": f"{ext or 'lossy'} output cannot keep original samples; use WAV or FLAC"}
    src, ssr = load_audio(Path(ref_path))
    out, osr = load_audio(out_data)
    if ssr != osr:
        return out_data, {"applied": False, "reason": f"sample rates differ ({ssr} vs {osr} Hz)"}
    info = sf.info(io.BytesIO(out_data))
    if end_s <= start_s:  # ACE-Step: end -1 / unset = to the end of the audio
        end_s = src.shape[1] / osr
    a_i, b_i = int(start_s * osr), int(min(end_s * osr, src.shape[1]))
    silent_region = b_i - a_i > osr // 2 and rms(src[:, a_i:b_i]) < 1e-4  # the context is silent there: a continuation
    pre = CONTINUE_PRE_FADE_MS if silent_region else 0.0
    spliced = splice_repaint(src, out, osr, start_s, end_s, fade_ms, pre_fade_ms=pre)
    n = spliced.shape[1]
    buf = io.BytesIO()
    sf.write(buf, np.clip(spliced.T, -1.0, 1.0), osr, format=ext.upper(), subtype=info.subtype if info.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT") else "PCM_24")
    res = {"applied": True, "start_s": start_s, "end_s": end_s, "fade_ms": fade_ms, "continuation": bool(silent_region),
           "original_exact_until_s": round(start_s - pre / 1000.0, 4), "pre_fade_ms": pre, "samples": int(n),
           "length_engine_take": int(out.shape[1]), "length_original": int(src.shape[1])}
    res.update(outside_difference(src, load_audio(buf.getvalue())[0], osr, start_s - pre / 1000.0, end_s))
    return buf.getvalue(), res
