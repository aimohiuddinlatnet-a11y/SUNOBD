"""WP-24 conservative confirmation of a hit on the FINAL MIX buffer (docs/VID_ARRANGEMENT_API.md section 7).

Why: the WP-13 detector (sync.events) measures an event's rise on the event's own spectral group. That is the right
definition for finding musical onsets, but it also accepts events that are band-limited or soft in the mix (a quiet
tick over loud strings, a hi-hat over a sustained pad). Live run arrprec030 (B026) showed synthetic accents that WP-13
found at ~0 ms while they sat ~15 dB under the mix and an independent verifier found nothing. A hit is therefore
declared HONOURED only when this second, deliberately conservative criterion also finds the event on the mix.

Criterion (all must hold; numbers in scoring_config CONFIRM_*):
  1. Broadband energy step: at some onset p within +/- tolerance of the target, the mean power of the window after p
     exceeds the mean power of the window before p by >= CONFIRM_MIN_STEP_DB on EVERY window length of
     CONFIRM_STEP_WINDOWS_MS (20 ms and 40 ms). p is a local maximum of that step (+/-10 ms); the step curve is evaluated
     10 ms beyond the tolerance so that a step still rising at the tolerance edge (onset outside) is not accepted.
  2. Audible: the 40 ms after p are >= CONFIRM_MIN_POST_DBFS.
  3. Spectral-flux peak: log-power spectral flux (Hann 1024, 1 ms hop, 10 ms lag, 40 Hz-16 kHz, mean of the
     half-wave-rectified bin differences) has a local maximum within +/- CONFIRM_FLUX_PEAK_MS of p that exceeds the
     robust context level median + CONFIRM_FLUX_K * 1.4826 * MAD over +/- CONFIRM_FLUX_CONTEXT_S.
  4. Same event: when the WP-13 event is given, |p - event| <= CONFIRM_AGREE_MS.
  5. Inserted accents only (accent=True; B029): the 40 ms after p must not be quieter than the surrounding music, i.e.
     post power >= mean power of the mix over p +/- CONFIRM_FLUX_CONTEXT_S (ACCENT_MIN_OVER_CONTEXT_DB = 0 dB, no
     tuned number: an inserted accent below the average level of the music around it does not mark the hit). Checks
     1-3 are relative to the 20 / 40 ms before p and to a scale-free flux context, so an accent sized against a decay
     gap (wp24prec060 hit-007: gap -55 dBFS, accent -36.6 dBFS, music around it -26.7 dBFS) passed them while the
     independent verifier found no event. Composed (NATIVE / WARP) events are not judged by this rule.
  6. Inserted accents only (B034): the CONFIRM_MIN_STEP_DB step must also hold against every pre window moved back by
     up to CONFIRM_ACCENT_PRE_GUARD_MS (= the short step window, 20 ms; worst case over a 0.5 ms grid), on every step
     window, at check 1's detection point (check 1 with its pre window moved back). Checks 1 and 5 passed for wp25prec030 hit-005 although the accent arrived on the
     decaying tail of a music re-attack 90 ms earlier: 7.08 dB over the 40 ms right before it, only 5.32 dB over the
     music 20 ms earlier, +6.14 dB over the +/-0.5 s MEAN; the independent verifier (pre window ending 10 ms before its
     onset) found no event. The step must exist against the music, not only against its momentary decay. Reason
     ACCENT_NOT_ABOVE_RECENT_MUSIC. Composed events are not judged by this rule (on the saved exports it would refuse
     composed events the verifier confirms, e.g. wp24prec060 hit-014 WARP).
  7. Inserted accents only (P1): the CONFIRM_MIN_STEP_DB step (min over the step windows, best position within +/-10 ms of
     check 1's detection point) must also exist on the mix HIGH-PASSED at CONFIRM_ACCENT_SUB_BAND_HZ (150 Hz = the WP-13
     'sub' band edge). Checks 1-6 are broadband POWER steps, and the power of a ~48 Hz sub_boom is all in the sub band: an
     accent that exists only there passed checks 1-6 and a marginal flux z on a rain texture while the independent
     verifier (log-magnitude flux over 40 Hz-16 kHz) found no event (harness scripts/vid_p1_accent_kinds.py: 9 of 162
     sub_boom trials; step above 150 Hz 2.4-3.0 dB). Reason ACCENT_SUB_BAND_ONLY. Composed events are not judged.

There is no nearest-value fallback and no clamping: failing any check returns confirmed=False with a typed reason.
This module is the arranger's own implementation; it does not import or copy scripts/vid_sync_verify.py (which must
stay independent). Numbers were chosen a priori (6 dB = the documented minimum audible step of the project), not tuned
to make live runs pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d

from .. import scoring_config as sc
from ..sync import to_mono

REASON_EDGE = "EDGE"
REASON_NO_STEP = "NO_ENERGY_STEP"
REASON_INAUDIBLE = "INAUDIBLE"
REASON_NO_FLUX = "NO_FLUX_PEAK"
REASON_DISAGREE = "DETECTOR_DISAGREEMENT"
REASON_BELOW_CONTEXT = "ACCENT_BELOW_MUSIC"      # B029: an inserted accent quieter than the music around it
REASON_NOT_ABOVE_RECENT_MUSIC = "ACCENT_NOT_ABOVE_RECENT_MUSIC"   # B034: step only over the music's decaying tail
REASON_SUB_BAND_ONLY = "ACCENT_SUB_BAND_ONLY"     # P1: step only in the sub band (< 150 Hz), none above it
REASONS = (REASON_EDGE, REASON_NO_STEP, REASON_INAUDIBLE, REASON_NO_FLUX, REASON_DISAGREE, REASON_BELOW_CONTEXT,
           REASON_NOT_ABOVE_RECENT_MUSIC, REASON_SUB_BAND_ONLY)
CRITERION = "WP-24 conservative final-mix criterion (broadband step + spectral-flux peak)"
CRITERION_ACCENT = (CRITERION[:-1] + "; inserted accent not below the surrounding music and its step held against the"
                    " music of the preceding guard + window, and its step present above the sub band)")
ACCENT_MIN_OVER_CONTEXT_DB = sc.ACCENT_MIN_OVER_CONTEXT_DB   # B029 (config_hash): alias of the scoring_config value
_EPS = 1e-12
_LOCAL_MS = 10.0
_STEP_HOP_MS = 0.5


@dataclass(frozen=True)
class Confirmation:
    confirmed: bool
    reason: Optional[str]
    onset_sample: Optional[int]          # refined onset of the best energy step (also when not confirmed)
    error_ms: Optional[float]            # onset - target
    step_db: Optional[float]             # min over the step windows at the detection point (largest step)
    steps_db: dict                       # {"20": dB, "40": dB} at the onset
    flux_z: Optional[float]              # robust z of the flux peak near the onset
    post_dbfs: Optional[float]
    agree_ms: Optional[float] = None     # onset - WP-13 event (when given)
    accent: bool = False                 # B029 context rule applied (inserted accent)
    context_dbfs: Optional[float] = None  # mean power of the mix over onset +/- CONFIRM_FLUX_CONTEXT_S (accent only)
    step_over_recent_music_db: Optional[float] = None   # B034 check 6: worst-case guarded step (accent only)
    step_above_sub_db: Optional[float] = None           # P1 check 7: step on the mix high-passed at the sub-band edge

    def to_dict(self, sr: Optional[int] = None) -> dict:
        d = {"confirmed": self.confirmed, "reason": self.reason,
             "criterion": CRITERION_ACCENT if self.accent else CRITERION,
             "error_ms": self.error_ms, "step_db": self.step_db, "steps_db": dict(self.steps_db),
             "flux_z": self.flux_z, "post_dbfs": self.post_dbfs, "agree_ms": self.agree_ms}
        if self.accent:
            d["context_dbfs"] = self.context_dbfs
            d["post_over_context_db"] = (None if self.context_dbfs is None or self.post_dbfs is None
                                         else _r(self.post_dbfs - self.context_dbfs, 2))
            d["step_over_recent_music_db"] = self.step_over_recent_music_db
            d["step_above_sub_db"] = self.step_above_sub_db
        if sr is not None:
            d["onset_us"] = None if self.onset_sample is None else int(round(self.onset_sample / sr * 1e6))
        return d


def mono_of(audio) -> np.ndarray:
    """(n, ch), (ch, n) or 1-D -> mono float64 (mean of channels)."""
    return to_mono(np.asarray(audio, dtype=np.float64))


def _r(x: Optional[float], k: int = 3) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def _steps(x: np.ndarray, sr: int, cands: np.ndarray) -> np.ndarray:
    """(n_windows, n_cands) energy step in dB (after / before) at each candidate onset."""
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    out = []
    for wms in sc.CONFIRM_STEP_WINDOWS_MS:
        w = max(1, int(round(wms / 1000.0 * sr)))
        post = (cs[cands + w] - cs[cands]) / w
        pre = (cs[cands] - cs[cands - w]) / w
        out.append(10.0 * np.log10((post + _EPS) / (pre + _EPS)))
    return np.asarray(out)


def guarded_step_db(x: np.ndarray, sr: int, p: int) -> float:
    """B034 check 6: min over the step windows w of  post(p, p + w) - MAX over g in [0, guard] (0.5 ms grid) of
    pre(p - g - w, p - g), in dB. The pre window never reaches before sample 0 (clipped)."""
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    hop = max(1, int(round(_STEP_HOP_MS / 1000.0 * sr)))
    guard = int(round(sc.CONFIRM_ACCENT_PRE_GUARD_MS / 1000.0 * sr))
    worst = np.inf
    for wms in sc.CONFIRM_STEP_WINDOWS_MS:
        w = max(1, int(round(wms / 1000.0 * sr)))
        post = (cs[min(x.size, p + w)] - cs[p]) / max(1, min(x.size, p + w) - p)
        ends = np.clip(p - np.arange(0, guard + 1, hop, dtype=np.int64), 1, None)
        starts = np.clip(ends - w, 0, None)
        pre = float(np.max((cs[ends] - cs[starts]) / (ends - starts)))
        worst = min(worst, 10.0 * np.log10((post + _EPS) / (pre + _EPS)))
    return float(worst)


def step_above_sub_db(x: np.ndarray, sr: int, p: int) -> float:
    """P1 check 7: best (over +/-_LOCAL_MS around the detection point p, 0.5 ms grid) of the min-over-windows energy step
    of the mix high-passed at CONFIRM_ACCENT_SUB_BAND_HZ (4th-order Butterworth, causal, run on a local segment whose
    start lies 0.3 s before p so the filter has settled)."""
    from scipy.signal import butter, sosfilt
    wmax = max(int(round(w / 1000.0 * sr)) for w in sc.CONFIRM_STEP_WINDOWS_MS)
    ext = int(round(_LOCAL_MS / 1000.0 * sr))
    a = max(0, p - int(0.3 * sr))
    b = min(x.size, p + ext + wmax + 1)
    seg = sosfilt(butter(4, sc.CONFIRM_ACCENT_SUB_BAND_HZ, "highpass", fs=sr, output="sos"), x[a:b])
    hop = max(1, int(round(_STEP_HOP_MS / 1000.0 * sr)))
    cands = np.arange(p - ext, p + ext + 1, hop, dtype=np.int64) - a
    cands = cands[(cands - wmax >= 0) & (cands + wmax <= seg.size)]
    if cands.size == 0:
        return float("-inf")
    return float(_steps(seg, sr, cands).min(axis=0).max())


def _flux(x: np.ndarray, sr: int, centre: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame centres (absolute samples) and log-power spectral flux around `centre` (+/- context + peak window)."""
    nfft = int(sc.CONFIRM_FLUX_NFFT)
    hop = max(1, int(round(sc.CONFIRM_FLUX_HOP_MS / 1000.0 * sr)))
    lag = max(1, int(round(sc.CONFIRM_FLUX_LAG_MS / sc.CONFIRM_FLUX_HOP_MS)))
    span = int(round((sc.CONFIRM_FLUX_CONTEXT_S + sc.CONFIRM_FLUX_LAG_MS / 1000.0) * sr))
    centres = np.arange(centre - span, centre + span + 1, hop, dtype=np.int64)
    lo = int(centres[0]) - nfft // 2
    hi = int(centres[-1]) + nfft // 2
    seg = np.zeros(hi - lo, dtype=np.float64)                 # outside the buffer = digital silence (zero padding)
    a, b = max(0, lo), min(x.size, hi)
    if b > a:
        seg[a - lo:b - lo] = x[a:b]
    from numpy.lib.stride_tricks import sliding_window_view
    frames = sliding_window_view(seg, nfft)[(centres - nfft // 2 - lo)]
    spec = np.abs(np.fft.rfft(frames * np.hanning(nfft), axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (f >= sc.CONFIRM_FLUX_BAND_HZ[0]) & (f <= min(sc.CONFIRM_FLUX_BAND_HZ[1], sr / 2 - 1))
    p = spec[:, band]
    floor = max(float(p.max()) * 1e-8, 1e-20)                 # 80 dB range under the loudest bin of the region
    L = 10.0 * np.log10(p + floor)
    fl = np.zeros(L.shape[0])
    fl[lag:] = np.mean(np.maximum(0.0, L[lag:] - L[:-lag]), axis=1)
    return centres[lag:], fl[lag:]


def _refine_onset(x: np.ndarray, sr: int, p0: int, w: int) -> int:
    """Onset time inside the step found at p0: the energy-step maximum is flat over the quiet lead-in of a decaying
    hit, so the onset is the first 0.5 ms frame (from p0 - w) whose power reaches the dB midpoint between the level
    before (p0 - 2w .. p0 - w) and the first peak after p0 (within w)."""
    f = max(1, int(round(0.0005 * sr)))
    a = max(0, p0 - 2 * w)
    seg = x[a:min(x.size, p0 + w)]
    k = seg.size // f
    if k < 4:
        return p0
    e = 10.0 * np.log10(np.mean(seg[:k * f].reshape(k, f) ** 2, axis=1) + _EPS)
    i0 = min(k - 1, (p0 - a) // f)
    nw = max(1, w // f)
    pre = float(np.mean(e[:max(1, i0 - nw)]))
    peak = float(np.max(e[i0:])) if i0 < k else float(np.max(e))
    mid = pre + 0.5 * (peak - pre)
    lo = max(0, i0 - nw)
    idx = np.flatnonzero(e[lo:] >= mid)
    return int(a + (lo + int(idx[0])) * f) if idx.size else p0


def confirm_hit(audio, sr: int, target: int, tol_ms: float, *, ref_sample: Optional[int] = None,
                mono: Optional[np.ndarray] = None, accent: bool = False) -> Confirmation:
    """Conservative confirmation of an event at `target` (sample of `audio`) within +/- tol_ms. See module doc.
    accent=True: the hit is marked by an INSERTED accent, which must also not be quieter than the music around it
    (check 5, B029) and whose step must hold against the music of the preceding guard + window (check 6, B034)."""
    x = mono if mono is not None else mono_of(audio)
    n = x.size
    win = [max(1, int(round(w / 1000.0 * sr))) for w in sc.CONFIRM_STEP_WINDOWS_MS]
    wmax = max(win)
    tol = int(np.floor(tol_ms / 1000.0 * sr))
    ext = tol + int(round(_LOCAL_MS / 1000.0 * sr))
    hop = max(1, int(round(_STEP_HOP_MS / 1000.0 * sr)))
    if target - ext - wmax < 0 or target + ext + wmax > n:      # the whole tolerance window must be measurable
        return Confirmation(False, REASON_EDGE, None, None, None, {}, None, None, accent=accent)
    cands = np.arange(target - ext, target + ext + 1, hop, dtype=np.int64)
    st = _steps(x, sr, cands)
    smin = st.min(axis=0)
    loc = max(1, int(round(_LOCAL_MS / _STEP_HOP_MS)))
    is_max = smin >= maximum_filter1d(smin, size=2 * loc + 1, mode="nearest") - 1e-9
    inside = np.abs(cands - target) <= tol
    # a maximum at the ends of the extended curve may still rise outward: never accepted
    is_max[:loc] = False
    is_max[-loc:] = False
    ok = np.flatnonzero(is_max & inside & (smin >= sc.CONFIRM_MIN_STEP_DB))
    if ok.size == 0:
        j = int(np.argmax(np.where(inside, smin, -np.inf))) if inside.any() else int(np.argmax(smin))
        p = int(cands[j])
        return Confirmation(False, REASON_NO_STEP, p, _r((p - target) / sr * 1000.0), _r(smin[j]),
                            {f"{w:g}": _r(st[i, j]) for i, w in enumerate(sc.CONFIRM_STEP_WINDOWS_MS)}, None, None,
                            accent=accent)
    j = int(ok[np.argmax(smin[ok])])
    p = _refine_onset(x, sr, int(cands[j]), win[0])
    if abs(p - target) > tol:                                 # the refined onset left the tolerance: no clamping
        return Confirmation(False, REASON_NO_STEP, p, _r((p - target) / sr * 1000.0), _r(smin[j]), {}, None, None,
                            accent=accent)
    stp = st[:, j]                                            # the step is judged where it is largest (detection)
    steps_db = {f"{w:g}": _r(stp[i]) for i, w in enumerate(sc.CONFIRM_STEP_WINDOWS_MS)}
    step = float(stp.min())
    err = _r((p - target) / sr * 1000.0)
    w40 = win[-1]
    post_db = 10.0 * np.log10(float(np.mean(x[p:p + w40] ** 2)) + _EPS)
    if post_db < sc.CONFIRM_MIN_POST_DBFS:
        return Confirmation(False, REASON_INAUDIBLE, p, err, _r(step), steps_db, None, _r(post_db, 2), accent=accent)
    ctx_db = None
    if accent:                                                # check 5 (B029): not below the surrounding music
        cw = int(round(sc.CONFIRM_FLUX_CONTEXT_S * sr))
        a, b = max(0, p - cw), min(n, p + cw)
        ctx_db = 10.0 * np.log10(float(np.mean(x[a:b] ** 2)) + _EPS)
        if post_db < ctx_db + sc.ACCENT_MIN_OVER_CONTEXT_DB:
            return Confirmation(False, REASON_BELOW_CONTEXT, p, err, _r(step), steps_db, None, _r(post_db, 2),
                                accent=True, context_dbfs=_r(ctx_db, 2))
    g_step = None
    if accent:                                                # check 6 (B034): over the music, not only its tail
        g_step = guarded_step_db(x, sr, int(cands[j]))       # where check 1 judged the step (detection point)
        if g_step < sc.CONFIRM_MIN_STEP_DB:
            return Confirmation(False, REASON_NOT_ABOVE_RECENT_MUSIC, p, err, _r(step), steps_db, None,
                                _r(post_db, 2), accent=True, context_dbfs=_r(ctx_db, 2),
                                step_over_recent_music_db=_r(g_step))
    sub_step = None
    if accent:                                                # check 7 (P1): the step must exist above the sub band
        sub_step = step_above_sub_db(x, sr, int(cands[j]))
        if sub_step < sc.CONFIRM_MIN_STEP_DB:
            return Confirmation(False, REASON_SUB_BAND_ONLY, p, err, _r(step), steps_db, None, _r(post_db, 2),
                                accent=True, context_dbfs=_r(ctx_db, 2), step_over_recent_music_db=_r(g_step),
                                step_above_sub_db=_r(sub_step))
    ctx = {"accent": accent, "context_dbfs": None if ctx_db is None else _r(ctx_db, 2),
           "step_over_recent_music_db": None if g_step is None else _r(g_step),
           "step_above_sub_db": None if sub_step is None else _r(sub_step)}
    centres, fl = _flux(x, sr, p)
    med = float(np.median(fl))
    mad = float(np.median(np.abs(fl - med))) * 1.4826
    scale = max(mad, 1e-6)
    near = np.flatnonzero(np.abs(centres - p) <= int(round(sc.CONFIRM_FLUX_PEAK_MS / 1000.0 * sr)))
    flux_z = None
    flux_ok = False
    if near.size:
        lw = max(1, int(round(_LOCAL_MS / sc.CONFIRM_FLUX_HOP_MS)))
        peaks = fl >= maximum_filter1d(fl, size=2 * lw + 1, mode="nearest") - 1e-12     # local maxima (+/-10 ms)
        cand = near[peaks[near]]
        if cand.size:
            k = int(cand[np.argmax(fl[cand])])
            flux_z = (float(fl[k]) - med) / scale
            flux_ok = bool(flux_z >= sc.CONFIRM_FLUX_K)
    if not flux_ok:
        return Confirmation(False, REASON_NO_FLUX, p, err, _r(step), steps_db, _r(flux_z, 2), _r(post_db, 2), **ctx)
    agree = None
    if ref_sample is not None:
        agree = _r((p - int(ref_sample)) / sr * 1000.0)
        if abs(p - int(ref_sample)) > sc.CONFIRM_AGREE_MS / 1000.0 * sr:
            return Confirmation(False, REASON_DISAGREE, p, err, _r(step), steps_db, _r(flux_z, 2), _r(post_db, 2),
                                agree, **ctx)
    return Confirmation(True, None, p, err, _r(step), steps_db, _r(flux_z, 2), _r(post_db, 2), agree, **ctx)


def chance_level(audio, sr: int, tol_ms: float, positions: int = sc.CONFIRM_CHANCE_POSITIONS,
                 seed: int = 2417) -> dict:
    """Fraction of deterministic random positions of the same audio that the criterion would confirm (no WP-13
    agreement required): read coverage against it, a coverage near chance proves nothing."""
    x = mono_of(audio)
    n = x.size
    if n < 2 * sr or positions <= 0:
        return {"positions": 0, "p_confirmed_within_tolerance": 0.0, "tolerance_ms": tol_ms}
    rng = np.random.default_rng(seed)
    pos = rng.integers(sr // 2, n - sr // 2, size=positions)
    hits = sum(1 for p in pos if confirm_hit(None, sr, int(p), tol_ms, mono=x).confirmed)
    return {"positions": int(positions), "p_confirmed_within_tolerance": round(hits / positions, 4),
            "tolerance_ms": round(float(tol_ms), 3), "criterion": CRITERION}
