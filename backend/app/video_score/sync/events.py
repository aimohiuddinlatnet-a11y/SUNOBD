"""Robust musical-event detection (WP-13). CPU only, numpy/scipy/librosa (ISC), no GPL code.

An EVENT is an instant where new acoustic energy starts abruptly: a note / chord attack, a drum hit, a sharp level
step. Every event carries a sample-accurate time, its strength, a 0..1 confidence and the bands it was seen in.

Pipeline (see docs/VID_EVENT_DETECTION.md for the numbers and the reasons behind them):
  1. Silence gate: peak < -60 dBFS or RMS < -70 dBFS -> no events at all.
  2. STFT (Hann, ~21 ms window, 5 ms hop, zero padding at the file edges), magnitudes log-compressed with
     log1p(gamma * |X|) where 1/gamma sits 60 dB under the loud reference of the file. Below that, flux is ~0.
  3. SuperFlux-style spectral flux (Boeck & Widmer 2013): the reference frame (lag 2 = 10 ms) is max-filtered over
     +/-1 bin, so vibrato that moves a partial to a neighbouring bin does not register as new energy. Flux is summed
     in 5 bands (30-150, 150-500, 500-2k, 2k-6k, 6k-16k Hz) = the multiband flux.
  4. Adaptive threshold: a candidate is a local maximum of the summed flux (+/- min_sep / 2) that exceeds
     local median (+/-0.5 s) + k * local MAD + delta. A stationary signal (noise, a held chord) has a flat flux curve
     and produces no candidate.
  5. SUSTAINED-NOTE REJECTION (the part the old detectors lacked, B017/B020). For each candidate, the bins holding
     60 % of its log flux (each bin weighted by its audibility, +/-1 bin dilation for vibrato) form a GROUP. On the
     group's 10 ms-smoothed power envelope we require
       - a rise >= 6 dB between the pre-window (-60..-20 ms, inside the file) and the peak within +40 ms
         (dense-texture second chance: >= 3 of the 8 strongest new bins each rise >= 9 dB, flux >= 1.5 x threshold);
       - NOT still rising: the peak within +80..150 ms (up to the next candidate) may exceed the +40 ms peak by at
         most 3 dB. Slow attacks, swells, crossfades and tremolo cycles keep rising -> rejected;
       - a 10 %->90 % attack <= 35 ms (STFT-resolution; a step measures ~5-10 ms);
       - not weak on both axes (flux < 1.25 x threshold AND rise < 10 dB is what stationary noise does);
       - the group holds >= -30 dB of the frame energy (audible).
  6. Sample-accurate time from two estimators: (a) spectral group: 1 ms-hop STFT of the group bins, onset where the
     above-pre amplitude crosses 50 % of its first strong peak (with a symmetric window this is the step instant);
     (b) band: zero-phase band-pass + Hilbert envelope, walk back from the first strong peak to pre + 20 % of the
     rise, ignoring dips < 2 ms. Agree within 10 ms -> mean; else (a), confidence x 0.8. No clean crossing in the
     search region -> the candidate is dropped (never a window edge).
  7. Minimum separation (default 50 ms): of two events closer than that, the more confident one is kept.
  8. Beat + downbeat tracking: librosa beat_track on librosa's own onset envelope (22.05 kHz, hop 256). Beats are NOT
     events: a beat with no confirmed acoustic event under it is a grid estimate only and is returned separately.
     An event within 50 ms of a tracked beat is labelled 'beat' (or 'downbeat'; downbeats are an ESTIMATE, 4/4 phase
     chosen by low-band event strength) when beat confidence >= 0.3, with a +0.05 confidence bonus.

Confidence = weighted mix of rise margin, attack sharpness, flux salience over the adaptive threshold and band
agreement (+ beat bonus), clipped to 0..1. `nearest_event` only returns events above a confidence floor and inside
the window; it returns None otherwise, never a clamped time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from . import to_mono

# --------------------------------------------------------------------------------------------- configuration
BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("sub", 30.0, 150.0), ("low", 150.0, 500.0), ("mid", 500.0, 2000.0),
    ("high", 2000.0, 6000.0), ("air", 6000.0, 16000.0))

SILENCE_PEAK_DBFS = -60.0
SILENCE_RMS_DBFS = -70.0
WIN_MS = 21.0
HOP_MS = 5.0
FLUX_LAG = 2                       # frames (10 ms)
LOG_RANGE_DB = 60.0                # dynamic range of the log compression under the loud reference
THR_MEDIAN_S = 0.5                 # half-width of the adaptive median window
THR_K_MAD = 3.0
THR_DELTA = 0.02                   # absolute floor added to the adaptive threshold (mean log flux per bin units)
MIN_SEP_MS = 50.0
MIN_RISE_DB = 6.0
MAX_ATTACK_MS = 35.0
GROUP_MIN_SHARE_DB = -30.0
GROUP_POWER_SHARE = 0.6            # bins holding this share of the candidate's weighted log flux form its group
GROUP_SIGNIF_DB = 40.0             # log flux of a bin is weighted 0..1 by its post level within 40 dB of the loudest
CORE_TOP_BINS = 8                  # dense-texture second chance: strongest new bins examined individually ...
CORE_MIN_BINS = 3                  # ... at least this many must each rise by MIN_RISE_DB + CORE_EXTRA_DB
CORE_EXTRA_DB = 3.0
CORE_MIN_SALIENCE = 1.5            # ... and the flux peak must be >= 1.5 x the adaptive threshold (noise sits ~1.2)
GROUP_DILATE_BINS = 1             # +/- bins added around the group (partials drifting under vibrato)
REFINE_BACK_MS = 30.0              # sample refinement: peak search from frame centre -30 ms ...
REFINE_FWD_MS = 30.0               # ... to +30 ms
REFINE_FRACTION = 0.2              # onset = envelope crossing of pre + 20 % of the (amplitude) rise
REFINE_PEAK_FRACTION = 0.7        # the attack peak is the first local maximum reaching 70 % of the window maximum
REFINE_AGREE_MS = 10.0            # auto refinement: band + spectral estimates agreeing within 10 ms are averaged
REFINE_DISAGREE_CONF = 0.8         # otherwise the spectral-group estimate is kept and confidence x 0.8
REFINE_DIP_MS = 2.0               # dips shorter than this inside an attack are ripple, not the pre-onset level
PRE_WIN_MS = (-60.0, -20.0)
PEAK_SHORT_MS = 40.0
PEAK_LONG_MS = 150.0
WEAK_SALIENCE = 1.25               # flux < 1.25 x threshold ...
WEAK_RISE_DB = 10.0                # ... and rise < 10 dB -> rejected as weak evidence
STILL_RISING_MIN_MS = 80.0
STILL_RISING_DB = 3.0
EDGE_GUARD_MS = 25.0
ENERGY_STEP_SUSTAIN_DB = -1.5      # kind 'energy_step' when the group is within 1.5 dB of its peak 120 ms later
BEAT_SNAP_S = 0.05
BEAT_SR = 22050
BEAT_HOP = 256
DEFAULT_MIN_CONFIDENCE = 0.5

KINDS = ("transient", "percussive", "downbeat", "beat", "energy_step")


@dataclass(frozen=True)
class MusicalEvent:
    sample: int                    # onset sample index in the input signal (input sample rate)
    time_us: int                   # round(sample / sr * 1e6)
    strength_db: float             # rise of the event's spectral group (dB)
    confidence: float              # 0..1
    kind: str                      # transient | percussive | downbeat | beat | energy_step
    acoustic_kind: str             # transient | percussive | energy_step (kind before beat labelling)
    bands: tuple[str, ...]         # bands where the group's energy rose by >= MIN_RISE_DB
    attack_ms: float               # 10->90 % attack time of the group envelope (STFT resolution, ~ +10 ms bias)

    @property
    def time_s(self) -> float:
        return self.time_us / 1e6

    def to_dict(self) -> dict:
        return {"sample": self.sample, "time_us": self.time_us, "strength_db": round(self.strength_db, 2),
                "confidence": round(self.confidence, 4), "kind": self.kind, "acoustic_kind": self.acoustic_kind,
                "bands": list(self.bands), "attack_ms": round(self.attack_ms, 1)}


@dataclass
class EventAnalysis:
    sr: int
    duration_s: float
    events: list[MusicalEvent]
    bpm: float = 0.0
    beats_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    beats_backed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    downbeats_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    beat_confidence: float = 0.0
    downbeats_estimated: bool = True
    rejected: dict = field(default_factory=dict)       # reason -> count (sustained-note rejection diagnostics)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"sr": self.sr, "duration_s": round(self.duration_s, 6), "bpm": round(self.bpm, 3),
                "events": [e.to_dict() for e in self.events],
                "beats_s": [round(float(x), 6) for x in self.beats_s],
                "beats_backed": [bool(x) for x in self.beats_backed],
                "downbeats_s": [round(float(x), 6) for x in self.downbeats_s],
                "beat_confidence": round(self.beat_confidence, 4),
                "downbeats_estimated": self.downbeats_estimated, "rejected": dict(self.rejected),
                "notes": list(self.notes)}


# --------------------------------------------------------------------------------------------- helpers

def _db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-20))


def _band_bins(freqs: np.ndarray, sr: int):
    out = []
    for name, lo, hi in BANDS_HZ:
        hi = min(hi, 0.45 * sr)
        if hi <= lo:
            continue
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        if idx.size:
            out.append((name, lo, hi, idx))
    return out


def _local_mad(x: np.ndarray, size: int, med: np.ndarray) -> np.ndarray:
    return median_filter(np.abs(x - med), size=size, mode="nearest")


@dataclass
class _Spec:
    S: np.ndarray            # power (frames, bins) float32
    flux_b: np.ndarray       # (bands, frames)
    flux: np.ndarray         # (frames,)  summed mean-per-bin flux
    flux_bin: np.ndarray     # (frames, bins) positive log flux
    hop: int
    n_fft: int
    freqs: np.ndarray
    bands: list


def _spectrum(mono: np.ndarray, sr: int) -> _Spec:
    hop = max(1, int(round(HOP_MS / 1000.0 * sr)))
    n_fft = int(2 ** np.round(np.log2(WIN_MS / 1000.0 * sr)))
    X = librosa.stft(mono.astype(np.float32), n_fft=n_fft, hop_length=hop, window="hann", center=True,
                     pad_mode="constant")
    M = np.abs(X).T.astype(np.float32)                      # (frames, bins)
    ref = float(np.percentile(M, 99.9)) + 1e-12
    gamma = 1.0 / (ref * 10 ** (-LOG_RANGE_DB / 20.0))
    L = np.log1p(gamma * M)
    Lref = maximum_filter1d(L, size=3, axis=1, mode="nearest")      # SuperFlux: vibrato suppression
    D = np.zeros_like(L)
    D[FLUX_LAG:] = np.maximum(L[FLUX_LAG:] - Lref[:-FLUX_LAG], 0.0)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bands = _band_bins(freqs, sr)
    flux_b = np.stack([D[:, idx].mean(axis=1) for _, _, _, idx in bands]) if bands else np.zeros((0, len(D)))
    used = np.concatenate([idx for *_, idx in bands]) if bands else np.arange(D.shape[1])
    flux = D[:, used].mean(axis=1)
    return _Spec((M.astype(np.float32) ** 2), flux_b, flux, D, hop, n_fft, freqs, bands)


def _candidates(sp: _Spec, sr: int, min_sep_ms: float) -> tuple[np.ndarray, np.ndarray]:
    f = sp.flux
    fps = sr / sp.hop
    size = max(3, int(round(2 * THR_MEDIAN_S * fps)) | 1)
    med = median_filter(f, size=size, mode="nearest")
    mad = _local_mad(f, size, med)
    thr = med + THR_K_MAD * mad + THR_DELTA
    w = max(1, int(round(min_sep_ms / 1000.0 * fps / 2)))
    loc = maximum_filter1d(f, size=2 * w + 1, mode="nearest")
    k = np.where((f >= loc) & (f > thr) & (f > 0))[0]
    # plateau duplicates: keep the first frame of equal-valued runs
    if k.size:
        keep = np.concatenate([[True], np.diff(k) > 1])
        k = k[keep]
    return k, thr


def _attack(env: np.ndarray, k0: int, pre: float, peak_i: int, fps: float) -> float:
    """10 -> 90 % (power) rise time in ms from the last pre-level frame to peak_i."""
    if peak_i <= k0:
        return 0.0
    pk = float(env[peak_i])
    lo, hi = pre + 0.1 * (pk - pre), pre + 0.9 * (pk - pre)
    # walk back from the peak so earlier unrelated bumps do not matter
    i90 = peak_i
    while i90 - 1 >= k0 and env[i90 - 1] >= hi:
        i90 -= 1
    i10 = i90
    while i10 - 1 >= k0 and env[i10 - 1] >= lo:
        i10 -= 1
    return (i90 - i10) * 1000.0 / fps


def _first_strong_peak(a: np.ndarray, s0: int, p: int) -> int:
    """Earliest local maximum in [s0, p] reaching REFINE_PEAK_FRACTION of a[p]. Beating between a new partial and
    a sustained one splits an attack into near-equal lobes; the onset belongs to the first lobe, not the largest."""
    thr = REFINE_PEAK_FRACTION * a[p]
    idx = np.where(a[s0:p + 1] >= thr)[0]
    if not idx.size:
        return p
    q = s0 + int(idx[0])
    while q < p and a[q + 1] >= a[q]:
        q += 1
    return q


def _refine(mono: np.ndarray, sr: int, center: int, lo_hz: float, hi_hz: float) -> Optional[tuple[int, float]]:
    """Sample-accurate onset near `center`: walk back from the band envelope peak to pre + 20 % of the rise.
    Returns (sample, rise_db) or None when no unambiguous crossing exists (never a window edge)."""
    n = len(mono)
    ms = sr / 1000.0
    a = center - int(120 * ms)
    b = center + int(80 * ms)
    pad_l = max(0, -a)
    seg = mono[max(0, a):min(n, b)]
    if pad_l:
        seg = np.concatenate([np.zeros(pad_l), seg])
    if len(seg) < int(60 * ms):
        return None
    hi_hz = min(hi_hz, 0.45 * sr)
    sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
    yb = sosfiltfilt(sos, seg)
    env = np.abs(hilbert(yb))
    env = uniform_filter1d(env, size=max(1, int(0.5 * ms)), mode="nearest")
    c = center - a
    s0, s1 = c - int(REFINE_BACK_MS * ms), min(len(env), c + int(REFINE_FWD_MS * ms))
    if s0 <= int(40 * ms) or s1 <= s0:
        return None
    p = s0 + int(np.argmax(env[s0:s1]))
    pre = float(np.median(env[max(0, s0 - int(40 * ms)):s0]))
    p = _first_strong_peak(env - pre, s0, p)
    pk = float(env[p])
    if pk <= pre * 10 ** (MIN_RISE_DB / 40.0):          # at least half the dB criterion in the band envelope
        return None
    lvl = pre + REFINE_FRACTION * (pk - pre)
    # onset = end of the last run of >= REFINE_DIP_MS below `lvl` before the peak; shorter dips are envelope ripple
    # (noise, beating partials) inside the attack and do not end the walk back
    q0 = s0 - int(10 * ms)
    below = env[q0:p] < lvl
    if not below.any():
        return None                                     # still above the threshold at the region start: ambiguous
    run_min = max(1, int(REFINE_DIP_MS * ms))
    i = len(below)
    onset = None
    while i > 0:
        while i > 0 and not below[i - 1]:
            i -= 1
        j = i
        while j > 0 and below[j - 1]:
            j -= 1
        if i - j >= run_min or j == 0:
            onset = i
            break
        i = j
    if onset is None or onset == 0:
        return None
    return a + q0 + onset, 20.0 * np.log10(pk / max(pre, 1e-12))


def _refine_spec(mono: np.ndarray, sr: int, center: int, n_fft: int, sel: np.ndarray) -> Optional[int]:
    """Onset from the spectral group: STFT with a 1 ms hop restricted to the group bins; amplitude above the pre
    level A(tc) = sqrt(P(tc) - P_pre). With a symmetric (Hann) window A reaches 50 % of its peak when the window
    centre tc sits on a step onset, independent of window length. None if no clean crossing exists."""
    ms = sr / 1000.0
    h = max(1, int(round(ms)))
    a = center - int(110 * ms) - n_fft // 2
    b = center + int(REFINE_FWD_MS * ms + 10 * ms) + n_fft // 2
    if a < 0 or b > len(mono):
        return None
    seg = mono[a:b].astype(np.float32)
    X = librosa.stft(seg, n_fft=n_fft, hop_length=h, window="hann", center=False)
    P = (np.abs(X[sel]) ** 2).sum(axis=0).astype(np.float64)
    tc = a + n_fft // 2 + np.arange(P.size) * h                 # window-centre sample of each frame
    s0 = int(np.searchsorted(tc, center - REFINE_BACK_MS * ms))
    s1 = int(np.searchsorted(tc, center + REFINE_FWD_MS * ms))
    pr0 = int(np.searchsorted(tc, center - 80 * ms))
    if s0 - pr0 < 5 or s1 <= s0:
        return None
    p_pre = float(np.median(P[pr0:s0]))
    p = s0 + int(np.argmax(P[s0:s1]))
    if P[p] <= p_pre * 10 ** (MIN_RISE_DB / 10.0 / 2):
        return None
    A = np.sqrt(np.maximum(P - p_pre, 0.0))
    p = _first_strong_peak(A, s0, p)
    lvl = 0.5 * A[p]
    j = p
    while j > s0 - 10 and A[j - 1] >= lvl:
        j -= 1
    if j <= s0 - 10:
        return None
    # linear interpolation between frame j-1 (below) and j (at/above) for sub-hop precision
    a0, a1 = A[j - 1], A[j]
    frac = 0.0 if a1 == a0 else float((lvl - a0) / (a1 - a0))
    return int(round(tc[j - 1] + frac * h))


# --------------------------------------------------------------------------------------------- main API

def detect_events(audio, sr: int, *, min_sep_ms: float = MIN_SEP_MS, min_rise_db: float = MIN_RISE_DB,
                  max_attack_ms: float = MAX_ATTACK_MS, min_confidence: float = 0.0, track_beats: bool = True,
                  start_bpm: Optional[float] = None, trace: Optional[list] = None,
                  refine: str = "auto") -> EventAnalysis:
    """Detect musical events in `audio` (1-D, (ch, n) or (n, ch)) at sample rate `sr`. See module docstring.

    `trace`, if a list, receives one dict per flux candidate with its measurements and final status (diagnostics)."""
    mono = to_mono(audio)
    dur = len(mono) / sr if sr else 0.0
    res = EventAnalysis(sr=sr, duration_s=dur, events=[])
    if len(mono) < int(0.2 * sr):
        res.notes.append("too_short")
        return res
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono * mono)))
    if peak <= 10 ** (SILENCE_PEAK_DBFS / 20) or rms <= 10 ** (SILENCE_RMS_DBFS / 20):
        res.notes.append("silent")
        return res

    sp = _spectrum(mono, sr)
    fps = sr / sp.hop
    cand, thr = _candidates(sp, sr, min_sep_ms)
    S = sp.S
    total = S.sum(axis=1) + 1e-20
    nF, nB = S.shape
    f2 = lambda ms: int(round(ms / 1000.0 * fps))                      # noqa: E731
    rej: dict[str, int] = {}
    # power floor: LOG_RANGE_DB under the loud frame level, so a rise out of digital silence is finite
    p_floor = float(np.percentile(total, 99)) * 10 ** (-LOG_RANGE_DB / 10.0)
    first_full = int(np.ceil(sp.n_fft / 2 / sp.hop))      # first frame whose window lies entirely inside the file
    band_env = {nm: uniform_filter1d(S[:, idx].sum(axis=1) + p_floor, size=max(1, f2(10.0)), mode="nearest")
                for nm, _, _, idx in sp.bands}
    cur: dict = {}
    sm = max(1, f2(10.0))
    span = (f2(120.0), f2(200.0))

    def genv(cols, k, floor=None):
        """10 ms-smoothed power envelope of the given bins, computed only around frame k (outside: the floor)."""
        fl = p_floor if floor is None else floor
        lo, hi = max(0, k - span[0]), min(nF, k + span[1])
        e = np.full(nF, fl, dtype=np.float64)
        e[lo:hi] = uniform_filter1d(S[lo:hi][:, cols].sum(axis=1).astype(np.float64) + fl, size=sm,
                                    mode="nearest")
        return e

    def reject(why):
        rej[why] = rej.get(why, 0) + 1
        if trace is not None:
            trace.append(dict(cur, status=why))

    raw = []
    cand_l = cand.tolist()
    for ci, k in enumerate(cand_l):
        cur = {"t_s": k * sp.hop / sr, "flux": float(sp.flux[k]), "thr": float(thr[k])}
        # --- spectral group of the candidate: bins holding GROUP_POWER_SHARE of its log flux, each bin's flux weighted
        # by how audible the bin is (post level within GROUP_SIGNIF_DB of the loudest bin), dilated +/-1 bin
        kk =np.arange(max(FLUX_LAG, k), min(nF, k + 3))
        if not kk.size:
            reject("file_edge_no_pre_context"); continue
        post_db = _db(S[kk].max(axis=0))
        signif = np.clip((post_db - (post_db.max() - GROUP_SIGNIF_DB)) / GROUP_SIGNIF_DB, 0.0, 1.0)
        d = sp.flux_bin[kk].sum(axis=0) * signif
        if d.max() <= 0:
            reject("no_flux"); continue
        order = np.argsort(d)[::-1]
        cs = np.cumsum(d[order])
        nsel = int(np.searchsorted(cs, GROUP_POWER_SHARE * cs[-1])) + 1
        sel = np.zeros(nB, dtype=bool)
        sel[order[:max(nsel, 1)]] = True
        sel = maximum_filter1d(sel.astype(np.uint8), size=2 * GROUP_DILATE_BINS + 1) > 0
        env = genv(sel, k)
        a0, a1 = max(first_full, k + f2(PRE_WIN_MS[0])), k + f2(PRE_WIN_MS[1])
        if a1 - a0 < 2:
            reject("file_edge_no_pre_context"); continue      # no in-file audio before it: a cut, not an attack
        pre = float(np.mean(env[a0:a1]))
        e_short = min(nF, k + f2(PEAK_SHORT_MS) + 1)
        # the 'still rising' look-ahead stops before the next flux candidate (a new attack is not a slow attack)
        # but never shorter than STILL_RISING_MIN_MS: a slow fade-in spawns a train of weak flux candidates that
        # would otherwise cut each other's look-ahead to nothing (found on the 44.1 kHz crossfade fixture)
        nxt = cand_l[ci + 1] - f2(10.0) if ci + 1 < len(cand_l) else nF
        e_long = min(nF, max(e_short, k + f2(STILL_RISING_MIN_MS) + 1, min(k + f2(PEAK_LONG_MS) + 1, nxt)))
        ps = k - f2(10.0) + int(np.argmax(env[max(0, k - f2(10.0)):e_short]))
        pl = k - f2(10.0) + int(np.argmax(env[max(0, k - f2(10.0)):e_long]))
        rise = float(_db(env[ps]) - _db(pre))
        cur.update(rise_db=rise, group_bins=int(sel.sum()))
        if rise < min_rise_db:
            # dense texture: the summed group is dominated by partials of louder notes that are still ringing in
            # colliding bins. Second chance on the CORE bins (strongest new bins, undilated) that individually rise
            # >= min_rise_db: at least CORE_MIN_BINS of them must (one bin is never enough: noise / beating).
            if sp.flux[k] < CORE_MIN_SALIENCE * thr[k]:
                reject("rise_too_small"); continue
            core = [int(b) for b in order[:CORE_TOP_BINS] if d[b] >= 0.25 * d[order[0]]]
            ok = []
            for b in core:
                eb = genv([b], k, floor=p_floor / nB)
                rb = float(_db(eb[max(0, k - f2(10.0)):e_short].max()) - _db(np.mean(eb[a0:a1])))
                if rb >= min_rise_db + CORE_EXTRA_DB:
                    ok.append(b)
            if len(ok) < CORE_MIN_BINS:
                reject("rise_too_small"); continue
            sel = np.zeros(nB, dtype=bool)
            sel[ok] = True
            env = genv(sel, k)
            pre = float(np.mean(env[a0:a1]))
            ps = k - f2(10.0) + int(np.argmax(env[max(0, k - f2(10.0)):e_short]))
            pl = k - f2(10.0) + int(np.argmax(env[max(0, k - f2(10.0)):e_long]))
            rise = float(_db(env[ps]) - _db(pre))
            cur.update(rise_db=rise, group_bins=int(sel.sum()), core=True)
            if rise < min_rise_db:
                reject("rise_too_small"); continue
        # weak evidence on both axes (flux barely over the adaptive threshold AND a modest rise) is what stationary
        # noise produces by chance (pink noise at 24 kHz: salience 1.15-1.17, rise 8.4-9.4 dB)
        if sp.flux[k] < WEAK_SALIENCE * thr[k] and rise < WEAK_RISE_DB:
            reject("weak_evidence"); continue
        # sustained-note rejection: the group keeps rising after the short window -> slow attack / swell / tremolo
        if _db(env[pl]) - _db(env[ps]) > STILL_RISING_DB:
            reject("slow_attack_still_rising"); continue
        att = _attack(env, max(0, a1), pre, ps, fps)
        cur.update(attack_ms=att, still_rising_db=float(_db(env[pl]) - _db(env[ps])))
        if att > max_attack_ms:
            reject("slow_attack"); continue
        share = float(_db(env[ps]) - _db(total[ps]))
        if share < GROUP_MIN_SHARE_DB:
            reject("inaudible_group"); continue
        # --- per-band rise of the group (which bands took part)
        band_rise = []
        for name, lo, hi, idx in sp.bands:
            m = np.zeros(nB, dtype=bool); m[idx] = True; m &= sel
            if not m.any():
                band_rise.append((name, lo, hi, -99.0, 0.0)); continue
            eb = genv(m, k)
            r = float(_db(eb[max(0, k - f2(10.0)):e_short].max()) - _db(np.mean(eb[a0:a1])))
            band_rise.append((name, lo, hi, r, float(eb[ps])))
        up = [b for b in band_rise if b[3] >= min_rise_db]
        if not up:
            reject("no_band_rise"); continue
        # refine in the group band whose WHOLE-band energy rises most (the time-domain band envelope sees all of
        # the band, including other sounding notes); ties -> higher band (better time resolution)
        def band_wide(b):
            eb = band_env[b[0]]
            return float(_db(eb[max(0, k - f2(10.0)):e_short].max()) - _db(np.mean(eb[a0:a1])))
        best = max(up, key=lambda b: (round(band_wide(b), 0), b[1]))
        center = int(round(k * sp.hop))
        s_spec = _refine_spec(mono, sr, center, sp.n_fft, sel) if refine in ("spec", "auto") else None
        r_band = _refine(mono, sr, center, max(best[1], 20.0), best[2]) if refine in ("band", "auto") else None
        s_band = None if r_band is None else r_band[0]
        timing_penalty = 1.0
        if s_spec is not None and s_band is not None:
            if abs(s_spec - s_band) <= REFINE_AGREE_MS / 1000.0 * sr:
                smp = int(round(0.5 * (s_spec + s_band)))
            else:
                # disagreement: the spectral-group estimate is kept (it ignores other notes in the band; measured on
                # all fixtures x 3 sample rates it was within 20 ms in 26/28 disagreements vs 20/28 for the band
                # estimate) and the timing is flagged as less certain
                smp = s_spec
                timing_penalty = REFINE_DISAGREE_CONF
        else:
            smp = s_spec if s_spec is not None else s_band
        cur.update(t_spec=None if s_spec is None else s_spec / sr, t_band=None if s_band is None else s_band / sr)
        if smp is None:
            reject("no_sample_onset"); continue
        if smp < EDGE_GUARD_MS / 1000 * sr or smp > len(mono) - EDGE_GUARD_MS / 1000 * sr:
            reject("file_edge"); continue
        # --- descriptors
        tail = env[min(nF - 1, ps + f2(120.0))]
        sustain = float(_db(tail) - _db(env[ps]))         # ~0 dB -> level stays (step); << 0 -> decaying hit
        hf = sum(b[4] for b in band_rise if b[0] in ("high", "air"))
        allb = sum(b[4] for b in band_rise) + 1e-20
        grp = S[ps, sel] + 1e-20
        flat = float(np.exp(np.mean(np.log(grp))) / np.mean(grp))   # spectral flatness of the group
        if (flat > 0.3 and len(up) >= 2) or (hf / allb > 0.5 and flat > 0.15) or len(up) >= 4:
            ak = "percussive"
        elif sustain > ENERGY_STEP_SUSTAIN_DB:
            ak = "energy_step"                            # level stays up 120 ms later: a step, not a decaying hit
        else:
            ak = "transient"
        sal = float(sp.flux[k] / max(thr[k], 1e-9))
        c_rise = np.clip((rise - min_rise_db) / 18.0, 0, 1)
        c_att = np.clip(1.0 - max(att - 10.0, 0.0) / max(max_attack_ms - 10.0, 1e-9), 0, 1)
        c_sal = np.clip((sal - 1.0) / 3.0, 0, 1)
        c_band = min(len(up), 3) / 3.0
        conf = float(np.clip(0.35 * c_rise + 0.25 * c_att + 0.25 * c_sal + 0.15 * c_band, 0, 1)) * timing_penalty
        raw.append(dict(sample=int(smp), rise=rise, conf=conf, ak=ak,
                        bands=tuple(b[0] for b in up), att=att))
        if trace is not None:
            trace.append(dict(cur, status="accepted", sample=int(smp), confidence=conf, kind=ak))

    # --- minimum separation: most confident first, deterministic tie-break by time
    sep = int(round(min_sep_ms / 1000.0 * sr))
    kept: list[dict] = []
    for e in sorted(raw, key=lambda e: (-e["conf"], -e["rise"], e["sample"])):
        if all(abs(e["sample"] - q["sample"]) >= sep for q in kept):
            kept.append(e)
        else:
            rej["min_separation"] = rej.get("min_separation", 0) + 1
    kept.sort(key=lambda e: e["sample"])

    # --- beats / downbeats
    beat_kind: dict[int, str] = {}
    if track_beats and len(kept) >= 4 and dur >= 3.0:
        try:
            # librosa's tracker is tuned for its own onset envelope at 22.05 kHz / 256 hop (on the 200 fps flux it
            # locked to 2/3 or 2x the tempo on the 120 / 100 bpm fixtures); beats only, events stay ours
            ya = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=BEAT_SR) if sr != BEAT_SR \
                else mono.astype(np.float32)
            oenv = librosa.onset.onset_strength(y=ya, sr=BEAT_SR, hop_length=BEAT_HOP)
            tempo, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=BEAT_SR, hop_length=BEAT_HOP,
                                                start_bpm=float(start_bpm or 120.0), trim=False)
            beats = librosa.frames_to_time(bf, sr=BEAT_SR, hop_length=BEAT_HOP)
        except Exception as exc:                   # pragma: no cover - librosa internal failure is reported
            beats = np.zeros(0)
            res.notes.append(f"beat_track_failed:{type(exc).__name__}")
        ev_t = np.asarray([e["sample"] / sr for e in kept])
        if len(beats) >= 4:
            backed = np.zeros(len(beats), dtype=bool)
            near = np.full(len(beats), -1)
            for i, b in enumerate(beats):
                j = int(np.argmin(np.abs(ev_t - b)))
                if abs(ev_t[j] - b) <= BEAT_SNAP_S:
                    backed[i] = True
                    near[i] = j
            ibi = np.diff(beats)
            reg = max(0.0, 1.0 - float(np.std(ibi) / max(np.mean(ibi), 1e-9)) * 4.0)
            res.bpm = 60.0 / float(np.median(ibi))
            res.beats_s = np.round(beats, 6)
            res.beats_backed = backed
            res.beat_confidence = float(np.clip(reg * backed.mean(), 0, 1))
            # downbeat ESTIMATE: 4/4 phase whose beats carry the most low-band event energy
            low_w = []
            for p in range(4):
                s = 0.0
                for i in range(p, len(beats), 4):
                    if near[i] >= 0:
                        e = kept[near[i]]
                        s += e["rise"] * (1.5 if ("sub" in e["bands"] or "low" in e["bands"]) else 1.0)
                low_w.append(s)
            ph = int(np.argmax(low_w))
            res.downbeats_s = res.beats_s[ph::4]
            if res.beat_confidence >= 0.3:
                for i in range(len(beats)):
                    if near[i] >= 0:
                        beat_kind[int(near[i])] = "downbeat" if (i - ph) % 4 == 0 else "beat"
            else:
                res.notes.append("beat_confidence_low_beats_not_labelled")
    events = []
    for j, e in enumerate(kept):
        conf = e["conf"]
        kind = beat_kind.get(j, e["ak"])
        if j in beat_kind:
            conf = min(1.0, conf + 0.05)
        if conf < min_confidence:
            rej["below_min_confidence"] = rej.get("below_min_confidence", 0) + 1
            continue
        events.append(MusicalEvent(sample=e["sample"], time_us=int(round(e["sample"] / sr * 1e6)),
                                   strength_db=float(e["rise"]), confidence=float(conf), kind=kind,
                                   acoustic_kind=e["ak"], bands=e["bands"], attack_ms=float(e["att"])))
    res.events = events
    res.rejected = rej
    return res


def nearest_event(events: Sequence[MusicalEvent] | EventAnalysis, t_s: float, window_ms: float, *,
                  min_confidence: float = DEFAULT_MIN_CONFIDENCE, kinds: Optional[Sequence[str]] = None
                  ) -> Optional[MusicalEvent]:
    """The confident event closest to t_s with |event - t_s| <= window_ms, or None. Never clamps to the window."""
    evs = events.events if isinstance(events, EventAnalysis) else events
    best, bd = None, None
    lim = window_ms / 1000.0 + 1e-9
    for e in evs:
        if e.confidence < min_confidence or (kinds is not None and e.kind not in kinds
                                             and e.acoustic_kind not in kinds):
            continue
        d = abs(e.time_s - t_s)
        if d <= lim and (bd is None or d < bd or (d == bd and e.confidence > best.confidence)):
            best, bd = e, d
    return best


def match_events(det_s: Sequence[float], truth_s: Sequence[float], tol_ms: float = 20.0) -> dict:
    """One-to-one matching (closest pairs first) of detected vs true onset times. Returns P/R/F1 + timing errors."""
    det = np.asarray(sorted(det_s), dtype=np.float64)
    tru = np.asarray(sorted(truth_s), dtype=np.float64)
    tol = tol_ms / 1000.0
    pairs = []
    for i, d in enumerate(det):
        for j in np.where(np.abs(tru - d) <= tol)[0]:
            pairs.append((abs(tru[j] - d), i, int(j)))
    pairs.sort()
    ud, ut, errs = set(), set(), []
    for dist, i, j in pairs:
        if i in ud or j in ut:
            continue
        ud.add(i); ut.add(j); errs.append((det[i] - tru[j]) * 1000.0)
    tp = len(errs)
    fp = len(det) - tp
    fn = len(tru) - tp
    p = tp / len(det) if len(det) else (1.0 if not len(tru) else 0.0)
    r = tp / len(tru) if len(tru) else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    a = np.abs(np.asarray(errs)) if errs else np.zeros(0)
    return {"n_det": int(len(det)), "n_true": int(len(tru)), "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": f1,
            "err_mean_ms": float(np.mean(errs)) if errs else None,
            "abs_err_mean_ms": float(a.mean()) if a.size else None,
            "abs_err_p95_ms": float(np.percentile(a, 95)) if a.size else None,
            "abs_err_max_ms": float(a.max()) if a.size else None}
