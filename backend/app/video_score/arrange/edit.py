"""Bar / phrase splice editing of generated takes (WP-18). CPU only, deterministic, sample-accurate.

What it does
------------
1. GRID. `measure_grid` measures a take's beat / downbeat grid with `sync.events.detect_events` (librosa beat tracker on
   librosa's onset envelope). Tracker times sit systematically late (measured median -16..-28 ms on real songs), so
   the median tracker->event offset is applied to every beat, then each beat is snapped to a detector event within
   +/-20 ms when one exists (else it keeps the corrected tracker time, quantised to 11.6 ms; `beat_snapped` says
   which). `expected_bpm` is compared, never used as a tracking prior. Downbeats are the detector's 4/4 ESTIMATE (flag
   `downbeats_estimated`, `meter_assumed_4_4`). Grid confidence = the detector's beat confidence (IOI regularity x
   fraction of beats backed by an acoustic event). An edit is REFUSED with a typed reason when the grid is not usable
   (`GRID_CONFIDENCE_TOO_LOW` below GRID_MIN_CONFIDENCE, `GRID_NOT_FOUND`, `GRID_TOO_SHORT`, `TEMPO_AMBIGUOUS` when an
   expected tempo is given and the measured one is ~1.5x / ~2/3 of it, or ~2x / ~0.5x of it and the octave fold below
   cannot decide, `METER_UNSUPPORTED` when the
   requested meter is not 4/4, `GRID_IRREGULAR_AT_SPLICE` when the beats around a
   splice point deviate > 5 % from their local median). `declared_grid` builds a grid from a KNOWN tempo (e.g. the
   generation request) anchored on a measured event; it is labelled `source="declared"`, reports its measured support
   and is only accepted by the edit operations with `allow_declared=True`.
   OCTAVE FOLD (WP-25B package 4, B027 RC4): when the expected tempo is given and measured / expected is within
   TEMPO_MATCH_TOL of 2 (tracker locked to the 8th-note level) or of 0.5 (half time), the grid is FOLDED instead of
   refused: x2 keeps every other beat, choosing the parity whose beats carry the larger detector event weight (same
   weight as the detector's downbeat estimate: rise dB, x1.5 with sub / low bands) and only when a two-sided sign test
   over the beat pairs gives p < FOLD_PARITY_ALPHA (conventional 0.05, not tuned); x0.5 inserts the midpoints. The
   downbeat phase is re-estimated on the folded beats with the expected beats per bar (same weight). Typed result:
   `tempo_octave_folded=True`, `fold_factor`, flag `tempo_octave_folded`, the numbers in detail["octave_fold"].
   Confidence is re-measured on the folded beats (IOI regularity x fraction backed by an event, as the detector).
   Still refused (TEMPO_AMBIGUOUS): drift after folding outside TEMPO_MATCH_TOL (then it is not an octave case at all),
   an undecidable parity (sign test p >= alpha), or ~1.5x / ~2/3. A folded grid whose downbeat phase is not the same
   when estimated on the first and on the second half of its beats (split-half consistency; measured on the saved
   wp24prec060 cue-002 arranged take: phase weights within 0.8 %, downbeats 0 % consistent with the source take) is
   also refused for EDITING (TEMPO_AMBIGUOUS, detail refusal "downbeat_phase_undecidable") but keeps its folded beats
   (`tempo_octave_folded=True`, `downbeats_unreliable` flag) so a beat-level use (repaint metric-position triage) can
   read them; the downbeats are never used for a splice. Every edit is a list of source ranges [a, b) laid end to end; ranges start and end on grid downbeats. Where
   two consecutive ranges are not contiguous in the source there is a SEAM at output sample P (= the output downbeat):
   - phase search: the incoming range start s is moved by lag d in [-5, +5] ms maximising the normalised
     cross-correlation of the 30 ms window centred on the outgoing side's natural continuation (source sample e) with
     the 30 ms window centred on s + d. A peak below PHASE_MIN_CORR keeps d = 0 (no evidence, logged).
   - crossfade of F samples (default 40 ms, 0..80 ms) that ENDS 2 ms before P, so the incoming downbeat transient is
     played from its own audio at unity gain. Fade law from the Pearson correlation c of the two overlapping signals:
     c >= 0.5 -> amplitude-complementary (cos^2 / sin^2, gains sum to 1), else equal-power (cos / sin).
3. CONTINUITY CHECKS after every edit, at every seam (numbers in THRESHOLDS; "natural" = the same measurement taken on
   the unedited take at the two splice downbeats e and s, so an edit is never required to be smoother than the music
   itself already is at those downbeats, and is never allowed to be worse than the worse of them plus a margin):
   - seam_step_ratio: max |x[n+1]-x[n]| over the fade (+1 sample each side) / the same maximum in the two unfaded
     source signals over the same span. <= 2.0 (a click / hard discontinuity scores >> 2).
   - fade_level_db: RMS over the fade vs sqrt(mean of the two source powers). |.| <= 3 dB (comb cancellation / bump).
   - spectral_jump_db: mean |dB difference| of 24 log-spaced band powers (Welch), 250 ms before the fade vs 250 ms from
     the downbeat. <= max(3 dB, natural + 2 dB).
   - loudness_jump_lu: |K-weighted (BS.1770 parameters, RBJ biquads, relative only) 400 ms loudness after - before|.
     <= max(1.5 LU, natural + 1.0 LU).
   - chroma_similarity: cosine of the median CQT chroma over min(4 bars, 6 s) (>= 1 s) before / after (key /
     harmony context; the median ignores percussive frames).
     >= min(0.6, natural - 0.1).
   - tempo_drift: |T_after / T_before - 1|, T = least-squares beat period over up to 8 grid beats on each side of the
     splice in the source (averages out tracker quantisation).
     <= 2 %. Not measurable on a declared grid (constant by construction; reported None).
   - grid_ioi_change: edit-induced change of the beat interval starting at the seam (= |phase lag| / local beat
     period; the interval ending at the seam is the outgoing side's own and unchanged). <= 2 %.
   - phase_jump_ms: detector events re-measured on the OUTPUT within 4 beats of the seam, offset from the pre-seam grid
     extrapolated through the seam; median offset after - median before. |.| <= 10 ms; None when fewer than one
     matched event on either side (reported `not_measured`, not a pass claim).
   - clipping: output peak > 1.0 (full scale) when the input peak was <= 1.0.
   A failing edit is REJECTED (`EditResult.ok == False`, `audio is None`, reason `CONTINUITY_REJECTED`, failing check
   names in `failed_checks`, all metrics in the log). It is never silently kept.
4. OUTPUT. Edited audio (channels, samples) float32, an edit log (sample positions, lags, fade laws, correlations,
   metrics, thresholds, sha256) and an `EditMap` (old sample -> new sample(s)) so hits can be re-targeted; a source
   sample removed by the edit maps to [] (never clamped). `out_len` forces an exact output length: trim the end with a
   20 ms cosine fade-out or pad with digital silence (logged as `length.policy`).

Nothing here judges musical quality; whether an accepted edit sounds natural needs listening review.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import librosa
import numpy as np
from scipy.signal import lfilter, welch

from ..sync import as_channels
from ..sync.crossfade import MAX_DISCONTINUITY_RATIO, discontinuity_ratio
from ..sync.events import EventAnalysis, detect_events

# --------------------------------------------------------------------------------------------- configuration
GRID_MIN_CONFIDENCE = 0.5          # detector beat confidence below this -> GRID_CONFIDENCE_TOO_LOW
GRID_MIN_BEATS = 8
TRACKER_OFFSET_SEARCH_MS = 60.0    # tracker -> event offset estimated from beats with an event within this distance
BEAT_EVENT_SNAP_MS = 20.0          # an (offset-corrected) beat is moved onto a detector event (conf >= 0.3) this close
BEAT_EVENT_MIN_CONF = 0.3
IBI_FIT_BEATS = 8                  # local beat period = least-squares slope over up to 8 beats on one side
LOCAL_IOI_TOL = 0.05               # beats around a splice point within +/-5 % of their local median IOI
TEMPO_MATCH_TOL = 0.08             # expected vs measured tempo: within 8 % = match; ~2x / ~0.5x = octave fold
FOLD_PARITY_ALPHA = 0.05           # octave fold x2: beat parity accepted only when the sign test gives p < this
DECLARED_SUPPORT_TOL_MS = 30.0
DECLARED_SUPPORT_MIN_CONF = 0.5

PHASE_SEARCH_MS = 5.0
PHASE_WIN_MS = 30.0
PHASE_MIN_CORR = 0.3
FADE_DEFAULT_MS = 40.0
FADE_MAX_MS = 80.0
FADE_GUARD_MS = 2.0                # the fade ends this long before the output downbeat
FADE_LAW_CORR = 0.5                # corr >= 0.5 -> amplitude-complementary, else equal-power
START_FADE_MS = 5.0                # anti-click fade-in after a start trim
TAIL_FADE_MS = 20.0                # fade-out when out_len trims the end

LOUD_WIN_MS = 400.0
SPEC_WIN_MS = 250.0
SPEC_BANDS = 24
SPEC_FLOOR_DB = 60.0
CHROMA_BARS = 4
CHROMA_MAX_S = 6.0
CHROMA_MIN_S = 1.0
PHASE_MATCH_MS = 30.0
PHASE_EVENT_MIN_CONF = 0.5

THRESHOLDS = {
    "seam_step_ratio_max": MAX_DISCONTINUITY_RATIO,     # 2.0, same number as sync/crossfade.py
    "fade_level_abs_db_max": 3.0,
    "spectral_jump_abs_db": 3.0, "spectral_jump_margin_db": 2.0,
    "loudness_jump_abs_lu": 1.5, "loudness_jump_margin_lu": 1.0,
    "chroma_min_similarity": 0.6, "chroma_margin": 0.1,
    "tempo_drift_max": 0.02,
    "grid_ioi_change_max": 0.02,
    "phase_jump_max_ms": 10.0,
}

# typed reasons
GRID_CONFIDENCE_TOO_LOW = "GRID_CONFIDENCE_TOO_LOW"
GRID_NOT_FOUND = "GRID_NOT_FOUND"
GRID_TOO_SHORT = "GRID_TOO_SHORT"
TEMPO_AMBIGUOUS = "TEMPO_AMBIGUOUS"
GRID_IRREGULAR_AT_SPLICE = "GRID_IRREGULAR_AT_SPLICE"
DECLARED_GRID_NOT_ALLOWED = "DECLARED_GRID_NOT_ALLOWED"
SILENT_TAKE = "SILENT_TAKE"
BAR_OUT_OF_RANGE = "BAR_OUT_OF_RANGE"
INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
INVALID_ARGUMENT = "INVALID_ARGUMENT"
CONTINUITY_REJECTED = "CONTINUITY_REJECTED"
METER_UNSUPPORTED = "METER_UNSUPPORTED"
REASONS = (GRID_CONFIDENCE_TOO_LOW, GRID_NOT_FOUND, GRID_TOO_SHORT, TEMPO_AMBIGUOUS, METER_UNSUPPORTED,
           GRID_IRREGULAR_AT_SPLICE,
           DECLARED_GRID_NOT_ALLOWED, SILENT_TAKE, BAR_OUT_OF_RANGE, INSUFFICIENT_CONTEXT, TARGET_UNREACHABLE,
           INVALID_ARGUMENT, CONTINUITY_REJECTED)
# continuity check names (used in failed_checks)
CHECKS = ("seam_click", "fade_level", "spectral_jump", "loudness_jump", "chroma_break", "tempo_drift",
          "grid_ioi_change", "phase_jump", "clipping")


# --------------------------------------------------------------------------------------------- data types
@dataclass
class TakeGrid:
    sr: int
    n_samples: int
    beat_samples: np.ndarray                 # int64, ascending
    downbeat_samples: np.ndarray             # int64, subset of beats; bar i = [downbeat[i], downbeat[i+1])
    beats_per_bar: int
    bpm: float
    confidence: float                        # measured: detector beat confidence; declared: beat support fraction
    source: str                              # measured | declared | mapped
    beat_snapped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    ioi_cv: float = 0.0
    flags: list = field(default_factory=list)
    refusal: Optional[str] = None
    detail: dict = field(default_factory=dict)
    tempo_octave_folded: bool = False        # WP-25B: grid folded from the tracker's 2x / 0.5x tempo octave
    fold_factor: Optional[float] = None      # tempo factor applied to the tracker grid (0.5 = every other beat kept)

    @property
    def n_bars(self) -> int:
        return max(0, len(self.downbeat_samples) - 1)

    @property
    def editable(self) -> bool:
        return self.refusal is None

    def bar_range(self, i: int) -> tuple[int, int]:
        return int(self.downbeat_samples[i]), int(self.downbeat_samples[i + 1])

    def to_dict(self) -> dict:
        return {"sr": self.sr, "n_samples": self.n_samples, "source": self.source, "bpm": round(self.bpm, 3),
                "confidence": round(float(self.confidence), 4), "beats_per_bar": self.beats_per_bar,
                "n_beats": int(len(self.beat_samples)), "n_bars": self.n_bars, "ioi_cv": round(self.ioi_cv, 5),
                "beats_snapped": int(np.sum(self.beat_snapped)), "flags": list(self.flags),
                "refusal": self.refusal, "editable": self.editable,
                "tempo_octave_folded": self.tempo_octave_folded, "fold_factor": self.fold_factor,
                "downbeat_samples": [int(v) for v in self.downbeat_samples], "detail": dict(self.detail)}


@dataclass
class EditMap:
    """Piecewise map from source samples to output samples. Entries (src_a, src_b, dst_a, kind) with kind 'unity'
    (played at full gain), 'fade_out' or 'fade_in' (audible inside a crossfade)."""
    entries: list
    n_out: int

    def map_sample(self, old: int, include_fades: bool = False) -> list[int]:
        out = []
        for a, b, d, kind in self.entries:
            if (kind == "unity" or include_fades) and a <= old < b:
                v = d + (old - a)
                if 0 <= v < self.n_out:
                    out.append(int(v))
        return sorted(set(out))

    def map_time(self, old_s: float, sr: int, include_fades: bool = False) -> list[float]:
        return [v / sr for v in self.map_sample(int(round(old_s * sr)), include_fades)]

    def source_of(self, new: int) -> Optional[int]:
        """Source sample played at unity at output sample `new` (None inside a crossfade or padding)."""
        for a, b, d, kind in self.entries:
            if kind == "unity" and d <= new < d + (b - a):
                return int(a + (new - d))
        return None

    def compose(self, after: "EditMap") -> "EditMap":
        """self (take -> A) followed by `after` (A -> B) = take -> B (unity entries; fades kept where both agree)."""
        ent = []
        for a, b, d, kind in self.entries:
            for a2, b2, d2, kind2 in after.entries:
                lo, hi = max(d, a2), min(d + (b - a), b2)
                if hi > lo:
                    k = kind if kind2 == "unity" else (kind2 if kind == "unity" else "fade_out")
                    ent.append((a + (lo - d), a + (hi - d), d2 + (lo - a2), k))
        return EditMap(sorted(ent, key=lambda e: (e[2], e[0])), after.n_out)

    def to_dict(self) -> dict:
        return {"n_out": self.n_out, "entries": [{"src_start": int(a), "src_end": int(b), "dst_start": int(d),
                                                  "kind": k} for a, b, d, k in self.entries]}


@dataclass
class EditResult:
    ok: bool
    op: str
    audio: Optional[np.ndarray]              # (channels, samples) float32; None when rejected / refused
    sr: int
    reason: Optional[str] = None
    failed_checks: list = field(default_factory=list)
    log: dict = field(default_factory=dict)
    mapping: Optional[EditMap] = None
    grid: Optional[TakeGrid] = None           # grid on the output timeline (source='mapped')

    def to_dict(self) -> dict:
        return {"ok": self.ok, "op": self.op, "reason": self.reason, "failed_checks": list(self.failed_checks),
                "log": self.log, "mapping": None if self.mapping is None else self.mapping.to_dict()}


class EditRejected(RuntimeError):
    def __init__(self, result: EditResult):
        super().__init__(f"{result.op}: {result.reason} {result.failed_checks}")
        self.result = result


def raise_if_rejected(res: EditResult) -> EditResult:
    if not res.ok:
        raise EditRejected(res)
    return res


# --------------------------------------------------------------------------------------------- helpers
def _sha(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()


def _ms(ms: float, sr: int) -> int:
    return int(round(ms / 1000.0 * sr))


def _f(v, nd=4):
    return None if v is None else round(float(v), nd)


# --------------------------------------------------------------------------------------------- grid
def measure_grid(take, sr: int, *, expected_bpm: Optional[float] = None,
                 expected_beats_per_bar: Optional[int] = None,
                 analysis: Optional[EventAnalysis] = None) -> TakeGrid:
    """Measure the beat / downbeat grid of `take` ((ch, n), (n, ch) or 1-D). Always returns a TakeGrid; check
    `.editable` / `.refusal` (typed) before editing.

    `expected_bpm` (e.g. the generation request) is only COMPARED with the measured tempo, never used as the tracker
    prior: a prior pulls librosa's tracker into the requested octave (measured: 60 bpm prior on the 120 bpm FIXTURE
    gave a 59 bpm grid of every other beat) and would hide exactly the ambiguity that must be refused.
    `expected_beats_per_bar` (the requested meter): the detector's downbeats are a 4/4-only estimate, so any other
    requested meter is refused with METER_UNSUPPORTED instead of cutting 4-beat "bars" out of a 3/4 or 6/8 take."""
    x = as_channels(take)
    n = x.shape[1]
    ea = analysis if analysis is not None else detect_events(x, sr)
    flags = ["downbeats_estimated", "meter_assumed_4_4"]
    empty = np.zeros(0, dtype=np.int64)
    g = TakeGrid(sr=sr, n_samples=n, beat_samples=empty, downbeat_samples=empty, beats_per_bar=4,
                 bpm=float(ea.bpm), confidence=float(ea.beat_confidence), source="measured", flags=flags,
                 detail={"detector_notes": list(ea.notes), "n_events": len(ea.events)})
    if "silent" in ea.notes:
        g.refusal = SILENT_TAKE
        return g
    beats_s = np.asarray(ea.beats_s, dtype=np.float64)
    if len(beats_s) < GRID_MIN_BEATS:
        g.refusal = GRID_NOT_FOUND if len(beats_s) == 0 else GRID_TOO_SHORT
        return g
    ev = [e for e in ea.events if e.confidence >= BEAT_EVENT_MIN_CONF]
    ev_s = np.asarray([e.sample for e in ev], dtype=np.int64)
    snap = _ms(BEAT_EVENT_SNAP_MS, sr)
    # librosa's beat times sit systematically late vs refined onsets (median -16..-28 ms on 5 real songs): estimate
    # that offset from beats with an event within +/-60 ms, correct ALL tracker beats by it, then snap
    off = 0
    if ev_s.size:
        d = np.asarray([int(ev_s[np.argmin(np.abs(ev_s - int(round(t * sr))))]) - int(round(t * sr))
                        for t in beats_s])
        near = d[np.abs(d) <= _ms(TRACKER_OFFSET_SEARCH_MS, sr)]
        if near.size >= max(4, len(beats_s) // 4):
            off = int(np.median(near))
    g.detail["tracker_offset_ms"] = round(off / sr * 1000.0, 3)
    beats, snapped = [], []
    for t in beats_s:
        b = int(round(t * sr)) + off
        if ev_s.size:
            j = int(np.argmin(np.abs(ev_s - b)))
            if abs(int(ev_s[j]) - b) <= snap:
                b = int(ev_s[j]); snapped.append(True)
            else:
                snapped.append(False)
        else:
            snapped.append(False)
        beats.append(b)
    beats = np.asarray(beats, dtype=np.int64)
    snapped = np.asarray(snapped, dtype=bool)
    keep = np.concatenate([[True], np.diff(beats) > 0])          # snapping can merge two beats onto one event
    beats, snapped = beats[keep], snapped[keep]
    # downbeat phase from the detector's estimate (downbeats_s = beats_s[ph::4])
    ph = 0
    if len(ea.downbeats_s):
        ph = int(np.argmin(np.abs(beats_s - float(ea.downbeats_s[0])))) % 4
    idx_keep = np.flatnonzero(keep)
    db = beats[[i for i, orig in enumerate(idx_keep) if (orig - ph) % 4 == 0]]
    ioi = np.diff(beats).astype(np.float64)
    g.beat_samples, g.downbeat_samples, g.beat_snapped = beats, np.asarray(db, dtype=np.int64), snapped
    g.ioi_cv = float(np.std(ioi) / max(np.mean(ioi), 1e-9))
    g.detail.update(beats_backed_fraction=round(float(np.mean(ea.beats_backed)) if len(ea.beats_backed) else 0.0, 4),
                    downbeat_phase=ph)
    if expected_bpm:
        r = g.bpm / float(expected_bpm)
        g.detail["expected_bpm"] = float(expected_bpm)
        if abs(r - 1.0) <= TEMPO_MATCH_TOL:
            pass
        elif abs(r / 2.0 - 1.0) <= TEMPO_MATCH_TOL or abs(r * 2.0 - 1.0) <= TEMPO_MATCH_TOL:
            _fold_octave(g, ev, 0.5 if r > 1.0 else 2.0, float(expected_bpm),
                         int(expected_beats_per_bar or 4))
        elif abs(r - 1.5) <= 1.5 * TEMPO_MATCH_TOL or abs(r - 2 / 3) <= TEMPO_MATCH_TOL:
            g.flags.append("tempo_octave_suspect")
            g.refusal = TEMPO_AMBIGUOUS
        else:
            g.flags.append("tempo_mismatch")
    if expected_beats_per_bar is not None:
        g.detail["expected_beats_per_bar"] = int(expected_beats_per_bar)
        if int(expected_beats_per_bar) != 4 and g.refusal is None:
            g.flags.append("requested_meter_not_4_4")
            g.refusal = METER_UNSUPPORTED
    if g.refusal is None and g.confidence < GRID_MIN_CONFIDENCE:
        g.refusal = GRID_CONFIDENCE_TOO_LOW
    if g.refusal is None and g.n_bars < 2:
        g.refusal = GRID_TOO_SHORT
    return g


def _beat_weights(beats: np.ndarray, ev: list, sr: int) -> np.ndarray:
    """Detector event weight at each beat: rise dB of the nearest event (confidence >= BEAT_EVENT_MIN_CONF) within
    BEAT_EVENT_SNAP_MS, x1.5 when it has sub / low band energy (the detector's own downbeat weight), else 0."""
    snap = _ms(BEAT_EVENT_SNAP_MS, sr)
    es = np.asarray([e.sample for e in ev], dtype=np.int64)
    w = np.zeros(len(beats))
    if not es.size:
        return w
    for i, b in enumerate(beats):
        j = int(np.argmin(np.abs(es - int(b))))
        if abs(int(es[j]) - int(b)) <= snap:
            e = ev[j]
            w[i] = max(0.0, float(e.strength_db)) * (1.5 if ("sub" in e.bands or "low" in e.bands) else 1.0)
    return w


def _sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test (ties excluded by the caller)."""
    n = wins + losses
    if n == 0:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(wins, n, 0.5).pvalue)


def _fold_octave(g: TakeGrid, ev: list, factor: float, expected_bpm: float, bpb: int) -> None:
    """Fold a 2x / 0.5x tracker grid onto the expected tempo octave in place (see module doc, OCTAVE FOLD), or set
    TEMPO_AMBIGUOUS with the reason in detail["octave_fold"]. factor 0.5: keep every other beat; 2.0: add midpoints."""
    sr = g.sr
    beats, snapped = g.beat_samples, g.beat_snapped
    info: dict = {"factor": factor, "tracker_bpm": round(float(g.bpm), 3), "expected_bpm": expected_bpm,
                  "alpha": FOLD_PARITY_ALPHA, "beats_per_bar": bpb}
    g.detail["octave_fold"] = info
    if len(beats) < 4:
        g.flags.append("tempo_octave_suspect")
        g.refusal = TEMPO_AMBIGUOUS
        info["refusal"] = "too_few_beats"
        return
    w = _beat_weights(beats, ev, sr)
    if factor == 0.5:
        m = len(beats) // 2
        a, b = w[0:2 * m:2], w[1:2 * m:2]
        wins, losses = int(np.sum(a > b)), int(np.sum(b > a))
        p = _sign_test_p(wins, losses)
        info.update(parity_weight=[round(float(w[0::2].sum()), 3), round(float(w[1::2].sum()), 3)],
                    pair_wins=[wins, losses], pair_ties=int(m - wins - losses), sign_test_p=round(p, 6))
        if p >= FOLD_PARITY_ALPHA:
            g.flags.append("tempo_octave_suspect")
            g.refusal = TEMPO_AMBIGUOUS
            info["refusal"] = "parity_undecidable"
            return
        par = 0 if wins > losses else 1
        info["parity"] = par
        nb, ns = beats[par::2], snapped[par::2]
        nw = w[par::2]
    else:
        mids = ((beats[:-1].astype(np.int64) + beats[1:].astype(np.int64)) // 2)
        nb = np.sort(np.concatenate([beats, mids])).astype(np.int64)
        ns = np.isin(nb, beats[snapped]) if len(snapped) == len(beats) else np.zeros(len(nb), dtype=bool)
        nw = _beat_weights(nb, ev, sr)
        info["midpoints_inserted"] = int(mids.size)
    nb = np.asarray(nb, dtype=np.int64)
    ioi = np.diff(nb).astype(np.float64)
    bpm = 60.0 * sr / float(np.median(ioi))
    drift = bpm / expected_bpm - 1.0
    info["folded_bpm"] = round(bpm, 3)
    info["folded_drift_pct"] = round(drift * 100.0, 3)
    if abs(drift) > TEMPO_MATCH_TOL:
        g.flags.append("tempo_octave_suspect")
        g.refusal = TEMPO_AMBIGUOUS
        info["refusal"] = "folded_drift_outside_tolerance"
        return
    phw = [float(nw[k::bpb].sum()) for k in range(bpb)]
    ph = int(np.argmax(phw))
    hb = (len(nb) // 2) // bpb * bpb                       # split-half downbeat phase consistency
    halves = None
    if hb >= 2 * bpb and len(nb) - hb >= 2 * bpb:
        halves = [int(np.argmax([float(nw[:hb][k::bpb].sum()) for k in range(bpb)])),
                  int(np.argmax([float(nw[hb:][k::bpb].sum()) for k in range(bpb)]))]
    info["downbeat_phase_halves"] = halves
    cv = float(np.std(ioi) / max(np.mean(ioi), 1e-9))
    backed = float(np.mean(nw > 0)) if nw.size else 0.0
    conf = float(np.clip(max(0.0, 1.0 - 4.0 * cv) * backed, 0.0, 1.0))
    info.update(downbeat_phase=ph, downbeat_phase_weight=[round(x, 3) for x in phw],
                detector_confidence=round(float(g.confidence), 4), folded_confidence=round(conf, 4),
                folded_backed_fraction=round(backed, 4), folded_ioi_cv=round(cv, 5))
    g.beat_samples, g.beat_snapped = nb, np.asarray(ns, dtype=bool)
    g.downbeat_samples = nb[ph::bpb].astype(np.int64)
    g.beats_per_bar = bpb
    g.bpm, g.ioi_cv, g.confidence = float(bpm), cv, conf
    g.tempo_octave_folded, g.fold_factor = True, float(factor)
    g.flags.append("tempo_octave_folded")
    g.detail["downbeat_phase"] = ph
    if halves is None or halves[0] != ph or halves[1] != ph:
        g.flags.append("downbeats_unreliable")
        g.refusal = TEMPO_AMBIGUOUS
        info["refusal"] = "downbeat_phase_undecidable"


def declared_grid(take, sr: int, bpm: float, anchor_sample: int, *, beats_per_bar: int = 4,
                  analysis: Optional[EventAnalysis] = None) -> TakeGrid:
    """Grid from a KNOWN tempo (e.g. the generation request), with a downbeat at `anchor_sample` (normally a confident
    measured event). Labelled source='declared'; confidence = fraction of declared beats with a detector event
    (confidence >= 0.5) within +/-30 ms (MEASURED SUPPORT, reported). Edits accept it only with allow_declared=True."""
    x = as_channels(take)
    n = x.shape[1]
    if bpm <= 0 or not (0 <= anchor_sample < n) or beats_per_bar < 1:
        raise ValueError("declared_grid: bpm > 0, 0 <= anchor < n, beats_per_bar >= 1 required")
    per = 60.0 / float(bpm) * sr
    k0 = -int(np.floor(anchor_sample / per))
    k1 = int(np.floor((n - 1 - anchor_sample) / per))
    ks = np.arange(k0, k1 + 1)
    beats = np.round(anchor_sample + ks * per).astype(np.int64)
    db = beats[(ks % beats_per_bar) == 0]
    ea = analysis if analysis is not None else detect_events(x, sr, track_beats=False)
    ev = np.asarray([e.sample for e in ea.events if e.confidence >= DECLARED_SUPPORT_MIN_CONF], dtype=np.int64)
    tol = _ms(DECLARED_SUPPORT_TOL_MS, sr)

    def supported(arr):
        return np.asarray([bool(ev.size) and int(np.min(np.abs(ev - b))) <= tol for b in arr], dtype=bool)
    sb, sd = supported(beats), supported(db)
    g = TakeGrid(sr=sr, n_samples=n, beat_samples=beats, downbeat_samples=db, beats_per_bar=beats_per_bar,
                 bpm=float(bpm), confidence=float(sb.mean()) if sb.size else 0.0, source="declared",
                 beat_snapped=np.zeros(len(beats), dtype=bool), ioi_cv=0.0,
                 flags=["declared_not_measured"],
                 detail={"anchor_sample": int(anchor_sample), "beat_support": round(float(sb.mean()), 4),
                         "downbeat_support": round(float(sd.mean()) if sd.size else 0.0, 4),
                         "n_events_conf_ge_0.5": int(ev.size)})
    if g.n_bars < 1:
        g.refusal = GRID_TOO_SHORT
    return g


def _local_ioi_ok(grid: TakeGrid, pos: int) -> bool:
    if grid.source == "declared":
        return True
    b = grid.beat_samples
    i = int(np.argmin(np.abs(b - pos)))
    lo, hi = max(0, i - 2), min(len(b), i + 3)
    ioi = np.diff(b[lo:hi]).astype(np.float64)
    if ioi.size < 2:
        return False
    med = float(np.median(ioi))
    return bool(np.all(np.abs(ioi / med - 1.0) <= LOCAL_IOI_TOL))


def _ibi(grid: TakeGrid, pos: int, side: str) -> Optional[float]:
    b = grid.beat_samples.astype(np.float64)
    tol = 0.25 * (60.0 / max(grid.bpm, 1e-6) * grid.sr)
    sel = b[b <= pos + tol][-IBI_FIT_BEATS:] if side == "before" else b[b >= pos - tol][:IBI_FIT_BEATS]
    if len(sel) < 3:
        return None
    # slope of beat time vs index: averages out tracker quantisation (11.6 ms) far better than a median IOI
    k = np.arange(len(sel), dtype=np.float64)
    return float(np.polyfit(k, sel, 1)[0])


# --------------------------------------------------------------------------------------------- features
def _k_weight_coeffs(sr: int):
    # BS.1770 pre-filter parameters realised with RBJ biquads (valid at any sample rate); relative LU only
    def shelf(G, Q, fc):
        A = 10 ** (G / 40.0); w = 2 * np.pi * fc / sr; al = np.sin(w) / (2 * Q); c = np.cos(w); sA = np.sqrt(A)
        b = [A * ((A + 1) + (A - 1) * c + 2 * sA * al), -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - 2 * sA * al)]
        a = [(A + 1) - (A - 1) * c + 2 * sA * al, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - 2 * sA * al]
        return np.asarray(b) / a[0], np.asarray(a) / a[0]

    def hp(Q, fc):
        w = 2 * np.pi * fc / sr; al = np.sin(w) / (2 * Q); c = np.cos(w)
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + al, -2 * c, 1 - al]
        return np.asarray(b) / a[0], np.asarray(a) / a[0]
    return shelf(4.0, 1 / np.sqrt(2), 1500.0), hp(0.5, 38.0)


def _loudness(y: np.ndarray, a: int, b: int, sr: int) -> Optional[float]:
    if a < 0 or b > y.shape[1] or b <= a:
        return None
    pre = _ms(500.0, sr)
    s0 = max(0, a - pre)
    seg = y[:, s0:b]
    (b1, a1), (b2, a2) = _k_weight_coeffs(sr)
    z = lfilter(b2, a2, lfilter(b1, a1, seg, axis=1), axis=1)[:, a - s0:]
    ms = float(np.sum(np.mean(z * z, axis=1)))
    return -0.691 + 10 * np.log10(max(ms, 1e-7))                # floor ~ -70 LUFS: silence is finite


def _band_db(y: np.ndarray, a: int, b: int, sr: int) -> Optional[np.ndarray]:
    if a < 0 or b > y.shape[1] or b - a < 512:
        return None
    m = y[:, a:b].mean(axis=0)
    f, p = welch(m, fs=sr, nperseg=min(2048, b - a), noverlap=None, window="hann", detrend=False)
    edges = np.geomspace(50.0, min(16000.0, 0.45 * sr), SPEC_BANDS + 1)
    out = np.empty(SPEC_BANDS)
    for i in range(SPEC_BANDS):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        out[i] = 10 * np.log10(max(float(p[sel].sum()) if sel.any() else 0.0, 1e-20))
    return out


def _spec_jump(pre, post) -> Optional[float]:
    if pre is None or post is None:
        return None
    fl = max(pre.max(), post.max()) - SPEC_FLOOR_DB
    return float(np.mean(np.abs(np.maximum(pre, fl) - np.maximum(post, fl))))


def _chroma(y: np.ndarray, a: int, b: int, sr: int) -> Optional[np.ndarray]:
    a = max(a, 0)
    b = min(b, y.shape[1])
    if b - a < int(CHROMA_MIN_S * sr):
        return None
    m = y[:, a:b].mean(axis=0).astype(np.float32)
    if float(np.sqrt(np.mean(m * m))) < 1e-5:
        return None
    # CQT chroma, MEDIAN over frames: percussive frames (identical on both sides of any splice) would otherwise
    # dominate a mean chroma and hide a harmony break (measured on the FIXTURE: mean-STFT 0.77 vs median-CQT 0.21
    # for a C major -> F# major join, natural C -> C transition 0.93 vs 0.88)
    c = librosa.feature.chroma_cqt(y=m, sr=sr, hop_length=2048)
    v = np.median(c, axis=1).astype(np.float64)
    nv = np.linalg.norm(v)
    return v / nv if nv > 0 else None


def _cos(u, v) -> Optional[float]:
    if u is None or v is None:
        return None
    return float(np.dot(u, v))


@dataclass
class _Ctx:
    sr: int
    F: int
    G: int
    chroma_n: int


def _features_at(y: np.ndarray, p: int, c: _Ctx) -> dict:
    """pre windows end where a fade would start (p - G - F); post windows start at the downbeat p."""
    sr = c.sr
    pe = p - c.G - c.F
    lw, sw = _ms(LOUD_WIN_MS, sr), _ms(SPEC_WIN_MS, sr)
    avail_pre, avail_post = pe, y.shape[1] - p
    cw_pre = min(c.chroma_n, avail_pre)
    cw_post = min(c.chroma_n, avail_post)
    return {
        "loud": (_loudness(y, pe - lw, pe, sr), _loudness(y, p, p + lw, sr)),
        "spec": (_band_db(y, pe - sw, pe, sr), _band_db(y, p, p + sw, sr)),
        "chroma": (_chroma(y, pe - cw_pre, pe, sr), _chroma(y, p, p + cw_post, sr)),
        "chroma_window_s": (cw_pre / sr, cw_post / sr),
    }


def _jumps(feat: dict) -> dict:
    lp, lq = feat["loud"]
    return {"loudness_jump_lu": None if lp is None or lq is None else abs(lq - lp),
            "spectral_jump_db": _spec_jump(*feat["spec"]),
            "chroma_similarity": _cos(*feat["chroma"])}


# --------------------------------------------------------------------------------------------- splice core
def _phase_lag(m: np.ndarray, e: int, s: int, sr: int) -> tuple[int, Optional[float], str]:
    D = _ms(PHASE_SEARCH_MS, sr)
    h = _ms(PHASE_WIN_MS, sr) // 2
    if e - h < 0 or e + h > len(m):
        return 0, None, "no_reference_window"
    ref = m[e - h:e + h]
    nr = float(np.linalg.norm(ref))
    lags = [d for d in range(-D, D + 1) if s + d - h >= 0 and s + d + h <= len(m)]
    if nr < 1e-9 or not lags:
        return 0, None, "silent_or_edge"
    vals = []
    for d in lags:
        w = m[s + d - h:s + d + h]
        nw = float(np.linalg.norm(w))
        vals.append(float(np.dot(ref, w) / (nr * nw)) if nw > 1e-9 else -1.0)
    order = sorted(range(len(lags)), key=lambda i: (-round(vals[i], 9), abs(lags[i]), lags[i]))
    i = order[0]
    if vals[i] < PHASE_MIN_CORR:
        z = lags.index(0) if 0 in lags else i
        return 0, vals[z], "low_correlation_lag0"
    return int(lags[i]), vals[i], "xcorr"


def _pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size < 2:
        return None
    a = a - a.mean(); b = b - b.mean()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(np.dot(a, b) / (na * nb))


def _fade_gains(F: int, law: str):
    t = (np.arange(F) + 0.5) / F * (np.pi / 2)
    if law == "amplitude_complementary":
        return np.cos(t) ** 2, np.sin(t) ** 2
    return np.cos(t), np.sin(t)


class _Refuse(Exception):
    def __init__(self, reason, detail=None):
        super().__init__(reason)
        self.reason, self.detail = reason, detail or {}


def _build(x: np.ndarray, sr: int, segs: list[list[int]], F: int, G: int):
    """Assemble segments with seams. segs are (src_a, src_b) AFTER phase adjustment. Returns (y, entries, seams)."""
    m = x.mean(axis=0)
    parts, entries, seams = [], [], []
    pos = 0
    nseg = len(segs)
    joined = [k + 1 < nseg and segs[k][1] != segs[k + 1][0] for k in range(nseg)]
    for k, (a, b) in enumerate(segs):
        start = a - G if (k > 0 and joined[k - 1]) else a
        end = b - G - F if joined[k] else b
        if end <= start:
            raise _Refuse(INSUFFICIENT_CONTEXT, {"segment": k, "why": "segment shorter than fade + guard"})
        parts.append(x[:, start:end]); entries.append((start, end, pos, "unity")); pos += end - start
        if joined[k]:
            a2 = segs[k + 1][0]
            o0, i0 = b - G - F, a2 - G - F
            if i0 < 0:
                raise _Refuse(INSUFFICIENT_CONTEXT, {"segment": k + 1, "why": "no audio before incoming downbeat"})
            out_s, in_s = x[:, o0:o0 + F], x[:, i0:i0 + F]
            c = _pearson(m[o0:o0 + F], m[i0:i0 + F]) if F else None
            law = "amplitude_complementary" if (c is not None and c >= FADE_LAW_CORR) else "equal_power"
            if F:
                go, gi = _fade_gains(F, law)
                parts.append(out_s * go + in_s * gi)
                entries.append((o0, o0 + F, pos, "fade_out")); entries.append((i0, i0 + F, pos, "fade_in"))
            seams.append({"dst_sample": pos + F + G, "src_out_sample": int(b), "src_in_sample": int(a2),
                          "fade_start_dst": pos, "fade_samples": F, "guard_samples": G, "fade_law": law,
                          "fade_corr": _f(c)})
            pos += F
    y = np.concatenate(parts, axis=1) if parts else np.zeros((x.shape[0], 0))
    return y, entries, seams


def _seam_metrics(x, y, sr, grid: TakeGrid, seam: dict, ctx: _Ctx) -> tuple[dict, dict, list]:
    P, e, s = seam["dst_sample"], seam["src_out_sample"], seam["src_in_sample"]
    F, G = seam["fade_samples"], seam["guard_samples"]
    T = THRESHOLDS
    met: dict = {}
    # --- click: max step over the fade vs the same span of both unfaded sources
    r0 = P - G - F - 1
    r1 = P - G + 1
    if r0 >= 0 and r1 < y.shape[1]:
        st_out = float(np.max(np.abs(np.diff(y[:, r0:r1 + 1], axis=1))))
        ref_o = x[:, e - G - F - 1:e - G + 2]
        ref_i = x[:, s - G - F - 1:s - G + 2]
        st_ref = max(float(np.max(np.abs(np.diff(ref_o, axis=1)))) if ref_o.shape[1] > 1 else 0.0,
                     float(np.max(np.abs(np.diff(ref_i, axis=1)))) if ref_i.shape[1] > 1 else 0.0)
        met["seam_step_ratio"] = st_out / st_ref if st_ref > 1e-9 else (0.0 if st_out < 1e-9 else float("inf"))
    else:
        met["seam_step_ratio"] = None
    met["legacy_discontinuity_ratio"] = discontinuity_ratio(y, (P - G - F / 2) / sr, sr)
    # --- fade level
    if F:
        fo = y[:, P - G - F:P - G]
        po = float(np.mean(x[:, e - G - F:e - G] ** 2)); pi = float(np.mean(x[:, s - G - F:s - G] ** 2))
        exp_p = 0.5 * (po + pi)
        met["fade_level_db"] = 10 * np.log10(max(float(np.mean(fo ** 2)), 1e-20) / exp_p) if exp_p > 1e-12 else None
    else:
        met["fade_level_db"] = None
    # --- spectral / loudness / chroma vs natural transitions at e and s in the source
    jo = _jumps(_features_at(y, P, ctx))
    jl = _jumps(_features_at(x, e, ctx))
    jr = _jumps(_features_at(x, s, ctx))
    met.update(jo)
    nat = {}
    for k in ("loudness_jump_lu", "spectral_jump_db"):
        vals = [v for v in (jl[k], jr[k]) if v is not None]
        nat[k] = max(vals) if vals else None
    cv = [v for v in (jl["chroma_similarity"], jr["chroma_similarity"]) if v is not None]
    nat["chroma_similarity"] = min(cv) if cv else None
    met["natural"] = {k: _f(v) for k, v in nat.items()}
    # --- tempo / grid
    ibi_l = _ibi(grid, e, "before")
    ibi_r = _ibi(grid, s, "after")
    met["tempo_drift"] = (abs(ibi_r / ibi_l - 1.0) if (ibi_l and ibi_r and grid.source != "declared") else None)
    b = grid.beat_samples
    tol = _ms(30.0, sr)
    bl = b[b < e - tol]
    br = b[b > s + tol]
    ioi_chg = None
    if ibi_l and len(br):
        # edit-induced change of the beat interval that starts at the seam downbeat: in the output the incoming side's
        # downbeat (measured at s_nominal = s - lag) lands at P - lag, so its first interval becomes (br - s) instead
        # of the natural (br - s_nominal). The interval ending at the seam is the outgoing side's own (unchanged).
        sn = s - seam["phase_lag_samples"]
        io_out, io_nat = float(br[0] - s), float(br[0] - sn)
        ioi_chg = abs(io_out - io_nat) / ibi_l
    met["grid_ioi_change"] = ioi_chg
    # --- measured phase jump on the OUTPUT
    met["phase_jump_ms"] = None
    met["phase_events"] = [0, 0]
    if ibi_l:
        span = int(4 * ibi_l)
        w0, w1 = max(0, P - span - _ms(300, sr)), min(y.shape[1], P + span + _ms(300, sr))
        ea = detect_events(y[:, w0:w1], sr, track_beats=False)
        evs = [w0 + ev.sample for ev in ea.events if ev.confidence >= PHASE_EVENT_MIN_CONF]
        grid_before = [P - (e - int(v)) for v in bl[-4:]]          # measured pre-seam beats on the output
        grid_after = [P + int(round(k * ibi_l)) for k in range(0, 5)]
        mt = _ms(PHASE_MATCH_MS, sr)
        off_b, off_a = [], []
        for ev in evs:
            gb = min(grid_before, key=lambda g: abs(ev - g)) if grid_before else None
            ga = min(grid_after, key=lambda g: abs(ev - g))
            if gb is not None and abs(ev - gb) <= mt and ev < P - mt:
                off_b.append(ev - gb)
            elif abs(ev - ga) <= mt and ev >= P - mt:
                off_a.append(ev - ga)
        met["phase_events"] = [len(off_b), len(off_a)]
        if off_b and off_a:
            met["phase_jump_ms"] = (float(np.median(off_a)) - float(np.median(off_b))) / sr * 1000.0
    # --- checks
    thr = {"seam_step_ratio": T["seam_step_ratio_max"], "fade_level_db": T["fade_level_abs_db_max"],
           "spectral_jump_db": max(T["spectral_jump_abs_db"], (nat["spectral_jump_db"] or 0.0)
                                   + T["spectral_jump_margin_db"]),
           "loudness_jump_lu": max(T["loudness_jump_abs_lu"], (nat["loudness_jump_lu"] or 0.0)
                                   + T["loudness_jump_margin_lu"]),
           "chroma_similarity": (T["chroma_min_similarity"] if nat["chroma_similarity"] is None else
                                 min(T["chroma_min_similarity"], nat["chroma_similarity"] - T["chroma_margin"])),
           "tempo_drift": T["tempo_drift_max"], "grid_ioi_change": T["grid_ioi_change_max"],
           "phase_jump_ms": T["phase_jump_max_ms"]}
    names = {"seam_step_ratio": "seam_click", "fade_level_db": "fade_level", "spectral_jump_db": "spectral_jump",
             "loudness_jump_lu": "loudness_jump", "chroma_similarity": "chroma_break", "tempo_drift": "tempo_drift",
             "grid_ioi_change": "grid_ioi_change", "phase_jump_ms": "phase_jump"}
    checks, failed = {}, []
    for k, nm in names.items():
        v = met.get(k)
        if v is None:
            checks[nm] = "not_measured"; continue
        if k == "chroma_similarity":
            ok = v >= thr[k]
        elif k in ("fade_level_db", "phase_jump_ms"):
            ok = abs(v) <= thr[k]
        else:
            ok = v <= thr[k]
        checks[nm] = "pass" if ok else "fail"
        if not ok:
            failed.append(nm)
    out = {k: (_f(v) if not isinstance(v, (dict, list)) else v) for k, v in met.items()}
    return out, {"thresholds": {k: _f(v) for k, v in thr.items()}, "checks": checks}, failed


def _score(seams: list) -> float:
    s = 0.0
    for sm in seams:
        m, t = sm["metrics"], sm["thresholds"]
        for k in ("seam_step_ratio", "spectral_jump_db", "loudness_jump_lu", "tempo_drift", "grid_ioi_change"):
            if m.get(k) is not None and t.get(k):
                s += float(m[k]) / float(t[k])
        if m.get("fade_level_db") is not None:
            s += abs(float(m["fade_level_db"])) / t["fade_level_db"]
        if m.get("chroma_similarity") is not None and t["chroma_similarity"] < 1:
            s += (1.0 - float(m["chroma_similarity"])) / max(1.0 - t["chroma_similarity"], 1e-6)
        if m.get("phase_jump_ms") is not None:
            s += abs(float(m["phase_jump_ms"])) / t["phase_jump_ms"]
    return s


def fit_length(y: np.ndarray, sr: int, n_out: int, tail_fade_ms: float = TAIL_FADE_MS) -> tuple[np.ndarray, dict]:
    """Exact length: trim the end with a cosine fade-out of `tail_fade_ms`, or pad with digital silence."""
    n = y.shape[1]
    if n_out < 0:
        raise ValueError("n_out >= 0")
    if n_out == n:
        return y, {"policy": "none", "samples": 0}
    if n_out > n:
        return np.concatenate([y, np.zeros((y.shape[0], n_out - n), dtype=y.dtype)], axis=1), \
            {"policy": "pad_silence", "samples": int(n_out - n)}
    out = y[:, :n_out].copy()
    f = min(_ms(tail_fade_ms, sr), n_out)
    if f:
        out[:, n_out - f:] *= np.cos((np.arange(f) + 0.5) / f * np.pi / 2) ** 2
    return out, {"policy": "trim_fade_out", "samples": int(n - n_out), "fade_samples": int(f),
                 "fade_from_sample": int(n_out - f)}


def _map_grid(grid: TakeGrid, segs, dsts, seams, n_out, sr) -> TakeGrid:
    merge = _ms(50.0, sr)

    def mp(arr, seam_pts):
        pts = [(int(p), 1) for p in seam_pts]
        for (a, b), d in zip(segs, dsts):
            for v in arr:
                if a <= v < b:
                    pts.append((int(d + v - a), 0))
        pts = sorted(set(pts), key=lambda t: (t[0], -t[1]))
        out = []
        for p, is_seam in pts:
            if out and p - out[-1][0] < merge:
                if is_seam and not out[-1][1]:
                    out[-1] = (p, 1)
                continue
            out.append((p, is_seam))
        return np.asarray([p for p, _ in out if 0 <= p < n_out], dtype=np.int64)
    sp = [s["dst_sample"] for s in seams]
    g = TakeGrid(sr=sr, n_samples=n_out, beat_samples=mp(grid.beat_samples, sp),
                 downbeat_samples=mp(grid.downbeat_samples, sp), beats_per_bar=grid.beats_per_bar, bpm=grid.bpm,
                 confidence=grid.confidence, source="mapped", flags=list(grid.flags) + ["edited"],
                 refusal=grid.refusal if grid.refusal != GRID_IRREGULAR_AT_SPLICE else None,
                 detail={"from": grid.source})
    g.beat_snapped = np.zeros(len(g.beat_samples), dtype=bool)
    if len(g.beat_samples) > 2:
        ioi = np.diff(g.beat_samples).astype(np.float64)
        g.ioi_cv = float(np.std(ioi) / np.mean(ioi))
    return g


def _refused(op, sr, grid, reason, params, detail=None) -> EditResult:
    return EditResult(ok=False, op=op, audio=None, sr=sr, reason=reason,
                      log={"op": op, "status": "refused", "reason": reason, "params": params,
                           "grid": None if grid is None else grid.to_dict(), "detail": detail or {}})


def _check_grid(grid: TakeGrid, allow_declared: bool) -> Optional[str]:
    if grid.source == "declared" and not allow_declared:
        return DECLARED_GRID_NOT_ALLOWED
    return grid.refusal


def _splice_edit(op: str, take, sr: int, grid: TakeGrid, nominal: list[tuple[int, int]], params: dict, *,
                 fade_ms: float, out_len: Optional[int], allow_declared: bool) -> EditResult:
    x = as_channels(take)
    if x.shape[1] != grid.n_samples or sr != grid.sr:
        return _refused(op, sr, grid, INVALID_ARGUMENT, params, {"why": "grid does not belong to this take"})
    why = _check_grid(grid, allow_declared)
    if why:
        return _refused(op, sr, grid, why, params)
    if not (0.0 <= fade_ms <= FADE_MAX_MS):
        return _refused(op, sr, grid, INVALID_ARGUMENT, params, {"why": f"fade_ms in [0, {FADE_MAX_MS}]"})
    F, G = _ms(fade_ms, sr), _ms(FADE_GUARD_MS, sr)
    m = x.mean(axis=0)
    segs = [list(map(int, sg)) for sg in nominal]
    phase = []
    for k in range(len(segs) - 1):
        e, s = segs[k][1], segs[k + 1][0]
        if e == s:
            continue
        for pt in (e, s):
            if not _local_ioi_ok(grid, pt):
                return _refused(op, sr, grid, GRID_IRREGULAR_AT_SPLICE, params, {"splice_sample": int(pt)})
        d, c, how = _phase_lag(m, e, s, sr)
        segs[k + 1][0] = s + d
        phase.append({"k": k, "nominal_in": int(s), "lag": int(d), "corr": _f(c), "how": how})
    try:
        y, entries, seams = _build(x, sr, segs, F, G)
    except _Refuse as r:
        return _refused(op, sr, grid, r.reason, params, r.detail)
    ib = _ibi(grid, int(grid.downbeat_samples[len(grid.downbeat_samples) // 2]), "before") or (0.5 * sr)
    ctx = _Ctx(sr=sr, F=F, G=G, chroma_n=int(min(CHROMA_BARS * grid.beats_per_bar * ib, CHROMA_MAX_S * sr)))
    failed_all = []
    pi = 0
    for sm in seams:
        ph = phase[pi]; pi += 1
        sm.update(phase_lag_samples=ph["lag"], phase_lag_ms=_f(ph["lag"] / sr * 1000, 3), phase_corr=ph["corr"],
                  phase_search=ph["how"], src_in_nominal=ph["nominal_in"])
        met, th, failed = _seam_metrics(x, y, sr, grid, sm, ctx)
        sm["metrics"] = met
        sm.update(th)
        failed_all += [f for f in failed if f not in failed_all]
    pk_in, pk_out = float(np.max(np.abs(x))) if x.size else 0.0, float(np.max(np.abs(y))) if y.size else 0.0
    clip = pk_out > 1.0 and pk_in <= 1.0
    if clip:
        failed_all.append("clipping")
    n_edit = y.shape[1]
    length = {"policy": "none", "samples": 0}
    if out_len is not None:
        y, length = fit_length(y, sr, int(out_len))
    dsts, pos = [], 0
    for a, b in segs:
        dsts.append(pos); pos += b - a
    log = {"op": op, "params": params, "grid": grid.to_dict(), "fade_ms": fade_ms,
           "segments": [{"src_start": a, "src_end": b, "dst_start": d} for (a, b), d in zip(segs, dsts)],
           "seams": seams, "peak_in": _f(pk_in, 6), "peak_out": _f(pk_out, 6),
           "length": dict(length, n_in=int(x.shape[1]), n_edit=int(n_edit), n_out=int(y.shape[1])),
           "candidate_sha256": _sha(y), "thresholds_config": dict(THRESHOLDS)}
    if failed_all:
        log.update(status="rejected", reason=CONTINUITY_REJECTED, failed_checks=failed_all)
        return EditResult(ok=False, op=op, audio=None, sr=sr, reason=CONTINUITY_REJECTED, failed_checks=failed_all,
                          log=log)
    y32 = y.astype(np.float32)
    log.update(status="accepted", reason=None, failed_checks=[], out_sha256=_sha(y32), score=_f(_score(seams)))
    emap = EditMap([e for e in entries], int(y.shape[1]))
    return EditResult(ok=True, op=op, audio=y32, sr=sr, log=log, mapping=emap,
                      grid=_map_grid(grid, segs, dsts, seams, int(y.shape[1]), sr))


# --------------------------------------------------------------------------------------------- operations
def remove_bars(take, sr: int, grid: TakeGrid, from_bar: int, n: int, *, fade_ms: float = FADE_DEFAULT_MS,
                out_len: Optional[int] = None, allow_declared: bool = False) -> EditResult:
    """Remove bars [from_bar, from_bar + n) (bar i = [downbeat i, downbeat i+1))."""
    params = {"from_bar": from_bar, "n": n}
    if n < 1 or from_bar < 0 or from_bar + n > grid.n_bars:
        return _refused("remove_bars", sr, grid, _check_grid(grid, allow_declared) or BAR_OUT_OF_RANGE, params,
                        {"n_bars": grid.n_bars})
    D = grid.downbeat_samples
    nominal = [(0, int(D[from_bar])), (int(D[from_bar + n]), grid.n_samples)]
    return _splice_edit("remove_bars", take, sr, grid, nominal, params, fade_ms=fade_ms, out_len=out_len,
                        allow_declared=allow_declared)


def insert_bars(take, sr: int, grid: TakeGrid, at_bar: int, n: int, *, source: str = "repeat_previous_phrase",
                fade_ms: float = FADE_DEFAULT_MS, out_len: Optional[int] = None,
                allow_declared: bool = False) -> EditResult:
    """Insert n bars at the downbeat of bar `at_bar`.
    source='repeat_previous_phrase': the n bars before at_bar are played again (one seam);
    source='loop_bar': bar at_bar-1 is played n more times (n seams)."""
    params = {"at_bar": at_bar, "n": n, "source": source}
    D = grid.downbeat_samples
    if source not in ("repeat_previous_phrase", "loop_bar"):
        return _refused("insert_bars", sr, grid, INVALID_ARGUMENT, params, {"why": "unknown source"})
    first = at_bar - n if source == "repeat_previous_phrase" else at_bar - 1
    if n < 1 or first < 0 or at_bar > grid.n_bars:
        return _refused("insert_bars", sr, grid, _check_grid(grid, allow_declared) or BAR_OUT_OF_RANGE, params,
                        {"n_bars": grid.n_bars})
    at = int(D[at_bar])
    if source == "repeat_previous_phrase":
        nominal = [(0, at), (int(D[first]), at), (at, grid.n_samples)]
    else:
        nominal = [(0, at)] + [(int(D[at_bar - 1]), at)] * n + [(at, grid.n_samples)]
    return _splice_edit("insert_bars", take, sr, grid, nominal, params, fade_ms=fade_ms, out_len=out_len,
                        allow_declared=allow_declared)


def _choose(op, sr, grid, params, cands: list[tuple[str, int, EditResult]]) -> EditResult:
    """Strict musical preference first (tier 0 keeps the phrase's first and final bar / the cadence last), then the
    lowest continuity score inside the tier, then candidate order. A lower tier is never traded for a better score."""
    summary = [{"candidate": name, "tier": tier, "ok": r.ok, "reason": r.reason, "failed_checks": r.failed_checks,
                "score": r.log.get("score")} for name, tier, r in cands]
    good = [(i, name, tier, r) for i, (name, tier, r) in enumerate(cands) if r.ok]
    if good:
        _, name, _, best = min(good, key=lambda t: (t[2], t[3].log["score"], t[0]))
        best.op = op
        best.log = dict(best.log, op=op, phrase_params=params, chosen=name, candidates=summary)
        return best
    reasons = [r.reason for _, _, r in cands]
    reason = CONTINUITY_REJECTED if CONTINUITY_REJECTED in reasons else (reasons[0] if reasons else
                                                                          BAR_OUT_OF_RANGE)
    failed = sorted({f for _, _, r in cands for f in r.failed_checks})
    return EditResult(ok=False, op=op, audio=None, sr=sr, reason=reason, failed_checks=failed,
                      log={"op": op, "status": "rejected", "reason": reason, "params": params,
                           "grid": grid.to_dict(), "candidates": summary,
                           "candidate_logs": [r.log for _, _, r in cands]})


def extend_phrase(take, sr: int, grid: TakeGrid, phrase_start_bar: int, phrase_bars: int, target_bars: int, *,
                  fade_ms: float = FADE_DEFAULT_MS, out_len: Optional[int] = None,
                  allow_declared: bool = False) -> EditResult:
    """Lengthen the phrase [start, start+bars) to target_bars by repeating material. Candidates, in preference order:
    repeat the k bars before the phrase's final bar (cadence stays last); repeat the last k bars at the phrase end;
    loop the bar before the final bar. Tier 0 = the first (cadence stays last), tier 1 = the others. Each is
    continuity-checked; the passing candidate with the lowest (tier, score) is kept."""
    params = {"phrase_start_bar": phrase_start_bar, "phrase_bars": phrase_bars, "target_bars": target_bars}
    k = target_bars - phrase_bars
    end = phrase_start_bar + phrase_bars
    if phrase_bars < 1 or k < 0 or phrase_start_bar < 0 or end > grid.n_bars:
        return _refused("extend_phrase", sr, grid, _check_grid(grid, allow_declared) or BAR_OUT_OF_RANGE, params)
    if k == 0:
        x = as_channels(take).astype(np.float32)
        return EditResult(ok=True, op="extend_phrase", audio=x, sr=sr, log={"op": "extend_phrase", "status": "noop",
                          "params": params}, mapping=EditMap([(0, x.shape[1], 0, "unity")], x.shape[1]), grid=grid)
    kw = dict(fade_ms=fade_ms, out_len=out_len, allow_declared=allow_declared)
    cands = []
    if k <= phrase_bars - 1:
        cands.append(("repeat_before_final_bar", 0, insert_bars(take, sr, grid, end - 1, k,
                                                             source="repeat_previous_phrase", **kw)))
    if k <= phrase_bars:
        cands.append(("repeat_at_phrase_end", 1, insert_bars(take, sr, grid, end, k, source="repeat_previous_phrase",
                                                          **kw)))
    if phrase_bars >= 2:
        cands.append(("loop_bar_before_final", 1, insert_bars(take, sr, grid, end - 1, k, source="loop_bar", **kw)))
    if not cands:
        return _refused("extend_phrase", sr, grid, BAR_OUT_OF_RANGE, params, {"why": "phrase too short"})
    return _choose("extend_phrase", sr, grid, params, cands)


def shorten_phrase(take, sr: int, grid: TakeGrid, phrase_start_bar: int, phrase_bars: int, target_bars: int, *,
                   fade_ms: float = FADE_DEFAULT_MS, out_len: Optional[int] = None,
                   allow_declared: bool = False) -> EditResult:
    """Shorten the phrase to target_bars by removing k contiguous bars. Candidates keep the phrase's first and final
    bar (tier 0, latest position first), then positions that remove the first or final bar (tier 1). Lowest passing
    (tier, score) wins."""
    params = {"phrase_start_bar": phrase_start_bar, "phrase_bars": phrase_bars, "target_bars": target_bars}
    k = phrase_bars - target_bars
    st, end = phrase_start_bar, phrase_start_bar + phrase_bars
    if target_bars < 1 or k < 0 or st < 0 or end > grid.n_bars:
        return _refused("shorten_phrase", sr, grid, _check_grid(grid, allow_declared) or BAR_OUT_OF_RANGE, params)
    if k == 0:
        x = as_channels(take).astype(np.float32)
        return EditResult(ok=True, op="shorten_phrase", audio=x, sr=sr, log={"op": "shorten_phrase",
                          "status": "noop", "params": params},
                          mapping=EditMap([(0, x.shape[1], 0, "unity")], x.shape[1]), grid=grid)
    inner = list(range(end - 1 - k, st, -1))                 # keeps first and final bar
    outer = [f for f in (st, end - k) if f not in inner and st <= f <= end - k]
    kw = dict(fade_ms=fade_ms, out_len=out_len, allow_declared=allow_declared)
    cands = [(f"remove_from_bar_{f}", 0 if f in inner else 1, remove_bars(take, sr, grid, f, k, **kw))
             for f in inner + outer]
    return _choose("shorten_phrase", sr, grid, params, cands)


def align_downbeat(take, sr: int, grid: TakeGrid, bar: int, target_sample: int, *, out_len: Optional[int] = None,
                   start_fade_ms: float = START_FADE_MS, allow_declared: bool = False) -> EditResult:
    """Trim or pad the START (no stretch) so downbeat `bar` lands exactly on `target_sample` of the output.
    Pad = digital silence; trim = drop samples + `start_fade_ms` raised-cosine fade-in (anti-click). Refused with
    TARGET_UNREACHABLE when the fade-in would reach into the downbeat (target < fade + 2 ms)."""
    op = "align_downbeat"
    params = {"bar": bar, "target_sample": int(target_sample), "out_len": out_len}
    why = _check_grid(grid, allow_declared)
    if why:
        return _refused(op, sr, grid, why, params)
    if not (0 <= bar < len(grid.downbeat_samples)):
        return _refused(op, sr, grid, BAR_OUT_OF_RANGE, params)
    x = as_channels(take)
    d = int(grid.downbeat_samples[bar])
    shift = int(target_sample) - d
    fz = _ms(start_fade_ms, sr)
    if target_sample < 0:
        return _refused(op, sr, grid, TARGET_UNREACHABLE, params, {"why": "negative target"})
    if shift < 0:
        if int(target_sample) < fz + _ms(FADE_GUARD_MS, sr):
            return _refused(op, sr, grid, TARGET_UNREACHABLE, params,
                            {"why": "start fade would touch the downbeat", "min_target": fz + _ms(FADE_GUARD_MS, sr)})
        y = x[:, -shift:].copy()
        y[:, :fz] *= np.sin((np.arange(fz) + 0.5) / fz * np.pi / 2) ** 2
        entries = [(-shift + fz, x.shape[1], fz, "unity"), (-shift, -shift + fz, 0, "fade_in")]
        start = {"policy": "trim_start_fade_in", "samples": int(-shift), "fade_samples": fz}
    elif shift > 0:
        y = np.concatenate([np.zeros((x.shape[0], shift)), x], axis=1)
        entries = [(0, x.shape[1], shift, "unity")]
        start = {"policy": "pad_start_silence", "samples": int(shift)}
    else:
        y = x.copy()
        entries = [(0, x.shape[1], 0, "unity")]
        start = {"policy": "none", "samples": 0}
    n_edit = y.shape[1]
    length = {"policy": "none", "samples": 0}
    if out_len is not None:
        y, length = fit_length(y, sr, int(out_len))
    n_out = y.shape[1]
    entries = [(a, min(b, a + max(0, n_out - dd)), dd, k) for a, b, dd, k in entries if dd < n_out]
    y32 = y.astype(np.float32)
    start_step = float(np.max(np.abs(y32[:, :2]))) if n_out else 0.0
    pk_in = float(np.max(np.abs(x))) if x.size else 0.0
    log = {"op": op, "params": params, "grid": grid.to_dict(), "shift_samples": shift, "start": start,
           "length": dict(length, n_in=int(x.shape[1]), n_edit=int(n_edit), n_out=int(n_out)),
           "downbeat_out_sample": int(target_sample), "first_sample_abs": _f(start_step, 6),
           "peak_out": _f(float(np.max(np.abs(y32))) if y32.size else 0.0, 6), "peak_in": _f(pk_in, 6)}
    if target_sample >= n_out:
        log.update(status="rejected", reason=TARGET_UNREACHABLE)
        return EditResult(ok=False, op=op, audio=None, sr=sr, reason=TARGET_UNREACHABLE, log=log)
    log.update(status="accepted", reason=None, out_sha256=_sha(y32))
    emap = EditMap(entries, n_out)
    g = TakeGrid(sr=sr, n_samples=n_out, beat_samples=_shift(grid.beat_samples, shift, n_out),
                 downbeat_samples=_shift(grid.downbeat_samples, shift, n_out), beats_per_bar=grid.beats_per_bar,
                 bpm=grid.bpm, confidence=grid.confidence, source="mapped", flags=list(grid.flags) + ["edited"],
                 detail={"from": grid.source})
    return EditResult(ok=True, op=op, audio=y32, sr=sr, log=log, mapping=emap, grid=g)


def _shift(arr, shift, n):
    a = np.asarray(arr, dtype=np.int64) + shift
    return a[(a >= 0) & (a < n)]
