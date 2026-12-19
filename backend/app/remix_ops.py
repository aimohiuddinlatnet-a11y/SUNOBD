"""Edit primitives behind the remix routes that are decisions about WHERE and WHAT, not signal processing of a single
file: lyric-interval regeneration (REM-008), whole-song assembly with fades (REM-006), continuation boundary / preview
(REM-005) and the loop-point continuity metric (REM-016).

Pure numpy; no model, no GPU, no network. Everything MEASURES or does plain DSP and says so. Nothing here is a listening
verdict: whether a regenerated line sounds right, or a seam is audible, stays with a person.
"""
from __future__ import annotations

import difflib
import math
import re
from typing import Any, Optional

import numpy as np

from . import remix_metrics as rm

EPS = 1e-12
_TAG = re.compile(r"^\[[^\]]*\]$")
PHASE_FLOOR_RAD = 0.1  # below ~6 degrees of phase prediction error nothing is audible: a perfectly steady tone must not make that the yardstick


# ================================================================== REM-008: change the lyrics of one section
def parse_lyric_sections(lyrics: str) -> list[dict[str, Any]]:
    """Sections of an ACE-Step lyric text: a `[tag]` line opens one, the lines up to the next tag are its words. Text
    before the first tag is a section with an empty tag. `line_start` / `line_end` count sung lines (tags and blank
    lines excluded) over the whole song, which is what a lyric timing (LRC) lists."""
    sections: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    sung = 0
    for raw in (lyrics or "").splitlines():
        s = raw.strip()
        if _TAG.match(s):
            cur = {"index": len(sections), "tag": s, "lines": [], "line_start": sung}
            sections.append(cur)
            continue
        if not s:
            continue
        if cur is None:
            cur = {"index": 0, "tag": "", "lines": [], "line_start": sung}
            sections.append(cur)
        cur["lines"].append(s)
        sung += 1
    for sec in sections:
        sec["line_end"] = sec["line_start"] + len(sec["lines"])
    return sections


def replace_section_lyrics(lyrics: str, index: int, new_text: str) -> tuple[str, dict[str, Any]]:
    """The song's lyrics with section `index` carrying `new_text` (its tag kept); every other section is untouched,
    byte for byte. Returns (merged lyrics, {old, new, changed_lines})."""
    secs = parse_lyric_sections(lyrics)
    if not 0 <= index < len(secs):
        raise ValueError(f"section {index} does not exist (the lyrics have {len(secs)} sections)")
    new_lines = [ln.strip() for ln in (new_text or "").splitlines() if ln.strip() and not _TAG.match(ln.strip())]
    if not new_lines:
        raise ValueError("the new lyrics for the section are empty")
    old_lines = secs[index]["lines"]
    blocks = []
    for sec in secs:
        lines = new_lines if sec["index"] == index else sec["lines"]
        blocks.append("\n".join(([sec["tag"]] if sec["tag"] else []) + lines))
    diff = [d for d in difflib.ndiff(old_lines, new_lines) if d[:1] in "+-"]
    return "\n\n".join(blocks), {"old": old_lines, "new": new_lines, "changed_lines": len(diff),
                                 "unchanged": old_lines == new_lines}


def section_interval(lyrics: str, index: int, duration_s: float, timing: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """Where section `index` sings. From a lyric timing (the LRC lines of the track, `t` seconds) when its line count
    matches the lyrics; otherwise ESTIMATED from the share of sung lines. The source says which, so the UI can ask the
    person to adjust an estimate."""
    secs = parse_lyric_sections(lyrics)
    if not 0 <= index < len(secs):
        raise ValueError(f"section {index} does not exist (the lyrics have {len(secs)} sections)")
    sec, total = secs[index], sum(len(s["lines"]) for s in secs)
    if total == 0 or duration_s <= 0:
        raise ValueError("no sung lines or no duration to place a section in")
    if timing and len(timing) == total:
        a = float(timing[sec["line_start"]]["t"])
        b = float(timing[sec["line_end"]]["t"]) if sec["line_end"] < total else float(duration_s)
        return {"start_s": round(a, 3), "end_s": round(min(b, duration_s), 3), "source": "lyric_timing"}
    a = duration_s * sec["line_start"] / total
    b = duration_s * sec["line_end"] / total
    return {"start_s": round(a, 3), "end_s": round(b, 3), "source": "estimated_from_line_share"}


def lyric_repaint_request(params: dict[str, Any], merged_lyrics: str, start_s: float, end_s: float, duration_s: float,
                          seed: Optional[int] = None, model: Optional[str] = None) -> dict[str, Any]:
    """The ACE-Step job request that regenerates [start_s, end_s] of a take with `merged_lyrics`: a repaint with an
    explicit mask. The backend's generation post-process splices the original back outside the interval, sample for sample."""
    if not (0.0 <= start_s < end_s <= duration_s + 1e-6):
        raise ValueError(f"the interval {start_s:g}-{end_s:g} s is not inside the {duration_s:g} s take")
    if end_s - start_s < 1.0:
        raise ValueError("the interval is shorter than 1 s: too short to carry a line")
    mdl = model or params.get("model") or "acestep-v15-turbo"
    req: dict[str, Any] = {
        "prompt": params.get("prompt") or params.get("caption") or "", "lyrics": merged_lyrics, "task_type": "repaint",
        "repainting_start": round(float(start_s), 3), "repainting_end": round(float(end_s), 3), "chunk_mask_mode": "explicit",
        "audio_duration": round(float(duration_s), 3), "model": mdl, "audio_format": "wav", "batch_size": 1,
        "inference_steps": int(params.get("inference_steps") or (8 if "turbo" in mdl else 50)),
        "guidance_scale": float(params.get("guidance_scale") or 7.0),
        "use_random_seed": seed is None, "time_signature": str(params.get("time_signature") or "4"),
    }
    if seed is not None:
        req["seed"] = int(seed)
    for k in ("bpm", "keyscale", "vocal_language"):
        if params.get(k) not in (None, "", "N/A"):
            req[k] = params[k]
    return req


def lyric_interval_comparison(src: np.ndarray, out: np.ndarray, sr: int, start_s: float, end_s: float,
                              old_lyrics: str = "", new_lyrics: str = "") -> dict[str, Any]:
    """Before / after of a lyric-interval regeneration, measured: the audio OUTSIDE the interval must be unchanged
    (that is what 'only this section changed' means), the audio INSIDE must really differ, and the two edges must not
    click. Plus the lyric lines that changed. A measurement; whether the new line is sung well is for listening."""
    src, out = rm.to_stereo(src), rm.to_stereo(out)
    m = rm.outside_difference(src, out, sr, start_s, end_s)
    a, b = int(round(start_s * sr)), int(round(min(end_s, min(src.shape[1], out.shape[1]) / sr) * sr))
    xs, xo = rm.mono(src[:, a:b]).astype(np.float64), rm.mono(out[:, a:b]).astype(np.float64)
    corr = float(np.dot(xs, xo) / (np.linalg.norm(xs) * np.linalg.norm(xo) + EPS)) if xs.size else 1.0
    inside_changed = bool(m["inside_diff_db"] is not None and m["inside_diff_db"] > -20.0 and abs(corr) < 0.95)
    outside_ok = bool(m["outside_bit_identical"] or (m["outside_diff_db"] is not None and m["outside_diff_db"] <= -60.0))
    res: dict[str, Any] = {
        **m, "inside_waveform_corr": round(corr, 4), "inside_changed": inside_changed, "outside_unchanged": outside_ok,
        "interval_only_changed": bool(inside_changed and outside_ok),
        "inside_rms_ratio_db": round(rm.db(rm.rms(out[:, a:b]) / max(rm.rms(src[:, a:b]), EPS)), 2) if b > a else None,
        "seam_at_start": rm.seam_metric(out, sr, start_s), "seam_at_end": rm.seam_metric(out, sr, end_s),
        "interval_s": [round(start_s, 3), round(end_s, 3)],
    }
    if old_lyrics or new_lyrics:
        o = [ln.strip() for ln in old_lyrics.splitlines() if ln.strip()]
        n = [ln.strip() for ln in new_lyrics.splitlines() if ln.strip()]
        res["lyrics_diff"] = [d for d in difflib.ndiff(o, n) if d[:1] in "+-"]
    return res


# ================================================================== REM-006: whole-song assembly
def _fade_curve(n: int, rising: bool) -> np.ndarray:
    """Raised-cosine fade over n samples: 0 -> 1 when rising (exactly 0 at the first sample); the falling curve is
    1 - rising, so a fade-out and a fade-in over the same samples sum to exactly 1 (a cross-fade keeps a steady level)."""
    if n <= 0:
        return np.zeros(0, np.float32)
    w = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, endpoint=False))).astype(np.float32)
    return w if rising else (1.0 - w).astype(np.float32)


def assemble_sections(parts: list[np.ndarray], sr: int, fade_in_ms: list[float], fade_out_ms: list[float],
                      crossfade_ms: float = 0.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Whole-song assembly from chosen sections (each already cut to its section, stereo float32).

    Layout (all in samples, exact): section i starts at offset_i; offset_0 = 0 and offset_{i+1} = offset_i + len_i - x_i,
    where x_i is the overlap with the next section (`crossfade_ms`, clipped to half of either neighbour; 0 = butt join).
    Over an overlap the two sections cross-fade with complementary raised-cosine gains (sum to exactly 1, so a steady
    tone keeps its level). Section i also fades in over fade_in_ms[i] and out over fade_out_ms[i]; only the song's first
    fade-in and last fade-out are applied by default by callers, a middle section keeps its edges so the section stays as
    chosen. Every sample outside a fade or overlap window is the source sample, bit for bit.
    Returns (song, report) where the report lists each section's offset / length / exact windows."""
    if not parts:
        raise ValueError("no sections to assemble")
    parts = [rm.to_stereo(p).astype(np.float32) for p in parts]
    n = len(parts)
    ov = [0] * (n - 1)
    for i in range(n - 1):
        want = int(round(crossfade_ms / 1000.0 * sr))
        ov[i] = max(0, min(want, parts[i].shape[1] // 2, parts[i + 1].shape[1] // 2))
    offsets = [0]
    for i in range(n - 1):
        offsets.append(offsets[-1] + parts[i].shape[1] - ov[i])
    total = offsets[-1] + parts[-1].shape[1]
    song = np.zeros((2, total), np.float64)
    rep_sections = []
    for i, p in enumerate(parts):
        g = np.ones(p.shape[1], np.float64)
        fi = max(0, min(int(round(fade_in_ms[i] / 1000.0 * sr)), p.shape[1] // 2))
        fo = max(0, min(int(round(fade_out_ms[i] / 1000.0 * sr)), p.shape[1] // 2))
        if fi:
            g[:fi] *= _fade_curve(fi, True)
        if fo:
            g[-fo:] *= _fade_curve(fo, False)
        left = ov[i - 1] if i > 0 else 0   # overlap with the previous section: this one rises
        right = ov[i] if i < n - 1 else 0  # overlap with the next one: this one falls
        if left:
            g[:left] *= _fade_curve(left, True)
        if right:
            g[-right:] *= _fade_curve(right, False)
        song[:, offsets[i]:offsets[i] + p.shape[1]] += p * g
        rep_sections.append({"index": i, "offset_samples": int(offsets[i]), "length_samples": int(p.shape[1]),
                             "fade_in_samples": int(fi), "fade_out_samples": int(fo), "overlap_with_previous": int(left),
                             "overlap_with_next": int(right),
                             "bit_exact_from": int(offsets[i] + max(fi, left)),
                             "bit_exact_to": int(offsets[i] + p.shape[1] - max(fo, right))})
    out = song.astype(np.float32)
    return out, {"sample_rate": sr, "total_samples": int(total), "total_seconds": round(total / sr, 6), "sections": rep_sections,
                 "expected_total_samples": int(sum(p.shape[1] for p in parts) - sum(ov)), "overlaps_samples": [int(x) for x in ov]}


def _mean_gain(g: np.ndarray) -> np.ndarray:
    """Mean over channels ignoring the samples where the source is too small to read a gain from (NaN)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(g, axis=0)


def verify_assembly(song: np.ndarray, parts: list[np.ndarray], report: dict[str, Any]) -> dict[str, Any]:
    """Checks an assembled song against its parts: total length = the sum of the parts minus the overlaps, and the
    window of every section outside its fades / overlaps is the part's samples, bit for bit. Also measures that each
    declared fade is a monotonic ramp that starts at 0 and reaches the source level (relative to the source samples)."""
    parts = [rm.to_stereo(p).astype(np.float32) for p in parts]
    ok_len = song.shape[1] == report["expected_total_samples"] == report["total_samples"]
    exact, fades = [], []
    for sec, p in zip(report["sections"], parts):
        a, b, off = sec["bit_exact_from"], sec["bit_exact_to"], sec["offset_samples"]
        exact.append(bool(b <= a or np.array_equal(song[:, a:b], p[:, a - off:b - off])))
        fi = sec["fade_in_samples"]
        if fi >= 8 and sec["overlap_with_previous"] == 0:
            # gain actually applied = song / part, over the fade window, where the part is not near zero
            seg_p, seg_s = p[:, :fi], song[:, off:off + fi]
            m = np.abs(seg_p) > 1e-3
            g = np.where(m, seg_s / np.where(m, seg_p, 1.0), np.nan)
            gm = _mean_gain(g)
            fades.append({"section": sec["index"], "kind": "in", "starts_at_zero": bool(abs(float(seg_s[:, 0].max())) < 1e-9),
                          "max_abs_gain_error": round(float(np.nanmax(np.abs(gm - _fade_curve(fi, True)))) if np.isfinite(gm).any() else 0.0, 6)})
        fo = sec["fade_out_samples"]
        if fo >= 8 and sec["overlap_with_next"] == 0:
            tail_end = off + p.shape[1]
            seg_p, seg_s = p[:, -fo:], song[:, tail_end - fo:tail_end]
            m = np.abs(seg_p) > 1e-3
            g = np.where(m, seg_s / np.where(m, seg_p, 1.0), np.nan)
            gm = _mean_gain(g)
            fades.append({"section": sec["index"], "kind": "out",
                          "max_abs_gain_error": round(float(np.nanmax(np.abs(gm - _fade_curve(fo, False)))) if np.isfinite(gm).any() else 0.0, 6)})
    return {"length_exact": bool(ok_len), "sections_bit_exact": exact, "all_sections_bit_exact": bool(all(exact)), "fades": fades,
            "fade_gain_max_error": max([f["max_abs_gain_error"] for f in fades], default=0.0)}


# ================================================================== REM-005: where to continue from
def boundary_candidates(y: np.ndarray, sr: int, boundary_s: float, search_s: float = 1.0, n: int = 5) -> list[dict[str, Any]]:
    """Positions near `boundary_s` where cutting the take to continue it is least risky, best first. A cut is risky
    where the music is loud (the continuation must pick up a sounding phrase) and off the beat. For every candidate:
    its energy relative to the surrounding 2 s (`cut_energy_db`, lower = in a gap / decay), whether it sits on a
    detected beat, and the nearest zero crossing (so the cut itself does not click). A measurement, not a listening verdict."""
    m = rm.mono(y).astype(np.float64)
    c0 = int(round(boundary_s * sr))
    lo, hi = max(0, c0 - int(search_s * sr)), min(len(m), c0 + int(search_s * sr))
    if hi - lo < sr // 10:
        return []
    ctx = m[max(0, c0 - 2 * sr):min(len(m), c0 + 2 * sr)]
    ref = max(float(np.sqrt(np.mean(ctx ** 2))), EPS)
    win = max(8, int(0.03 * sr))
    cs = np.concatenate([[0.0], np.cumsum(m ** 2)])

    def energy_db(i: int) -> float:
        a, b = max(0, i - win // 2), min(len(m), i + win // 2)
        return rm.db(math.sqrt(max(cs[b] - cs[a], 0.0) / max(b - a, 1)) / ref)

    beats: list[float] = []
    try:
        import librosa
        y22 = librosa.resample(m.astype(np.float32), orig_sr=sr, target_sr=22050) if sr != 22050 else m.astype(np.float32)
        _, bf = librosa.beat.beat_track(y=y22, sr=22050)
        beats = [float(t) for t in librosa.frames_to_time(bf, sr=22050)]
    except Exception:  # noqa: BLE001 - no beat tracker: candidates are still ranked by energy
        beats = []
    step = max(1, int(0.01 * sr))
    pts = list(range(lo, hi, step))
    es = np.array([energy_db(i) for i in pts])
    cand_idx = {int(k) for k in np.argsort(es)[: n * 4]} | {int(np.argmin([abs(i - c0) for i in pts]))}
    # beats inside the window are candidates too
    for bt in beats:
        i = int(round(bt * sr))
        if lo <= i < hi:
            cand_idx.add(int(np.argmin([abs(p - i) for p in pts])))
    zc = np.where((m[:-1] <= 0) & (m[1:] > 0))[0]
    out = []
    for k in sorted(cand_idx):
        i = pts[k]
        if zc.size:  # nearest rising zero crossing within 5 ms
            j = int(zc[np.argmin(np.abs(zc - i))])
            if abs(j - i) <= int(0.005 * sr):
                i = j
        t = i / sr
        db_ = energy_db(i)
        near = min((abs(t - bt) for bt in beats), default=None)
        on_beat = bool(near is not None and near <= 0.03)
        out.append({"time_s": round(t, 4), "cut_energy_db": round(db_, 2), "on_beat": on_beat,
                    "beat_offset_ms": None if near is None else round(near * 1000, 1),
                    "distance_from_requested_s": round(t - boundary_s, 4),
                    "risk": round(db_ - (3.0 if on_beat else 0.0) + 2.0 * abs(t - boundary_s), 3)})
    out.sort(key=lambda d: d["risk"])
    # drop near-duplicates (within 20 ms) keeping the lowest risk
    kept: list[dict[str, Any]] = []
    for d in out:
        if all(abs(d["time_s"] - k["time_s"]) > 0.02 for k in kept):
            kept.append(d)
    return kept[:n]


def continuation_context(y: np.ndarray, sr: int, boundary_s: float, extra_s: float) -> np.ndarray:
    """The context the engine gets for a continuation, as the editor builds it: the take up to the boundary, then silence
    out to boundary + extra (the region the engine writes)."""
    y = rm.to_stereo(y)
    b = max(1, min(y.shape[1], int(round(boundary_s * sr))))
    tail = int(round(extra_s * sr))
    return np.concatenate([y[:, :b], np.zeros((2, tail), np.float32)], axis=1)


def continuation_preview(y: np.ndarray, sr: int, boundary_s: float, tail_s: float = 8.0, fade_ms: float = 20.0) -> np.ndarray:
    """What is kept: the last `tail_s` seconds of the take before the boundary, with a very short fade-out so the preview
    itself does not click at the cut. For hearing where the continuation will start."""
    y = rm.to_stereo(y)
    b = max(1, min(y.shape[1], int(round(boundary_s * sr))))
    a = max(0, b - int(round(tail_s * sr)))
    seg = y[:, a:b].copy()
    f = min(int(fade_ms / 1000.0 * sr), seg.shape[1] // 2)
    if f > 0:
        seg[:, -f:] *= _fade_curve(f, False)
    return seg


# ================================================================== REM-016: loop continuity (not gameable by one sample)
def _phase_error_profile(m: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude-weighted phase-vocoder prediction error per frame (radians): each frame's phase is predicted from the
    two frames before it (phase advance of every bin from the previous step) and the wrapped error is averaged over the
    bins that carry the signal. Steady partials predict well (small error); a discontinuity that breaks the partials'
    phase coherence does not. Returns (error per frame k, start sample of frame k)."""
    win = np.hanning(n_fft)
    nfr = 1 + (len(m) - n_fft) // hop
    if nfr < 4:
        return np.zeros(0), np.zeros(0, int)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    spec = np.fft.rfft(m[idx] * win, axis=1)
    mag, ph = np.abs(spec), np.angle(spec)
    expect = 2 * np.pi * hop * np.arange(spec.shape[1]) / n_fft
    adv = ph[1:] - ph[:-1] - expect
    adv = (adv + np.pi) % (2 * np.pi) - np.pi                        # deviation per step (instantaneous frequency)
    pred = adv[:-1]                                                  # what the step before predicts for the next step
    err = ((adv[1:] - pred) + np.pi) % (2 * np.pi) - np.pi           # second-order phase error of frame k (k >= 2)
    w = np.minimum(mag[2:], mag[1:-1])
    thr = w.max(axis=1, keepdims=True) * 0.05
    w = np.where(w >= thr, w, 0.0)
    prof = (np.abs(err) * w).sum(axis=1) / np.maximum(w.sum(axis=1), EPS)
    return prof, hop * np.arange(2, nfr)


def loop_continuity(loop: np.ndarray, sr: int) -> dict[str, Any]:
    """How continuous a loop is where it wraps, measured by playing it the way a looping player does (tiled) and comparing
    the join with every other point of the same material: (1) click ratio, (2) spectral jump ratio (same definition as
    a repaint seam), (3) PHASE ratio: the phase-vocoder prediction error across the join over the median error elsewhere,
    (4) the RMS level step across the join. Unlike the single-sample extrapolation error this cannot be satisfied by
    choosing one lucky zero-curvature sample: the partials' phase and the spectrum have to carry across the join."""
    y = rm.to_stereo(loop)
    n = y.shape[1]
    reps = max(2, int(math.ceil(6.0 * sr / max(n, 1))))
    reps = min(reps, 12)
    tiled = np.concatenate([y] * reps, axis=1)
    seam = n * (reps // 2)  # a join in the middle of the tiled signal
    sm = rm.seam_metric(tiled, sr, seam / sr)
    m = rm.mono(tiled).astype(np.float64)
    prof, starts = _phase_error_profile(m, sr)
    phase_ratio = None
    phase_abs = None
    if prof.size:
        n_fft = 2048
        # frames whose span, with the two frames that predict them, crosses the join in the middle ...
        affected = (starts + n_fft > seam) & (starts - 2 * 512 < seam)
        # ... against frames that cross no join of the tiled loop at all (the material's own steadiness)
        lo_ = np.maximum(starts - 2 * 512, 0)
        crosses_any = np.floor((starts + n_fft - 1) / n) > np.floor(lo_ / n)
        clean = ~crosses_any
        if affected.any() and clean.sum() >= 3:
            base = float(np.median(prof[clean]))
            phase_abs = round(float(np.max(prof[affected])), 4)
            phase_ratio = round(phase_abs / max(base, PHASE_FLOOR_RAD), 3)
    w = int(0.1 * sr)
    pre, post = rm.rms(tiled[:, max(0, seam - w):seam]), rm.rms(tiled[:, seam:seam + w])
    level_step = round(abs(rm.db(post / max(pre, EPS))), 2)
    res: dict[str, Any] = {"available": bool(sm.get("available")), "reps_tiled": reps, "phase_ratio": phase_ratio, "phase_error_rad": phase_abs,
                           "level_step_db": level_step}
    if sm.get("available"):
        res.update({"click_ratio": sm["click_ratio"], "spectral_jump_ratio": sm["spectral_jump_ratio"]})
        vals = [sm["click_ratio"] / 1.5, sm["spectral_jump_ratio"] / 1.5, (phase_ratio or 0.0) / 1.5, level_step / 1.0]
        res["score"] = round(max(vals), 3)
        res["continuous"] = bool(res["score"] <= 1.0)
    res["criterion"] = ("continuous = click, spectral-jump and phase ratios all <= 1.5 (the join is within the normal variation of the same "
                        "material) and level step <= 1 dB. Measurement only; audibility is for listening.")
    return res


def find_loop_end(y: np.ndarray, sr: int, start_s: float, end_s: float, search_s: float, crossfade_ms: float = 40.0,
                  max_candidates: int = 24) -> dict[str, Any]:
    """Looks for the loop END near `end_s` (within +-search_s) whose looped playback is most continuous by
    `loop_continuity` (not by the extrapolation error: a lucky zero-curvature sample scores nothing here). Returns the
    best end and the table tried, so the person can see what the choice was."""
    y = rm.to_stereo(y)
    a = int(start_s * sr)
    cands = np.unique(np.linspace(max(a + sr // 2, int((end_s - search_s) * sr)), min(y.shape[1], int((end_s + search_s) * sr)),
                                  max_candidates).astype(int))
    rows = []
    for e in cands:
        loop, _ = rm.make_seamless_loop(y[:, a:int(e)], sr, crossfade_ms)
        c = loop_continuity(loop, sr)
        rows.append({"end_s": round(int(e) / sr, 4), "score": c.get("score", 1e9), "click_ratio": c.get("click_ratio"),
                     "spectral_jump_ratio": c.get("spectral_jump_ratio"), "phase_ratio": c.get("phase_ratio"),
                     "level_step_db": c.get("level_step_db")})
    best = min(rows, key=lambda r: r["score"]) if rows else None
    return {"best_end_s": best["end_s"] if best else end_s, "best": best, "tried": rows}


def find_loop_window(y: np.ndarray, sr: int, start_s: float, end_s: float, search_start_s: float, search_end_s: float,
                     crossfade_ms: float = 40.0, n_start: int = 9, n_end: int = 17) -> dict[str, Any]:
    """Joint search of the loop START (start_s .. start_s + search_start_s) and END (end_s +- search_end_s) by the same
    `loop_continuity` score as `find_loop_end`. The start moves only later (the material before it is dropped), so a
    loop can be cut where both ends happen to continue each other. Every candidate is returned (`tried`) with the count
    that meets the criterion: choosing the best of many is a selection, and the table shows how many were tried."""
    y = rm.to_stereo(y)
    starts = np.unique(np.linspace(int(start_s * sr), int((start_s + max(search_start_s, 0.0)) * sr), n_start if search_start_s > 0 else 1).astype(int))
    ends = np.unique(np.linspace(int((end_s - search_end_s) * sr), int((end_s + search_end_s) * sr), n_end if search_end_s > 0 else 1).astype(int))
    rows = []
    for a in starts:
        for e in ends:
            e = min(int(e), y.shape[1])
            if e - int(a) < max(sr // 2, 1):
                continue
            loop, _ = rm.make_seamless_loop(y[:, int(a):e], sr, crossfade_ms)
            c = loop_continuity(loop, sr)
            rows.append({"start_s": round(int(a) / sr, 4), "end_s": round(e / sr, 4), "score": c.get("score", 1e9),
                         "click_ratio": c.get("click_ratio"), "spectral_jump_ratio": c.get("spectral_jump_ratio"),
                         "phase_ratio": c.get("phase_ratio"), "level_step_db": c.get("level_step_db")})
    best = min(rows, key=lambda r: r["score"]) if rows else None
    return {"best_start_s": best["start_s"] if best else start_s, "best_end_s": best["end_s"] if best else end_s, "best": best,
            "n_tried": len(rows), "n_continuous": sum(1 for r in rows if r["score"] <= 1.0), "tried": rows}
