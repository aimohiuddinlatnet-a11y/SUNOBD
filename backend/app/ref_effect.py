"""REF-010: does an audio reference change a take's tempo / key / timbre toward the reference? Objective measurements only.

A reference run and a no-reference control run (same seeds, same prompt) are measured against the reference: tempo distance
(octave-folded so half / double time is not a miss), key (the same Krumhansl key estimate the take analysis uses, scored by
chroma correlation and by the key's relation to the reference's), and timbre (MFCC mean distance and spectral-centroid ratio).
The effect is the PAIRED difference per seed, with an exact sign test. Nothing here says a take sounds like the reference."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from . import remix_metrics as rm

ANALYSIS_SR = 22050


def features(y: np.ndarray, sr: int, max_seconds: float = 90.0) -> dict[str, Any]:
    """Tempo, key, chroma and timbre vectors of audio (any channel layout)."""
    import librosa

    from . import take_analysis as ta

    m = rm.mono(y).astype(np.float32)[: int(max_seconds * sr)]
    m = librosa.resample(m, orig_sr=sr, target_sr=ANALYSIS_SR) if sr != ANALYSIS_SR else m
    peak = float(np.max(np.abs(m))) if m.size else 0.0
    m = m / peak if peak > 0 else m
    chroma = librosa.feature.chroma_cqt(y=m, sr=ANALYSIS_SR).mean(axis=1)
    mf = librosa.feature.mfcc(y=m, sr=ANALYSIS_SR, n_mfcc=20).mean(axis=1)
    cent = float(np.mean(librosa.feature.spectral_centroid(y=m, sr=ANALYSIS_SR)))
    key = ta.key_report(m)
    return {"bpm": float(rm._tempo(m, ANALYSIS_SR)), "key": key.get("estimated"), "key_uncertain": bool(key.get("uncertain")),
            "chroma": chroma.tolist(), "mfcc": mf.tolist(), "centroid_hz": cent}


def _cos(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _fold_db(bpm: float, ref: float) -> float:
    """|bpm - ref| after folding bpm by whole octaves to the closest to ref (half / double time is not a tempo miss)."""
    best = abs(bpm - ref)
    for k in (0.5, 2.0):
        best = min(best, abs(bpm * k - ref))
    return float(best)


def shift_vs_reference(ref: dict[str, Any], take: dict[str, Any]) -> dict[str, Any]:
    """How far one take is from the reference, per aspect (lower distance / higher similarity = closer)."""
    from . import take_analysis as ta

    rk, tk = ta.parse_key(ref.get("key")), ta.parse_key(take.get("key"))
    return {"d_bpm": round(_fold_db(take["bpm"], ref["bpm"]), 2), "chroma_cos": round(_cos(take["chroma"], ref["chroma"]), 4),
            "key_relation": ta.relation(tk, rk) if rk and tk else None,
            "mfcc_dist": round(float(np.linalg.norm(np.asarray(take["mfcc"]) - np.asarray(ref["mfcc"]))), 3),
            "centroid_ratio": round(take["centroid_hz"] / max(ref["centroid_hz"], 1e-9), 4)}


def _sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial sign-test p-value (ties are excluded by the caller)."""
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def paired_effect(control: dict[int, dict[str, Any]], conditioned: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Per metric, the paired (same seed) difference conditioned - control, how many seeds moved toward the reference and the
    sign-test p. Toward the reference = smaller d_bpm / mfcc_dist, larger chroma_cos. `controls` / `conditioned` map a seed to
    that take's shift_vs_reference(). Verdict 'effect' needs a consistent direction (p < 0.05), 'trend' a majority, else 'none'."""
    seeds = sorted(set(control) & set(conditioned))
    out: dict[str, Any] = {"seeds": seeds, "n": len(seeds), "metrics": {}}
    for name, lower_better in (("d_bpm", True), ("mfcc_dist", True), ("chroma_cos", False)):
        diffs = [conditioned[s][name] - control[s][name] for s in seeds]
        toward = [(d < 0) if lower_better else (d > 0) for d in diffs]
        ties = sum(1 for d in diffs if d == 0)
        n = len(diffs) - ties
        wins = sum(1 for d, t in zip(diffs, toward) if t and d != 0)
        p = _sign_test_p(wins, n)
        verdict = "effect" if n >= 5 and p < 0.05 and wins > n / 2 else ("trend" if n and wins > n / 2 else "none")
        out["metrics"][name] = {"mean_diff": round(float(np.mean(diffs)), 4) if diffs else None, "toward_reference": wins, "of": n,
                                "sign_test_p": round(p, 4), "verdict": verdict}
    return out
