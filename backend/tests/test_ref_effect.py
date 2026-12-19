"""REF-010 measurement helpers (app/ref_effect.py): features, shift vs a reference, paired effect with an exact sign test.
Synthetic audio proves the arithmetic; the real ACE-Step A/B is qa/evidence/5090/audit/batchZ_wp6."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app import ref_effect as re_  # noqa: E402

SR = 22050


def clicks(bpm, seconds=12.0, f=220.0):
    n = int(seconds * SR)
    y = 0.1 * np.sin(2 * np.pi * f * np.arange(n) / SR)
    step = int(60.0 / bpm * SR)
    for i in range(0, n - 2000, step):
        env = np.exp(-np.arange(2000) / 300.0)
        y[i:i + 2000] += 0.8 * env * np.sin(2 * np.pi * 90 * np.arange(2000) / SR)
    return y.astype(np.float32)[None, :]


def test_features_and_shift_distinguish_tempo_and_timbre():
    ref = re_.features(clicks(100), SR)
    same = re_.features(clicks(100, 12.0), SR)
    other = re_.features(clicks(140, 12.0, f=440.0), SR)
    assert abs(ref["bpm"] - 100) < 8 and len(ref["chroma"]) == 12 and len(ref["mfcc"]) == 20
    a, b = re_.shift_vs_reference(ref, same), re_.shift_vs_reference(ref, other)
    assert a["d_bpm"] < b["d_bpm"] and a["mfcc_dist"] < b["mfcc_dist"] and a["chroma_cos"] > b["chroma_cos"]
    assert a["centroid_ratio"] == 1.0


def test_tempo_distance_folds_half_and_double_time():
    assert re_._fold_db(200.0, 100.0) == 0.0 and re_._fold_db(50.0, 100.0) == 0.0 and re_._fold_db(130.0, 100.0) == 30.0


def test_sign_test_exact_values():
    assert re_._sign_test_p(5, 5) == 2 * (1 / 32)          # all 5 toward: p = 0.0625 (two-sided)
    assert re_._sign_test_p(9, 9) < 0.01
    assert re_._sign_test_p(0, 0) == 1.0
    assert math.isclose(re_._sign_test_p(3, 6), 1.0)


def _shift(d_bpm, chroma, mfcc):
    return {"d_bpm": d_bpm, "chroma_cos": chroma, "mfcc_dist": mfcc}


def test_paired_effect_reports_effect_trend_and_none():
    seeds = range(10)
    control = {s: _shift(30.0, 0.8, 40.0) for s in seeds}
    closer = {s: _shift(10.0, 0.9, 20.0) for s in seeds}
    eff = re_.paired_effect(control, closer)
    assert eff["n"] == 10 and all(m["verdict"] == "effect" for m in eff["metrics"].values())
    assert eff["metrics"]["d_bpm"]["mean_diff"] == -20.0 and eff["metrics"]["d_bpm"]["toward_reference"] == 10
    # no effect: half the seeds move toward the reference, half away
    mixed = {s: _shift(30.0 - 5 if s % 2 else 30.0 + 5, 0.8, 40.0 - 4 if s % 2 else 40.0 + 4) for s in seeds}
    none = re_.paired_effect(control, mixed)
    assert none["metrics"]["d_bpm"]["verdict"] == "none" and none["metrics"]["mfcc_dist"]["verdict"] == "none"
    # a majority but too few seeds / not significant: a trend, not an effect
    few = {s: _shift(20.0, 0.8, 40.0) for s in range(3)}
    assert re_.paired_effect({s: control[s] for s in range(3)}, few)["metrics"]["d_bpm"]["verdict"] == "trend"
    # only seeds present in both are paired
    assert re_.paired_effect(control, {1: closer[1]})["n"] == 1
