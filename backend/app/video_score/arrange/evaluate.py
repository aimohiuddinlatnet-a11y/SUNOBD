"""Repaint continuity guards with a PAIRED local null (WP-25B, B027 cause 1). CPU only, deterministic.

Why: the repaint window edges sit on measured downbeats, i.e. on the music's own attacks. The old rule compared the
100 ms before / after each seam with the p95 of the same metric at 64 RANDOM positions of the take (an "ordinary
position" null). At a downbeat the unedited take itself exceeded that envelope at 12/12 seam positions of the
wp24prec060 cue-001 calls (B027u; docs/VID_WP25B_ARRANGEMENT_STRATEGY.md RC1): the rule measured the attack, not the
edit.

Rule here (the one arrange/edit.py already applies to bar edits): every metric at a seam of the COMPOSITE is compared
with the same metric on the UNEDITED take at the same position (the "natural" value), with the bar-edit thresholds of
edit.THRESHOLDS, unchanged (no new or loosened number):
  * loudness_jump_lu (K-weighted 400 ms before / after, the crossfade excluded) <= max(1.5 LU, natural + 1.0 LU)
  * spectral_jump_db (24 bands, 250 ms)                                     <= max(3 dB, natural + 2 dB)
  * chroma_similarity (median CQT chroma, min(4 bars, 6 s))                 >= min(0.6, natural - 0.1)
  * seam_step_ratio: max |x[n+1] - x[n]| over the crossfade (+1 sample) / the same maximum in the original and in the
    repaint over the same span                                              <= 2.0 (a click scores >> 2)
  * fade_level_db: RMS over the crossfade vs sqrt(mean of the two source powers)   |.| <= 3 dB
plus one guard the edge-only test cannot provide (11/12 cue-001 repaints were quieter inside the window, 3/14 by
6-10 dB, B027u):
  * level: |K-weighted loudness of the composite - original| for every measured bar fully inside the window (the whole
    window interior when no bar fits) <= scoring_config.REPAINT_LEVEL_MARGIN_LU (6.95 LU, the frozen WP-25B
    calibration: p95 of the natural bar-to-bar level change of 22 real AI takes, false rejection 4.9 % LOTO).

LIMITATION (calibration B032, qa/evidence/5090/vid/wp25b_calibration): at calibrated margins these guards detect gross
damage only - a 10 dB level drop (99 %) and loud clicks - but NOT a 6 dB drop (0-2 %), a semitone shift (7 %) or a
1/8-beat slip (40 %). PASSING THEM IS NOT PROOF OF MUSICAL CONTINUITY; a repaint that passes still needs independent
listening approval. A candidate that fails any guard is rejected, never kept.
"""
from __future__ import annotations

import numpy as np

from .. import scoring_config as sc
from . import edit as E

GUARDS = ("seam_click", "fade_level", "loudness_jump", "spectral_jump", "chroma_break", "level")
LIMITATION = ("guards catch gross damage only (B032: 10 dB drop / clicks); passing is not proof of musical "
              "continuity - independent listening approval required")


def _r(v, k=4):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def _ctx(sr: int, fade: int, chroma_n: int) -> "E._Ctx":
    return E._Ctx(sr=sr, F=int(fade), G=0, chroma_n=int(chroma_n))


def _seam(orig: np.ndarray, comp: np.ndarray, rep: np.ndarray, sr: int, p_feat: int, x0: int, x1: int,
          ctx) -> tuple[dict, list]:
    """Metrics at one seam. p_feat: the feature 'downbeat' (post window starts here, pre window ends at p_feat - F);
    [x0, x1): the crossfade span."""
    T = E.THRESHOLDS
    met: dict = {}
    n = comp.shape[1]
    r0, r1 = max(0, x0 - 1), min(n, x1 + 1)
    st_c = float(np.max(np.abs(np.diff(comp[:, r0:r1], axis=1)))) if r1 - r0 > 1 else 0.0
    st_o = float(np.max(np.abs(np.diff(orig[:, r0:r1], axis=1)))) if r1 - r0 > 1 else 0.0
    st_r = float(np.max(np.abs(np.diff(rep[:, r0:r1], axis=1)))) if r1 - r0 > 1 else 0.0
    ref = max(st_o, st_r)
    met["seam_step_ratio"] = st_c / ref if ref > 1e-9 else (0.0 if st_c < 1e-9 else float("inf"))
    po, pr = float(np.mean(orig[:, x0:x1] ** 2)), float(np.mean(rep[:, x0:x1] ** 2))
    exp_p = 0.5 * (po + pr)
    met["fade_level_db"] = (10 * np.log10(max(float(np.mean(comp[:, x0:x1] ** 2)), 1e-20) / exp_p)
                            if exp_p > 1e-12 else None)
    jc = E._jumps(E._features_at(comp, p_feat, ctx))
    jn = E._jumps(E._features_at(orig, p_feat, ctx))
    met.update(jc)
    nat = {k: jn[k] for k in ("loudness_jump_lu", "spectral_jump_db", "chroma_similarity")}
    thr = {"seam_step_ratio": T["seam_step_ratio_max"], "fade_level_db": T["fade_level_abs_db_max"],
           "loudness_jump_lu": max(T["loudness_jump_abs_lu"], (nat["loudness_jump_lu"] or 0.0)
                                   + T["loudness_jump_margin_lu"]),
           "spectral_jump_db": max(T["spectral_jump_abs_db"], (nat["spectral_jump_db"] or 0.0)
                                   + T["spectral_jump_margin_db"]),
           "chroma_similarity": (T["chroma_min_similarity"] if nat["chroma_similarity"] is None else
                                 min(T["chroma_min_similarity"], nat["chroma_similarity"] - T["chroma_margin"]))}
    names = {"seam_step_ratio": "seam_click", "fade_level_db": "fade_level", "loudness_jump_lu": "loudness_jump",
             "spectral_jump_db": "spectral_jump", "chroma_similarity": "chroma_break"}
    failed, checks = [], {}
    for k, nm in names.items():
        v = met.get(k)
        if v is None:
            checks[nm] = "not_measured"
            continue
        ok = (v >= thr[k]) if k == "chroma_similarity" else (abs(v) <= thr[k] if k == "fade_level_db"
                                                            else v <= thr[k])
        checks[nm] = "pass" if ok else "fail"
        if not ok:
            failed.append(nm)
    out = {"metrics": {k: _r(v) for k, v in met.items()}, "natural": {k: _r(v) for k, v in nat.items()},
           "thresholds": {k: _r(v) for k, v in thr.items()}, "checks": checks}
    return out, failed


def repaint_continuity(orig, comp, rep, sr: int, a: int, b: int, *, xfade: int,
                       downbeats=None) -> dict:
    """Paired-null continuity check of a repaint composite `comp` = original `orig` with window [a, b) replaced by
    `rep` (all (ch, n) at sr) with `xfade`-sample crossfades inside both edges. Returns
    {"ok", "failed": [guard, ...], "seams": [left, right], "level": {...}, "rule", "limitation"}."""
    orig = np.asarray(orig, dtype=np.float64)
    comp = np.asarray(comp, dtype=np.float64)
    rep = np.asarray(rep, dtype=np.float64)
    if rep.shape[1] < comp.shape[1]:
        rep = np.concatenate([rep, np.zeros((rep.shape[0], comp.shape[1] - rep.shape[1]))], axis=1)
    if rep.shape[0] != comp.shape[0]:
        rep = np.repeat(rep[:1], comp.shape[0], axis=0) if rep.shape[0] == 1 else rep[:comp.shape[0]]
    x = max(1, min(int(xfade), (b - a) // 2))
    db = None if downbeats is None else np.asarray(downbeats, dtype=np.int64)
    bar = None
    if db is not None and db.size >= 2:
        bar = float(np.median(np.diff(db)))
    chroma_n = int(min(E.CHROMA_BARS * bar, E.CHROMA_MAX_S * sr)) if bar else int(E.CHROMA_MAX_S * sr)
    ctx = _ctx(sr, x, chroma_n)
    seams, failed = [], []
    # left seam: crossfade [a, a + x); features: pre ends at a, post starts at a + x
    s_l, f_l = _seam(orig, comp, rep, sr, a + x, a, a + x, ctx)
    # right seam: crossfade [b - x, b); features: pre ends at b - x, post starts at b
    s_r, f_r = _seam(orig, comp, rep, sr, b, b - x, b, ctx)
    for side, s, f in (("left", s_l, f_l), ("right", s_r, f_r)):
        s["side"] = side
        seams.append(s)
        failed += [g for g in f if g not in failed]
    # level inside the window: per measured bar fully inside the interior, else the whole interior
    lo, hi = a + x, b - x
    spans, per = [], "bar"
    if db is not None and db.size >= 2:
        inner = [int(v) for v in db if lo <= v <= hi]
        spans = [(inner[i], inner[i + 1]) for i in range(len(inner) - 1)]
    if not spans and hi - lo > int(0.4 * sr):
        spans, per = [(lo, hi)], "window"
    rows, worst = [], None
    for s0, s1 in spans:
        lc, lo_ = E._loudness(comp, s0, s1, sr), E._loudness(orig, s0, s1, sr)
        if lc is None or lo_ is None:
            continue
        d = lc - lo_
        rows.append({"span": [int(s0), int(s1)], "delta_lu": _r(d, 3)})
        if worst is None or abs(d) > abs(worst):
            worst = d
    margin = float(sc.REPAINT_LEVEL_MARGIN_LU)
    level = {"spans": rows, "worst_delta_lu": _r(worst, 3), "margin_lu": margin,
             "unit": "K-weighted loudness, composite - original", "per": per,
             "check": "not_measured" if worst is None else ("pass" if abs(worst) <= margin else "fail")}
    if level["check"] == "fail":
        failed.append("level")
    return {"ok": not failed, "failed": failed, "seams": seams, "level": level, "rule": sc.REPAINT_SEAM_RULE,
            "limitation": LIMITATION}


def summary(chk: dict) -> dict:
    """Compact form for attempt logs."""
    return {"ok": chk["ok"], "failed": list(chk["failed"]),
            "seams": [{"side": s["side"], "metrics": s["metrics"], "natural": s["natural"], "checks": s["checks"]}
                      for s in chk["seams"]],
            "level_worst_delta_lu": chk["level"]["worst_delta_lu"], "level_margin_lu": chk["level"]["margin_lu"],
            "rule": chk["rule"], "limitation": chk["limitation"]}

