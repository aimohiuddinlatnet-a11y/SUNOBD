"""REF-011 originality review: a local, CPU-only similarity check between a generated take and reference / library audio.

Method (no model, no network, nothing stored): a time series of 12-bin chroma (harmony + melody contour) and an onset
strength envelope (rhythm) are computed per recording. The candidate is slid over the other recording at every time lag
and at all 12 transpositions (a transposed copy is still a copy); the best normalised chroma agreement and the onset
agreement at that alignment are combined into one 0..1 score. A score at or above the threshold is "flagged".
The fingerprints live in an in-memory cache only (never written to disk); a result carries numbers, not audio.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import analysis

SR = analysis.ANALYSIS_SR
HOP = 2048                       # 0.093 s per frame at 22.05 kHz
FPS = SR / HOP
MAX_SECONDS = 240                # longer audio is cut: bounds CPU time
MIN_SECONDS = 6.0
MIN_OVERLAP_SEC = 6.0
DEFAULT_THRESHOLD = 0.60
_cache: dict[tuple, dict] = {}
_CACHE_MAX = 128
_lock = threading.Lock()


class SimilarityError(ValueError):
    pass


def fingerprint(y: np.ndarray, sr: int = SR) -> dict:
    import librosa
    y = np.asarray(y, dtype=np.float32)[: MAX_SECONDS * sr]
    if y.size / sr < MIN_SECONDS:
        raise SimilarityError(f"audio too short for a similarity check ({y.size / sr:.1f}s; need {MIN_SECONDS:.0f}s)")
    peak = float(np.max(np.abs(y)))
    if peak < 1e-4:
        raise SimilarityError("audio is silent")
    y = y / peak
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP, n_chroma=12, fmin=librosa.note_to_hz("C2"))
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    n = min(chroma.shape[1], onset.size)
    return {"chroma": chroma[:, :n].astype(np.float32), "onset": onset[:n].astype(np.float32), "duration": y.size / sr}


def _prep(chroma: np.ndarray) -> np.ndarray:
    c = chroma - chroma.mean(axis=1, keepdims=True)          # remove the track's long-term key colour
    nrm = np.linalg.norm(c, axis=0, keepdims=True)
    return c / np.maximum(nrm, 1e-6)


def _xcorr_all_shifts(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """out[s, lag] = sum_t sum_k A[k, t] * B[(k+s)%12, t+lag] for lag in -(Ta-1)..(Tb-1)."""
    Ta, Tb = A.shape[1], B.shape[1]
    L = 1
    while L < Ta + Tb:
        L *= 2
    FA = np.fft.rfft(A, L, axis=1)
    FB = np.fft.rfft(B, L, axis=1)
    out = np.zeros((12, Ta + Tb - 1), dtype=np.float64)
    for s in range(12):
        acc = np.conj(FA) * np.roll(FB, -s, axis=0)
        r = np.fft.irfft(acc.sum(axis=0), L)
        out[s] = np.concatenate([r[L - (Ta - 1):], r[:Tb]])
    return out


STRETCHES = (0.85, 0.92, 1.0, 1.09, 1.18)   # B is also tried played slower / faster by up to ~18% (tempo-changed copies)


def _stretch(fp: dict, rate: float) -> dict:
    if rate == 1.0:
        return fp
    n = fp["chroma"].shape[1]
    m = int(round(n / rate))
    src = np.linspace(0, n - 1, m)
    ch = np.stack([np.interp(src, np.arange(n), fp["chroma"][k]) for k in range(12)]).astype(np.float32)
    on = np.interp(src, np.arange(n), fp["onset"]).astype(np.float32)
    return {"chroma": ch, "onset": on, "duration": fp["duration"] / rate}


def compare(fa: dict, fb: dict, min_overlap_sec: float = MIN_OVERLAP_SEC) -> dict:
    """Best similarity of A (candidate) against B over time lag, 12 transpositions and +-18% tempo."""
    best = None
    for r in STRETCHES:
        res = _compare_once(fa, _stretch(fb, r), min_overlap_sec)
        res["tempo_ratio"] = r
        if best is None or res["score"] > best["score"]:
            best = res
    return best


def _compare_once(fa: dict, fb: dict, min_overlap_sec: float = MIN_OVERLAP_SEC) -> dict:
    A, B = _prep(fa["chroma"]), _prep(fb["chroma"])
    Ta, Tb = A.shape[1], B.shape[1]
    min_ov = int(min(min_overlap_sec * FPS, 0.5 * min(Ta, Tb)))
    min_ov = max(min_ov, 8)
    X = _xcorr_all_shifts(A, B)
    lags = np.arange(-(Ta - 1), Tb)
    overlap = np.minimum(Ta - np.maximum(0, -lags), Tb - np.maximum(0, lags))
    ok = overlap >= min_ov
    if not ok.any():
        raise SimilarityError("recordings are too short to overlap")
    M = np.where(ok[None, :], X / np.maximum(overlap, 1)[None, :], -1.0)
    s, i = np.unravel_index(int(np.argmax(M)), M.shape)
    chroma_score = float(max(0.0, M[s, i]))
    lag = int(lags[i])
    # rhythm agreement at the same alignment (transposition does not move onsets)
    oa, ob = fa["onset"], fb["onset"]
    a0, b0 = max(0, -lag), max(0, lag)
    n = int(overlap[i])
    sa, sb = oa[a0:a0 + n], ob[b0:b0 + n]
    if sa.size > 4 and sa.std() > 1e-6 and sb.std() > 1e-6:
        onset_score = float(max(0.0, np.corrcoef(sa, sb)[0, 1]))
    else:
        onset_score = 0.0
    score = 0.7 * chroma_score + 0.3 * onset_score
    return {"score": round(score, 4), "chroma": round(chroma_score, 4), "rhythm": round(onset_score, 4),
            "transpose_semitones": int(s), "offset_sec": round(lag / FPS, 2),
            "overlap_sec": round(n / FPS, 1)}


def fingerprint_file(path: Path) -> dict:
    """Fingerprint of an audio file, cached in memory per (path, mtime, size)."""
    st = Path(path).stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _lock:
        if key in _cache:
            return _cache[key]
    data = Path(path).read_bytes()
    try:
        y, sr = analysis.decode_audio(data, Path(path).suffix.lower() or ".wav")
    except analysis.AnalysisError as e:
        raise SimilarityError(str(e)) from e
    fp = fingerprint(y, sr)
    with _lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
        _cache[key] = fp
    return fp


# ------------------------------------------------------------------ persisted threshold + review state
def _dir() -> Path:
    from .. import db
    d = Path(db.DATA_DIR) / "originality_reviews"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_threshold() -> float:
    p = _dir() / "config.json"
    try:
        v = float(json.loads(p.read_text(encoding="utf-8"))["threshold"])
        if 0.05 <= v <= 0.99:
            return v
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT_THRESHOLD


def set_threshold(v: float) -> float:
    if not (isinstance(v, (int, float)) and 0.05 <= float(v) <= 0.99):
        raise SimilarityError("threshold must be between 0.05 and 0.99")
    p = _dir() / "config.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"threshold": float(v), "updated_at": _now()}), encoding="utf-8")
    os.replace(tmp, p)
    return float(v)


def _rpath(rid: str) -> Path:
    if not isinstance(rid, str) or not rid.replace("-", "").isalnum() or len(rid) > 40:
        raise SimilarityError("invalid review id")
    return _dir() / f"rv-{rid}.json"


def save_review(candidate_track_id: int, results: list[dict], threshold: float, skipped: list[dict]) -> dict:
    import uuid
    rid = uuid.uuid4().hex[:16]
    top = max((r["score"] for r in results), default=0.0)
    rec = {"id": rid, "candidate_track_id": candidate_track_id, "threshold": threshold, "top_score": top,
           "flagged": top >= threshold, "results": sorted(results, key=lambda r: -r["score"]), "skipped": skipped,
           "decision": "pending", "decision_note": "", "created_at": _now(), "decided_at": None,
           "method": "chroma+onset cross-correlation, 12 transpositions, all lags; CPU local"}
    p = _rpath(rid)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return rec


def get_review(rid: str) -> dict:
    p = _rpath(rid)
    if not p.exists():
        raise SimilarityError("review not found")
    return json.loads(p.read_text(encoding="utf-8"))


def list_reviews(track_id: Optional[int] = None) -> list[dict]:
    out = []
    for p in sorted(_dir().glob("rv-*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if track_id is None or r.get("candidate_track_id") == track_id:
            out.append(r)
    return out


def decide(rid: str, decision: str, note: str = "") -> dict:
    if decision not in ("accept", "regenerate"):
        raise SimilarityError("decision must be 'accept' or 'regenerate'")
    r = get_review(rid)
    r["decision"] = decision
    r["decision_note"] = (note or "")[:500]
    r["decided_at"] = _now()
    p = _rpath(rid)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return r
