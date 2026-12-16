"""SyncReport: measured (not planned) hit error on the rendered buffer, duration error and audio sanity.

`actual_ms` is found by re-running the onset refiner on the RENDERED audio near the target. Statistics (max / mean /
p95 of |error|) cover HONOURED hits; unreachable or unselected hits are listed with their true measured error and
never hidden. JSON-serialisable (`to_json` is canonical: sorted keys, stable rounding).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

from . import as_channels, to_mono
from .onsets import refine_onset


@dataclass
class HitResult:
    hit_id: str
    kind: str
    target_ms: float
    actual_ms: Optional[float]
    error_ms: Optional[float]
    status: str                # HONOURED | SYNC_UNREACHABLE | NO_ANCHOR | FREE | NOT_SELECTED
    anchor_kind: str = ""
    planned_error_ms: Optional[float] = None
    detail: str = ""


def measure_actual_ms(y, sr: int, target_s: float, search_ms: float = 100.0) -> Optional[float]:
    """Rendered onset nearest the target: +/-search_ms first, then widened to 4x so a missed hit still shows its true
    (large) error instead of 'unknown'."""
    mono = to_mono(y)
    t = refine_onset(mono, sr, target_s, search_ms)
    if t is None:
        t = refine_onset(mono, sr, target_s, search_ms * 4)
    return None if t is None else t * 1000.0


def audio_sanity(y, sr: int) -> dict:
    a = as_channels(y)
    nan = int(np.count_nonzero(~np.isfinite(a)))
    a0 = np.nan_to_num(a)
    peak = float(np.abs(a0).max()) if a0.size else 0.0
    tp = float(np.abs(resample_poly(a0, 4, 1, axis=1)).max()) if a0.size else 0.0
    db = lambda x: float(20 * np.log10(max(x, 1e-12)))
    return {"nan_count": nan, "clip_samples": int(np.count_nonzero(np.abs(a0) >= 1.0)), "peak": round(peak, 6),
            "peak_dbfs": round(db(peak), 3), "true_peak_dbtp": round(db(tp), 3),
            "ok": nan == 0 and peak < 1.0 and tp < 1.2}


@dataclass
class SyncReport:
    mode: str
    sample_rate: int
    fps: str
    hits: list = field(default_factory=list)
    max_abs_error_ms: float = 0.0
    mean_abs_error_ms: float = 0.0
    p95_abs_error_ms: float = 0.0
    hits_honoured: int = 0
    hits_total: int = 0
    unreachable: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    duration: dict = field(default_factory=dict)
    ending: dict = field(default_factory=dict)
    audio: dict = field(default_factory=dict)
    max_ratio_deviation: float = 0.0
    note: str = ("Deterministic DSP result. Synthetic-fixture runs are not evidence of AI music quality; "
                 "no VID row is marked PASS by this report.")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["hits"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.__dict__.items()}
                     for h in self.hits]
        for k in ("max_abs_error_ms", "mean_abs_error_ms", "p95_abs_error_ms", "max_ratio_deviation"):
            d[k] = round(float(d[k]), 3)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def finalize_stats(rep: SyncReport) -> SyncReport:
    ok = [abs(h.error_ms) for h in rep.hits if h.status == "HONOURED" and h.error_ms is not None]
    rep.hits_honoured = len(ok)
    rep.hits_total = len(rep.hits)
    if ok:
        rep.max_abs_error_ms = float(np.max(ok))
        rep.mean_abs_error_ms = float(np.mean(ok))
        rep.p95_abs_error_ms = float(np.percentile(ok, 95))
    return rep
