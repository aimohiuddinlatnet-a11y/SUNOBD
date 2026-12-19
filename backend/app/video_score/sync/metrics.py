"""SyncReport: measured (not planned) hit error on the rendered buffer, duration error and audio sanity.

What `error_ms` is (B017 fix): the signed offset (ms) from the hit target to the NEAREST measurable onset of the
buffer the report is computed on - a local maximum of the 20 ms split-window energy ratio that rises at least
TRANSIENT_MIN_DB (onsets.transients_near) - searched over +/-max(250 ms, 3 x tolerance). It is never clamped: a
result can only come from an interior maximum, so nothing is pinned to the window edge (the old refine_onset measure
returned exactly target - 100 ms on sustained music). No onset in the window -> actual_ms / error_ms are None and the
hit says so; it is never counted as honoured.

The report is computed on the buffer it describes and records `sample_rate` + `render` ("final" for the export render,
"preview" for the 24 kHz preview) so a preview report is never mistaken for the export.

Status: HONOURED only when the plan anchored the hit AND the measurement on this buffer confirms an onset within the
hit's tolerance_ms. A planned hit that fails verification is OUT_OF_TOLERANCE or NO_ONSET_MEASURED, with its true
error. Every non-honoured hit carries a typed `reason_code`. max/mean/p95 cover HONOURED hits; `anchored_error`
covers every hit the plan anchored (honoured or not), so a verification failure cannot vanish from the numbers.
JSON-serialisable (`to_json` is canonical: sorted keys, stable rounding).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

from . import as_channels, to_mono
from .onsets import SPLIT_MS, TRANSIENT_MIN_DB, energy_floor, transients_near

MEASURE_SEARCH_MS = 250.0
MEASUREMENT = {"detector": "split-window energy ratio (onsets.transients_near)", "split_ms": SPLIT_MS,
               "min_rise_db": TRANSIENT_MIN_DB, "search_ms": f"max({MEASURE_SEARCH_MS:.0f}, 3 x tolerance_ms)",
               "picks": "nearest onset to the target", "clamped": False}

# typed reasons
R_HONOURED, R_FREE = "", "FREE"
R_MODE, R_MIN_GAP, R_NO_ANCHOR = "MODE_EXCLUDED", "MIN_GAP", "NO_ANCHOR"
R_OUT_OF_TOL, R_NO_ONSET = "OUT_OF_TOLERANCE", "NO_ONSET_MEASURED"


@dataclass
class HitResult:
    hit_id: str
    kind: str
    target_ms: float
    actual_ms: Optional[float]
    error_ms: Optional[float]
    status: str                # HONOURED | OUT_OF_TOLERANCE | NO_ONSET_MEASURED | SYNC_UNREACHABLE | NO_ANCHOR | FREE
    anchor_kind: str = ""      #   | NOT_SELECTED
    planned_error_ms: Optional[float] = None
    detail: str = ""
    reason_code: str = ""      # "" for HONOURED; MODE_EXCLUDED | MIN_GAP | NO_ANCHOR | STRETCH_CAP | SEGMENT_TOO_SHORT
    tolerance_ms: Optional[int] = None   # | CHAIN_CONFLICT | SLEW | DISPLACED | OUT_OF_TOLERANCE | NO_ONSET_MEASURED
    onset_rise_db: Optional[float] = None
    anchor_music_ms: Optional[float] = None
    ratio: Optional[float] = None        # local stretch ratio video/music of the warp at this hit's anchor (1.0 = none)


def measure_onset(y, sr: int, target_s: float, tolerance_ms: float = 40.0, floor: Optional[float] = None,
                  search_ms: Optional[float] = None):
    """(actual_ms, rise_db) of the onset nearest target_s in y, or (None, None) when there is none within the search
    window. Unclamped; see module docstring."""
    mono = to_mono(y)
    w = max(MEASURE_SEARCH_MS, 3.0 * float(tolerance_ms)) if search_ms is None else float(search_ms)
    c = transients_near(mono, sr, target_s, w, floor=energy_floor(mono) if floor is None else floor)
    if not c:
        return None, None
    t, db = min(c, key=lambda x: (abs(x[0] - target_s), -x[1], x[0]))
    return t * 1000.0, db


def measure_actual_ms(y, sr: int, target_s: float, search_ms: float = MEASURE_SEARCH_MS) -> Optional[float]:
    """Backward-compatible wrapper: measured onset (ms) nearest the target, None when there is none."""
    return measure_onset(y, sr, target_s, search_ms=search_ms)[0]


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
    policy: dict = field(default_factory=dict)   # WP-15: config_hash, limits, measured max stretch/slew
    render: str = "final"                  # final (export render) | preview
    duration_error_samples: int = 0        # rendered samples - exact target samples (0 = frame-exact length)
    end_error_ms: Optional[float] = None   # audible end of the render (last sample > -50 dB re peak) - planned end, ms
    hits_within_tolerance: int = 0         # == hits_honoured by definition (kept explicit for the UI / QA)
    hits_anchored: int = 0                 # hits the plan anchored (honoured + failed verification)
    anchored_error: dict = field(default_factory=dict)   # |error| stats over every anchored hit, measured or not
    reasons: dict = field(default_factory=dict)          # reason_code -> count of non-honoured hits
    measurement: dict = field(default_factory=lambda: dict(MEASUREMENT))
    note: str = ("Deterministic DSP result. Synthetic-fixture runs are not evidence of AI music quality; "
                 "no VID row is marked PASS by this report.")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["hits"] = []
        for h in self.hits:
            row = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.__dict__.items()}
            row["target_us"] = int(round(h.target_ms * 1000))           # UI contract (videoScore.ts SyncReport)
            row["achieved_us"] = (int(round(h.actual_ms * 1000)) if h.status == "HONOURED" and h.actual_ms is not None
                                  else None)
            d["hits"].append(row)
        for k in ("max_abs_error_ms", "mean_abs_error_ms", "p95_abs_error_ms", "max_ratio_deviation"):
            d[k] = round(float(d[k]), 3)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def _stats(xs) -> dict:
    return ({"n": len(xs), "max": round(float(np.max(xs)), 3), "mean": round(float(np.mean(xs)), 3),
             "p95": round(float(np.percentile(xs, 95)), 3)} if xs else {"n": 0})


def finalize_stats(rep: SyncReport) -> SyncReport:
    ok = [abs(h.error_ms) for h in rep.hits if h.status == "HONOURED" and h.error_ms is not None]
    rep.hits_honoured = len(ok)
    rep.hits_within_tolerance = len(ok)
    rep.hits_total = len(rep.hits)
    if ok:
        rep.max_abs_error_ms = float(np.max(ok))
        rep.mean_abs_error_ms = float(np.mean(ok))
        rep.p95_abs_error_ms = float(np.percentile(ok, 95))
    anchored = [h for h in rep.hits if h.status in ("HONOURED", R_OUT_OF_TOL, R_NO_ONSET)]
    rep.hits_anchored = len(anchored)
    rep.anchored_error = {**_stats([abs(h.error_ms) for h in anchored if h.error_ms is not None]),
                          "unmeasured": sum(1 for h in anchored if h.error_ms is None)}
    rc: dict = {}
    for h in rep.hits:
        if h.status != "HONOURED":
            rc[h.reason_code or h.status] = rc.get(h.reason_code or h.status, 0) + 1
    rep.reasons = dict(sorted(rc.items()))
    return rep
