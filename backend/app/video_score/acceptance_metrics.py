"""VID-114 / VID-115 / VID-117 acceptance quantities: every candidate interpretation, selectable, always labelled.

The register rows say "scene sync p95 <= 60 ms" / "climax within 250 ms of target" / "p95 hit error reported" without
saying WHICH hits enter the percentile.  The three candidates differ enormously on the same render (AD30 fixture:
0.031 ms / 0.031 ms / 209 ms), so none is chosen silently.  ``P95_QUANTITY`` is the owner's one-line switch; every call
can also pass ``quantity=`` and ``evaluate_*`` always returns ALL candidates next to the selected one.

  honoured     p95 |error| over hits the render honoured (status HONOURED).  Flatters: hits that were dropped or
               missed are not in the sample, so it must be read together with ``coverage``.
  anchored     p95 over hits the planner anchored (HONOURED + OUT_OF_TOLERANCE + NO_ONSET_MEASURED) with a measured
               error.  Counts anchored hits that missed.
  all_measured p95 over EVERY hit that has a measured error, including NO_ANCHOR / MIN_GAP / unreachable ones (the
               distance between the video event and the nearest music event that was actually rendered).  Strictest.

Coverage (honoured / total) is always reported; no quantity hides it.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

P95_QUANTITY = "all_measured"          # <-- owner's one-line switch: honoured | anchored | all_measured
QUANTITIES = ("honoured", "anchored", "all_measured")
_ANCHORED = {"HONOURED", "OUT_OF_TOLERANCE", "NO_ONSET_MEASURED"}
SCENE_SYNC_P95_LIMIT_MS = 60.0         # VID-114
CLIMAX_WINDOW_MS = 250.0               # VID-115


def _hits(report) -> list[dict]:
    return list((report or {}).get("hits") or [])


def _sel(hits: Iterable[dict], quantity: str) -> list[float]:
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    out = []
    for h in hits:
        e = h.get("error_ms")
        if e is None:
            continue
        st = h.get("status")
        if quantity == "honoured" and st != "HONOURED":
            continue
        if quantity == "anchored" and st not in _ANCHORED:
            continue
        out.append(abs(float(e)))
    return out


def p95_quantities(report, kinds: Optional[Iterable[str]] = None) -> dict:
    """{quantity: {n, p95, max}} for every candidate, optionally restricted to hit ``kinds``."""
    hs = [h for h in _hits(report) if kinds is None or h.get("kind") in set(kinds)]
    res = {}
    for q in QUANTITIES:
        v = _sel(hs, q)
        res[q] = {"n": len(v), "p95": round(float(np.percentile(v, 95)), 3) if v else None,
                  "max": round(float(max(v)), 3) if v else None}
    return res


def coverage(report) -> dict:
    hs = _hits(report)
    ok = sum(1 for h in hs if h.get("status") == "HONOURED")
    return {"hits_total": len(hs), "hits_honoured": ok, "coverage": round(ok / len(hs), 4) if hs else None}


def evaluate_scene_sync_p95(report, *, quantity: Optional[str] = None, limit_ms: float = SCENE_SYNC_P95_LIMIT_MS) -> dict:
    """VID-114: selected quantity <= limit.  ``selected_passes`` is None when the sample is empty (nothing measured)."""
    q = quantity or P95_QUANTITY
    if q not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    allq = p95_quantities(report)
    sel = allq[q]["p95"]
    return {"row": "VID-114", "selected_quantity": q, "limit_ms": limit_ms, "selected_p95_ms": sel,
            "selected_passes": (None if sel is None else sel <= limit_ms),
            "all_quantities": {k: {**v, "passes": (None if v["p95"] is None else v["p95"] <= limit_ms)} for k, v in allq.items()},
            **coverage(report)}


def evaluate_climax(report, *, window_ms: float = CLIMAX_WINDOW_MS, require_honoured: bool = False) -> dict:
    """VID-115: |measured error| of every ``climax`` hit <= window.  ``require_honoured=False`` (candidate A) uses the
    measured distance whatever the render status; ``True`` (candidate B) additionally requires status HONOURED."""
    cl = [h for h in _hits(report) if h.get("kind") == "climax"]
    rows = []
    for h in cl:
        e = h.get("error_ms")
        near = e is not None and abs(float(e)) <= window_ms
        rows.append({"id": h.get("id"), "status": h.get("status"), "error_ms": e, "within_window": near,
                     "passes": bool(near and (h.get("status") == "HONOURED" or not require_honoured))})
    return {"row": "VID-115", "window_ms": window_ms, "require_honoured": require_honoured, "climax_hits": rows,
            "passes": (None if not rows else all(r["passes"] for r in rows))}


def evaluate_long_form(report, *, quantity: Optional[str] = None) -> dict:
    """VID-117: p95 reported (all candidates) + duration error samples; no pass/fail on the p95 itself because the
    register only asks for it to be reported."""
    q = quantity or P95_QUANTITY
    if q not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    allq = p95_quantities(report)
    return {"row": "VID-117", "selected_quantity": q, "selected_p95_ms": allq[q]["p95"], "all_quantities": allq,
            "duration_error_samples": (report or {}).get("duration_error_samples",
                                                          ((report or {}).get("duration") or {}).get("error_samples")),
            **coverage(report)}


# ----------------------------------------------------------------------------------------------- VID-119 single arc
SINGLE_ARC_INTERPRETATION = "one_arc_roles"      # <-- owner's one-line switch: one_cue | one_arc_roles
SINGLE_ARC_INTERPRETATIONS = ("one_cue", "one_arc_roles")
_ARC_ORDER = {"intro": 0, "ambient": 1, "build": 1, "climax": 2, "release": 3, "outro": 4}
FLAT_RANGE = 0.05                      # intensity curve max-min below this = "no dynamics" (the climax position is arbitrary)


def evaluate_single_arc(cues: list[dict], hits: list[dict], curve=(), *, interpretation: Optional[str] = None) -> dict:
    """VID-119 "single-arc cue sheet", both candidate readings, always labelled.

    one_cue        the sheet is exactly ONE cue (no structure at all).
    one_arc_roles  the cue roles never go backwards through intro -> build/ambient -> climax -> release -> outro, there is
                   at most ONE climax cue and at most ONE climax hit (one build/peak/release arc, no second peak).
    ``flat_intensity`` says the curve had no dynamics, in which case any drafted climax position is arbitrary (it is
    reported, never hidden)."""
    interp = interpretation or SINGLE_ARC_INTERPRETATION
    if interp not in SINGLE_ARC_INTERPRETATIONS:
        raise ValueError(f"interpretation must be one of {SINGLE_ARC_INTERPRETATIONS}")
    roles = [c.get("role") for c in sorted(cues, key=lambda c: c.get("start_us", 0))]
    order = [_ARC_ORDER.get(r, 1) for r in roles]
    monotone = all(a <= b for a, b in zip(order, order[1:]))
    n_climax_cues = sum(1 for r in roles if r == "climax")
    n_climax_hits = sum(1 for h in hits if h.get("kind") == "climax")
    cands = {"one_cue": len(cues) == 1,
             "one_arc_roles": bool(monotone and n_climax_cues <= 1 and n_climax_hits <= 1)}
    flat = (max(curve) - min(curve) < FLAT_RANGE) if len(curve) else None
    return {"row": "VID-119", "interpretation": interp, "passes": cands[interp], "candidates": cands, "cues": len(cues),
            "roles": roles, "climax_cues": n_climax_cues, "climax_hits": n_climax_hits, "flat_intensity": flat}
