"""WP-21 arrangement report, persistence and export gate (docs/VID_ARRANGEMENT_API.md).

* `vs_arrangement` table (create-if-not-exists on the shared SQLite, additive; same pattern as jobs.vs_job): one row
  per arrangement run (kind arrange | correct) with the grid plans, the report JSON, the revision it was verified on
  and the app-owned directory of its artifacts (accent stem, per-cue states). Paths never leave the server.
* `final_hits`: the CLAIM. Every hit is measured on the actual project render (export path, 48 kHz) with the WP-13
  detector, independent of the planner and of the cue-level ladder, AND with the WP-24 conservative mix criterion
  (arrange/confirm.py). HONOURED needs both. A WP-13 event (or a placed accent) that the mix criterion does not confirm
  is PLACED_NOT_VERIFIED (reason ACCENT_INAUDIBLE_IN_MIX for accents, NO_CONFIRMED_EVENT otherwise) and is NOT counted
  as honoured; a hit the ladder honoured that does not measure within tolerance on the render is
  UNRESOLVED / VERIFY_OUT_OF_TOLERANCE.
* `export_gate`: unresolved mandatory hits block export (409 ARRANGEMENT_CONFLICT) unless the caller explicitly
  accepts them (audited, actor + author recorded; the report then says USER_ACCEPTED_UNRESOLVED and coverage still
  counts them as not honoured). A project with mandatory hits and no arrangement verified on its CURRENT revision is
  treated as unresolved (reason NOT_ARRANGED): nothing was measured, so nothing is claimed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ... import db
from .. import scoring_config as sc
from .. import store
from ..sync.events import detect_events, nearest_event
from . import confirm as CF
from .arranger import (ACCENT_AI, ACCENT_SYNTH, EXCLUDED_BY_MODE, HONOURED, PLACED_NOT_VERIFIED, R_ACCENT_INAUDIBLE,
                       R_EXCLUDED, R_NO_CONFIRMED, R_NOT_TARGETED, R_VERIFY, UNRESOLVED, USER_ACCEPTED_UNRESOLVED,
                       HitSpec)

REPORT_SCHEMA_VERSION = 1
_DDL = """CREATE TABLE IF NOT EXISTS vs_arrangement (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, revision_id TEXT NOT NULL, parent_id TEXT, job_id TEXT,
    kind TEXT NOT NULL, status TEXT NOT NULL, mode TEXT NOT NULL, config_hash TEXT NOT NULL,
    plan_json TEXT NOT NULL DEFAULT '{}', report_json TEXT NOT NULL DEFAULT '{}', dir TEXT NOT NULL,
    created_at TEXT NOT NULL)"""
_ready_for: Optional[int] = None


def conn():
    global _ready_for
    c = store.conn()
    if _ready_for != id(c):
        with db._lock:
            c.execute(_DDL)
            c.execute("CREATE INDEX IF NOT EXISTS vs_arrangement_project ON vs_arrangement (project_id, created_at)")
            c.commit()
        _ready_for = id(c)
    return c


def _row(r, include_dir: bool = False) -> dict:
    d = {"id": r["id"], "project_id": r["project_id"], "revision_id": r["revision_id"], "parent_id": r["parent_id"],
         "job_id": r["job_id"], "kind": r["kind"], "status": r["status"], "mode": r["mode"],
         "config_hash": r["config_hash"], "plan": json.loads(r["plan_json"]), "report": json.loads(r["report_json"]),
         "created_at": r["created_at"]}
    if include_dir:
        d["dir"] = r["dir"]
    return d


def save_record(*, arr_id: str, project_id: str, revision_id: str, parent_id: Optional[str], job_id: Optional[str],
                kind: str, status: str, mode: str, plan: dict, report: dict, directory: Path) -> dict:
    conn()
    with store.transaction() as c:
        c.execute("INSERT INTO vs_arrangement (id, project_id, revision_id, parent_id, job_id, kind, status, mode,"
                  " config_hash, plan_json, report_json, dir, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (arr_id, project_id, revision_id, parent_id, job_id, kind, status, mode, sc.config_hash(),
                   json.dumps(plan, sort_keys=True, default=str), json.dumps(report, sort_keys=True, default=str),
                   str(directory), store.now_iso()))
        store.audit(c, "arranger", f"vs.arrangement.{kind}", arr_id, {"project_id": project_id, "status": status,
                                                                      "revision_id": revision_id})
    return get_record(arr_id)  # type: ignore[return-value]


def update_record(arr_id: str, *, status: Optional[str] = None, report: Optional[dict] = None) -> dict:
    conn()
    with store.transaction() as c:
        if status is not None:
            c.execute("UPDATE vs_arrangement SET status=? WHERE id=?", (status, arr_id))
        if report is not None:
            c.execute("UPDATE vs_arrangement SET report_json=? WHERE id=?",
                      (json.dumps(report, sort_keys=True, default=str), arr_id))
    return get_record(arr_id)  # type: ignore[return-value]


def get_record(arr_id: str, include_dir: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_arrangement WHERE id=?", (arr_id,)).fetchone()
    return _row(r, include_dir) if r else None


def latest_record(project_id: str, include_dir: bool = False, status: Optional[str] = "done") -> Optional[dict]:
    q = "SELECT * FROM vs_arrangement WHERE project_id=?" + (" AND status=?" if status else "") + \
        " ORDER BY created_at DESC, rowid DESC LIMIT 1"
    with db._lock:
        r = conn().execute(q, (project_id, status) if status else (project_id,)).fetchone()
    return _row(r, include_dir) if r else None


def current_record(project_id: str, include_dir: bool = False) -> Optional[dict]:
    """The latest finished arrangement verified on the project's CURRENT revision (None when stale / absent)."""
    from .. import revisions
    rec = latest_record(project_id, include_dir)
    if rec is None:
        return None
    return rec if rec["revision_id"] == revisions.current(project_id)["revision_id"] else None


# ----------------------------------------------------------------------------------------------- final measurement
def _mono(audio) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 and a.shape[0] > a.shape[1] else (a.mean(axis=0) if a.ndim == 2 else a)


def final_hits(audio: np.ndarray, sr: int, specs: Sequence[HitSpec], cue_out: dict, *, mode: str, fps: float,
               baseline: dict, alternatives: dict, cue_start_us: dict, missing_cues: Sequence[str] = ()) -> list:
    """HitOutcome rows measured on the FINAL render `audio` ((n, ch) or (ch, n)) at its sample rate: WP-13 event AND
    the WP-24 conservative mix criterion (same event) -> HONOURED; WP-13 event or placed accent not confirmed ->
    PLACED_NOT_VERIFIED; otherwise UNRESOLVED (typed)."""
    pol = sc.policy_for(mode)
    mono = _mono(audio)
    events = detect_events(mono, sr, track_beats=False).events
    frame_ms = 1000.0 / fps
    rows = []
    for h in sorted(specs, key=lambda x: (x.target_us, x.id)):
        t = h.target_us / 1e6
        tgt = int(round(t * sr))
        e = nearest_event(events, t, h.tolerance_ms, min_confidence=pol.min_hit_confidence)
        near = nearest_event(events, t, 250.0, min_confidence=0.3)
        co = cue_out.get(h.id) or {}
        step_status = co.get("step_status")
        step_method = co.get("method")
        accent_step = step_method in (ACCENT_SYNTH, ACCENT_AI)
        conf = None
        if h.cue_id not in set(missing_cues) and 0 <= tgt < mono.size:
            # an inserted accent must also not be below the surrounding music (B029, confirm.py check 5)
            conf = CF.confirm_hit(None, sr, tgt, h.tolerance_ms, mono=mono,
                                  ref_sample=None if e is None else int(e.sample), accent=accent_step)
        confirmed = bool(e is not None and conf is not None and conf.confirmed)
        detail = None
        if h.cue_id in set(missing_cues):
            status, method, reason = UNRESOLVED, None, "NO_TAKE"
        elif not h.in_scope:
            status, method, reason = EXCLUDED_BY_MODE, None, R_EXCLUDED
        elif confirmed:
            status, method = HONOURED, step_method or "NATIVE"
            reason = None
            if step_status != HONOURED:
                detail = "measured only on the final render (the cue-level ladder had not honoured it)"
        elif e is not None or step_status == PLACED_NOT_VERIFIED:
            # something is there (a WP-13 event, or a placed accent) but the conservative mix criterion does not
            # confirm it: never counted as honoured
            status = PLACED_NOT_VERIFIED
            method = step_method if step_status in (HONOURED, PLACED_NOT_VERIFIED) else None
            reason = R_ACCENT_INAUDIBLE if accent_step else R_NO_CONFIRMED
            detail = (f"{reason}: " + ("no WP-13 event within tolerance" if e is None else
                                       f"WP-13 event at {round((e.sample / sr - t) * 1000.0, 3)} ms") +
                      f"; mix criterion: {None if conf is None else conf.reason}")
        elif h.hit_class == "optional":
            status, method, reason = UNRESOLVED, None, R_NOT_TARGETED
        elif step_status == HONOURED:
            status, method, reason = UNRESOLVED, None, R_VERIFY
        else:
            status, method, reason = UNRESOLVED, None, co.get("reason_code") or "NO_CONFIDENT_EVENT"
        if status == UNRESOLVED and detail is None:
            detail = co.get("detail")
        err = None if e is None else (e.sample / sr - t) * 1000.0
        ok = status == HONOURED
        row = {"hit_id": h.id, "cue_id": h.cue_id, "hit_class": h.hit_class,
               "class_source": getattr(h, "class_source", "default"), "kind": h.kind,
               "target_us": h.target_us, "tolerance_ms": round(h.tolerance_ms, 3),
               "tolerance_hit_ms": h.tolerance_hit_ms, "tolerance_policy_ms": round(h.tolerance_policy_ms, 3),
               "min_confidence": pol.min_hit_confidence, "status": status, "method": method,
               "measured_us": None if e is None else int(round(e.sample / sr * 1e6)),
               "error_ms": None if err is None else round(err, 3),
               "error_frames": None if err is None else round(err / frame_ms, 4),
               "within_tolerance": ok, "wp13_within_tolerance": e is not None,
               "event_confidence": None if e is None else round(e.confidence, 4),
               "mix_confirmation": None if conf is None else conf.to_dict(sr),
               "reason_code": reason, "detail": detail,
               "nearest_event_ms": None if near is None else round((near.sample / sr - t) * 1000.0, 3),
               "step": {"status": step_status, "method": step_method,
                        "measured_us": None if co.get("step_sample") is None else
                        int(round(cue_start_us.get(h.cue_id, 0) + co["step_sample"] / sc.POLICY_SAMPLE_RATE * 1e6))},
               "attempts": co.get("attempts", []), "alternatives": alternatives.get(h.id, []),
               "baseline": baseline.get(h.id), "accent_ok": h.accent_ok, "config_hash": sc.config_hash()}
        rows.append(row)
    return rows


def unverified_alternatives(row: dict, mode: str) -> list:
    """Arranger suggestions for a PLACED_NOT_VERIFIED hit (never auto-applied; louder accents only by user choice)."""
    out = []
    if row.get("reason_code") == R_ACCENT_INAUDIBLE:
        out.append({"source": "arranger", "kind": "ACCENT_AT_MUSICAL_CAP",
                    "description": f"the accent was raised to the musical cap ({sc.ACCENT_MAX_OVER_MUSIC_DB:g} dB over "
                                   f"the local music, peak ceiling {sc.ACCENT_PEAK_CEILING:g}) without being "
                                   "confirmed in the mix; a louder accent would be distracting and is not inserted "
                                   "automatically"})
    strategies = ["warp", "bar_edit", "repaint"] + (["accent"] if row.get("accent_ok") else [])
    if mode != "emotional":
        out.append({"source": "arranger", "kind": "REQUEST_CORRECTION", "strategies": strategies,
                    "description": "POST /projects/{id}/hits/{hit_id}/correct (e.g. repaint the bar around the hit)"})
    if row.get("nearest_event_ms") is not None and abs(row["nearest_event_ms"]) > row.get("tolerance_ms", 0):
        out.append({"source": "arranger", "kind": "ALT_MOVE_HIT", "offset_ms": row["nearest_event_ms"],
                    "description": "a musical event exists at this offset (outside the tolerance): moving the hit is "
                                   "a user decision"})
    if row.get("hit_class") == "mandatory":
        out.append({"source": "arranger", "kind": "ACCEPT_UNRESOLVED",
                    "description": "export with accept_unresolved (audited); coverage still counts it as not honoured"})
    return out


def chance_level(audio: np.ndarray, sr: int, tol_ms: float, min_conf: float, confirm: bool = False) -> dict:
    """Fraction of deterministic random positions of the same render that have a confident event within tol_ms
    (WP-13), and (confirm=True) the fraction the WP-24 mix criterion would confirm."""
    mono = _mono(audio)
    ev = np.asarray(sorted(e.sample for e in detect_events(mono, sr, track_beats=False).events
                           if e.confidence >= min_conf), dtype=np.int64)
    n = mono.size
    if n < sr or ev.size == 0:
        return {"positions": 0, "p_event_within_tolerance": 0.0, "tolerance_ms": tol_ms}
    rng = np.random.default_rng(1217)
    pos = rng.integers(int(0.05 * sr), n - int(0.05 * sr), size=sc.CHANCE_POSITIONS)
    tol = tol_ms / 1000 * sr
    idx = np.clip(np.searchsorted(ev, pos), 1, max(1, ev.size - 1))
    d = np.minimum(np.abs(ev[np.clip(idx - 1, 0, ev.size - 1)] - pos), np.abs(ev[np.clip(idx, 0, ev.size - 1)] - pos))
    out = {"positions": int(pos.size), "p_event_within_tolerance": round(float(np.mean(d <= tol)), 4),
           "tolerance_ms": round(tol_ms, 3), "min_confidence": min_conf}
    if confirm:
        out["confirm"] = CF.chance_level(mono, sr, tol_ms)
    return out


def aggregates(rows: Sequence[dict], mode: str, verifier: Optional[dict] = None) -> dict:
    """Arrangement aggregates. Existing field names are kept. Priority 4 (WP-26): coverage, accuracy, missing events
    and backend / verifier disagreements are SEPARATE fields, never combined into one score: a good median error over
    the verified events cannot change any coverage or missing-event field (it is computed from HONOURED rows only and
    says so in `median_error_basis`). `verifier` (optional): an independent verifier JSON (scripts/vid_sync_verify.py
    shape: {"hits": [{"id", "event_ms", "error_ms", "within_declared_tol"}]}); without it the disagreement fields are
    None ("not measured in-backend"), never 0."""
    scope = [r for r in rows if r["status"] != EXCLUDED_BY_MODE]
    mand = [r for r in scope if r["hit_class"] == "mandatory"]
    elig = [r for r in scope if r["hit_class"] in ("mandatory", "preferred")]
    opt = [r for r in scope if r["hit_class"] == "optional"]
    errs = [abs(r["error_ms"]) for r in elig if r["status"] == HONOURED and r["error_ms"] is not None]
    merr = [abs(r["error_ms"]) for r in mand if r["status"] == HONOURED and r["error_ms"] is not None]

    def pct(a, b):
        return None if b == 0 else round(100.0 * a / b, 2)
    mh = sum(1 for r in mand if r["status"] == HONOURED)
    eh = sum(1 for r in elig if r["status"] == HONOURED)
    out = {"mandatory_total": len(mand), "mandatory_honoured": mh, "mandatory_coverage_pct": pct(mh, len(mand)),
           "mandatory_unresolved": [r["hit_id"] for r in mand if r["status"] != HONOURED],
           "eligible_total": len(elig), "eligible_honoured": eh, "eligible_coverage_pct": pct(eh, len(elig)),
           "optional_total": len(opt), "optional_honoured": sum(1 for r in opt if r["status"] == HONOURED),
           "excluded_by_mode": sum(1 for r in rows if r["status"] == EXCLUDED_BY_MODE),
           "median_abs_error_ms": None if not errs else round(float(np.median(errs)), 3),
           "p95_abs_error_ms": None if not errs else round(float(np.percentile(errs, 95)), 3),
           "max_mandatory_abs_error_ms": None if not merr else round(max(merr), 3),
           "placed_not_verified": [r["hit_id"] for r in scope if r["status"] == PLACED_NOT_VERIFIED],
           "honoured_rule": "WP-13 event AND WP-24 mix criterion on the final render",
           "methods": {m: sum(1 for r in scope if r["status"] == HONOURED and r["method"] == m)
                       for m in ("NATIVE", "WARP", "BAR_EDIT", "ACCENT_SYNTH", "ACCENT_AI", "REPAINT")},
           "hit_numbers_informational_only": mode == "emotional"}
    out.update(separate_metrics(rows, verifier))
    return out


def separate_metrics(rows: Sequence[dict], verifier: Optional[dict] = None) -> dict:
    """The six Priority-4 metrics as distinct fields (plus their bases and the derived acceptance flags)."""
    scope = [r for r in rows if r["status"] != EXCLUDED_BY_MODE]
    mand = [r for r in scope if r["hit_class"] == "mandatory"]
    elig = [r for r in scope if r["hit_class"] in ("mandatory", "preferred")]
    hon_e = [r for r in elig if r["status"] == HONOURED]
    hon_m = [r for r in mand if r["status"] == HONOURED]
    errs = [abs(r["error_ms"]) for r in hon_e if r.get("error_ms") is not None]
    merr = [abs(r["error_ms"]) for r in hon_m if r.get("error_ms") is not None]
    miss_e = [r["hit_id"] for r in elig if r["status"] != HONOURED]
    miss_m = [r["hit_id"] for r in mand if r["status"] != HONOURED]
    med = None if not errs else round(float(np.median(errs)), 3)
    mx = None if not merr else round(max(merr), 3)
    mtol = min([float(r.get("tolerance_ms") or 40.0) for r in mand] or [40.0])
    cmp_ = None if verifier is None else verifier_comparison(rows, verifier)
    m_cov = None if not mand else round(len(hon_m) / len(mand), 6)
    e_cov = None if not elig else round(len(hon_e) / len(elig), 6)
    return {
        "mandatory_coverage": {"honoured": len(hon_m), "total": len(mand), "fraction": m_cov},
        "eligible_coverage": {"honoured": len(hon_e), "total": len(elig), "fraction": e_cov},
        "median_abs_error_verified_ms": med,
        "median_error_basis": "HONOURED (verified) eligible events only; missing events are NOT in this number and "
                              "cannot be compensated by it: see missing_event_count",
        "max_mandatory_abs_error_verified_ms": mx,
        "max_mandatory_error_basis": "HONOURED mandatory events only; an unresolved mandatory hit has no error and "
                                     "is counted in missing_mandatory_count",
        "missing_event_count": len(miss_e), "missing_event_ids": miss_e,
        "missing_mandatory_count": len(miss_m),
        "backend_verifier_disagreements": None if cmp_ is None else cmp_["disagreements"],
        "backend_verifier_disagreement_ids": None if cmp_ is None else cmp_["disagreement_ids"],
        "verifier_finds_event_backend_not_honoured": None if cmp_ is None else cmp_["info_ids"],
        "backend_verifier_source": "independent verifier attached" if cmp_ is not None else
        "not measured in-backend: set by the independent verifier (scripts/vid_sync_verify.py, report.attach_verifier)",
        "metrics_policy": "coverage, accuracy, missing-event and disagreement metrics are separate fields and are "
                          "never combined into one score",
        "acceptance": {
            "mandatory_coverage_100pct": bool(mand) and not miss_m,
            "eligible_coverage_95pct": e_cov is not None and e_cov >= 0.95,
            # a good median never passes while events are missing (B027 / verifier rule)
            "median_error_le_10ms": med is not None and med <= 10.0 and not miss_e,
            "max_mandatory_error_within_tolerance": mx is not None and mx <= mtol and not miss_m,
            "zero_backend_verifier_disagreements": None if cmp_ is None else cmp_["disagreements"] == 0,
            "listening_approval": None}}


def verifier_comparison(rows: Sequence[dict], verifier: dict) -> dict:
    """Backend rows vs the independent verifier (same rule as scripts/vid_e2e.py compare_backend_vs_verifier): a
    backend HONOURED hit with no independent event, or one outside its tolerance, or a hit the verifier does not know,
    is a DISAGREEMENT. A verifier event the backend did not honour is reported separately (info, conservative)."""
    vh = {h["id"]: h for h in (verifier or {}).get("hits", [])}
    dis, info = [], []
    for r in rows:
        v = vh.get(r["hit_id"])
        if v is None:
            dis.append(r["hit_id"])
        elif r["status"] == HONOURED:
            if v.get("event_ms") is None or (r.get("tolerance_ms") is not None and v.get("error_ms") is not None
                                             and abs(float(v["error_ms"])) > float(r["tolerance_ms"])):
                dis.append(r["hit_id"])
        elif v.get("event_ms") is not None and v.get("within_declared_tol"):
            info.append(r["hit_id"])
    return {"disagreements": len(dis), "disagreement_ids": dis, "info_ids": info}


def attach_verifier(report: dict, verifier: dict) -> dict:
    """Fill the disagreement fields of a saved report's aggregates from an independent verifier JSON (offline)."""
    report["aggregates"] = {**report.get("aggregates", {}),
                            **separate_metrics(report.get("hits", []), verifier)}
    return report


def baseline_aggregates(rows: Sequence[dict]) -> dict:
    elig = [r for r in rows if r["status"] != EXCLUDED_BY_MODE and r["hit_class"] in ("mandatory", "preferred")]
    hon = [r for r in elig if (r.get("baseline") or {}).get("honoured")]
    errs = [abs(r["baseline"]["error_ms"]) for r in hon if r["baseline"].get("error_ms") is not None]
    return {"label": "source takes at their cue starts, no phase / warp / edits / accents (cue-level measurement, "
                     "not a final render)",
            "eligible_total": len(elig), "eligible_honoured": len(hon),
            "mandatory_honoured": sum(1 for r in hon if r["hit_class"] == "mandatory"),
            "median_abs_error_ms": None if not errs else round(float(np.median(errs)), 3)}


# ----------------------------------------------------------------------------------------------- export gate
def mandatory_hits(sheet) -> list:
    return [h for h in sheet.hit_points if h.hit_class == "mandatory"]


def export_gate(project_id: str) -> dict:
    """{"blocked", "unresolved_mandatory": [{hit_id, reason_code, ...}], "arrangement_id", "accepted"}."""
    from .. import revisions
    from ..models import CueSheet
    sheet = CueSheet.model_validate(revisions.current(project_id)["cuesheet"])
    mand = mandatory_hits(sheet)
    if not mand:
        return {"blocked": False, "unresolved_mandatory": [], "arrangement_id": None, "mandatory_total": 0}
    if latest_record(project_id, status=None) is None:
        # never arranged: legacy WP-08 sync path (render_plan sync report). The gate is not applied (owner decision
        # pending, docs/VID_ARRANGEMENT_API.md section 6); the response says so explicitly.
        return {"blocked": False, "unresolved_mandatory": [], "arrangement_id": None,
                "mandatory_total": len(mand), "applied": False, "detail": "NOT_ARRANGED: project was never arranged; "
                "the arrangement gate is not applied to the legacy sync path"}
    rec = current_record(project_id)
    if rec is None:
        un = [{"hit_id": h.id, "cue_id": h.cue_id, "target_us": h.target_us, "reason_code": "NOT_ARRANGED",
               "status": UNRESOLVED} for h in mand]
        return {"blocked": True, "unresolved_mandatory": un, "arrangement_id": None, "mandatory_total": len(mand),
                "applied": True, "detail": "the project was arranged, but no arrangement was verified on the current "
                "revision (edited since, or the last run failed): re-arrange"}
    rows = {r["hit_id"]: r for r in rec["report"].get("hits", [])}
    un = []
    for h in mand:
        r = rows.get(h.id)
        if r is None:
            un.append({"hit_id": h.id, "cue_id": h.cue_id, "target_us": h.target_us, "reason_code": "NOT_ARRANGED",
                       "status": UNRESOLVED})
        elif r["status"] != HONOURED:
            un.append({"hit_id": h.id, "cue_id": h.cue_id, "target_us": h.target_us,
                       "reason_code": r.get("reason_code"), "status": r["status"],
                       "alternatives": r.get("alternatives", [])})
    return {"blocked": bool(un), "unresolved_mandatory": un, "arrangement_id": rec["id"],
            "mandatory_total": len(mand), "applied": True}


def accept_unresolved(project_id: str, gate: dict, *, actor: str, author: str) -> dict:
    """Record the explicit acceptance of the unresolved mandatory hits (audit row; report rows -> accepted)."""
    ids = [u["hit_id"] for u in gate["unresolved_mandatory"]]
    with store.transaction() as c:
        store.audit(c, actor, "vs.arrangement.accept_unresolved", project_id,
                    {"project_id": project_id, "arrangement_id": gate.get("arrangement_id"), "hit_ids": ids,
                     "author": author, "count": len(ids)})
    if gate.get("arrangement_id"):
        rec = get_record(gate["arrangement_id"])
        if rec is not None:
            rep = rec["report"]
            for r in rep.get("hits", []):
                if r["hit_id"] in ids and r["status"] in (UNRESOLVED, PLACED_NOT_VERIFIED):
                    r["status"] = USER_ACCEPTED_UNRESOLVED
                    r["accepted_by"] = {"actor": actor, "author": author, "at": store.now_iso()}
            rep.setdefault("export_gate", {})["accepted_unresolved"] = ids
            update_record(rec["id"], report=rep)
    return {"accepted": ids, "author": author}


# ----------------------------------------------------------------------------------------------- render hook
def render_arrangement(project_id: str, rec_override: Optional[str] = None):
    """RenderArrangement for the current revision, or None (not arranged / stale). `rec_override` = a specific
    record id (the arranger's own in-progress record, status "verifying") for its final render."""
    from ..render import RenderArrangement
    rec = get_record(rec_override, include_dir=True) if rec_override else current_record(project_id, include_dir=True)
    if rec is None:
        return None
    layer = None
    p = Path(rec["dir"]) / "accents.wav"
    if p.is_file():
        import soundfile as sf
        y, sr = sf.read(str(p), dtype="float64", always_2d=True)
        layer = y.mean(axis=1)
    else:
        sr = sc.POLICY_SAMPLE_RATE
    return RenderArrangement(arrangement_id=rec["id"], revision_id=rec["revision_id"], accent_layer=layer,
                             accent_sr=int(sr), labels={"accent_label": rec["report"].get("accent_label",
                                                                                          "accent layer")})


def api_view(rec: dict) -> dict:
    """Stable public JSON of an arrangement record (no paths)."""
    from .. import revisions
    cur = revisions.current(rec["project_id"])["revision_id"]
    return {"arrangement_id": rec["id"], "project_id": rec["project_id"], "revision_id": rec["revision_id"],
            "current": rec["revision_id"] == cur, "stale": rec["revision_id"] != cur, "kind": rec["kind"],
            "status": rec["status"], "mode": rec["mode"], "config_hash": rec["config_hash"],
            "created_at": rec["created_at"], "parent_id": rec["parent_id"], "job_id": rec["job_id"],
            "report": rec["report"], "plans": rec["plan"]}
