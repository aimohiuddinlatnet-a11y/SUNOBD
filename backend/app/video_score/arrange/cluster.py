"""Dense-cut clusters and their musical treatment (WP-26 Priority 3; docs/VID_WP25B_ARRANGEMENT_STRATEGY.md 4.2 / 4.7,
docs/VID_DENSE_CUT_DECISIONS.md). CPU, pure, deterministic, no I/O, no audio.

A CLUSTER is a maximal run of in-scope, non-optional hits of one cue whose consecutive gaps are shorter than the accent
minimum spacing at the PLANNED tempo (max(ACCENT_MIN_SPACING_FLOOR_S, ACCENT_MIN_SPACING_BEATS beats)), merged with any
preflight DENSITY_CONFLICT that lists hits of the run. Two treatments, both executable:

  INDIVIDUAL_ACCENTS  every explicitly required hit (class mandatory) is its own accent / ladder target, density-capped
                      by the existing accent rules (arrange/accents.py DensityLimits). No hit is folded into a gesture.
  CONTINUOUS_PHRASE   one musical gesture spans the cluster (a quiet 16th roll in crescendo into the final cut,
                      accents.render_figure); accents only at the ACCENT points (every mandatory member, the anchor and
                      the resolution); the other members are PHRASE members: they keep NATIVE / WARP / BAR_EDIT but get
                      no individual accent and no repaint.

The treatment is chosen BEFORE generation from the plan only (hit times, classes, planned tempo, density cap): never
from measured results, so it cannot be tuned to raise coverage. Rules (RULES, first match):

  R1 EXPLICIT_POINTS_EXCEED_CAPACITY  more mandatory members than the density cap can articulate in the cluster
                                      -> INDIVIDUAL_ACCENTS at the density cap. Code never subsumes an explicitly
                                      required hit into a phrase; the excess is UNRESOLVED / CLUSTER_TREATMENT_REQUIRED
                                      with owner options (phrase, accent at cap, owner-only demotion).
  R2 PHRASE_OVER_DENSE_CUTS           otherwise (the mandatory members fit the cap; the other cuts are denser than the
                                      cap and/or closer than a 16th of the planned tempo) -> CONTINUOUS_PHRASE.

An owner may choose the treatment of a named cluster before a run (params cluster_treatments {cluster_id: treatment});
that is recorded as source "owner". Nothing here ever changes a hit class: hit classes are frozen before generation
(class_snapshot) and checked after verification (verify_class_snapshot).

Every mandatory member that does not end HONOURED on the final render ends UNRESOLVED with reason
CLUSTER_TREATMENT_REQUIRED (the underlying typed reason kept in `underlying_reason`) or keeps PLACED_NOT_VERIFIED /
USER_ACCEPTED_UNRESOLVED; in every case the row carries the cluster block and the owner options. Nothing is dropped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .. import scoring_config as sc
from .budget import R_CLUSTER

RULES_VERSION = "wp26-cluster-rules-1"
INDIVIDUAL_ACCENTS = "INDIVIDUAL_ACCENTS"
CONTINUOUS_PHRASE = "CONTINUOUS_PHRASE"
TREATMENTS = (INDIVIDUAL_ACCENTS, CONTINUOUS_PHRASE)

ROLE_ANCHOR = "ANCHOR"                    # first accent point of a phrase (accented)
ROLE_RESOLUTION = "RESOLUTION"            # final cut of a phrase (carries the gesture's terminal accent)
ROLE_ACCENT_POINT = "ACCENT_POINT"        # explicitly required hit inside a phrase, or a planned individual accent
ROLE_PHRASE_MEMBER = "PHRASE_MEMBER"      # covered by the phrase; no individual accent, no repaint
ROLE_OVER_CAP = "OVER_DENSITY_CAP"        # INDIVIDUAL_ACCENTS: beyond what the density cap can articulate (planned)
ACCENTED_ROLES = (ROLE_ANCHOR, ROLE_RESOLUTION, ROLE_ACCENT_POINT)

R_PHRASE_MEMBER = "CLUSTER_PHRASE_MEMBER"
# reasons that say the hit was never arranged / measurable (no take, outside the cue, never arranged, mode scope):
# the cluster block and options are attached, the reason is NOT replaced (it is the more basic fact)
PRESERVED_REASONS = ("NO_TAKE", "OUT_OF_CUE", "NOT_ARRANGED", "EXCLUDED_BY_MODE")
R_OVER_CAP = "CLUSTER_OVER_DENSITY_CAP"

R1, R2 = "R1_EXPLICIT_POINTS_EXCEED_CAPACITY", "R2_PHRASE_OVER_DENSE_CUTS"
RULES = (
    {"id": R1, "if": "mandatory members > accent capacity of the cluster (greedy at the accent minimum spacing, max "
                     "per 10 s)", "then": INDIVIDUAL_ACCENTS,
     "why": "explicitly required sync points are never folded into a gesture by code; the cap decides how many can be "
            "articulated, the rest need an owner decision"},
    {"id": R2, "if": "otherwise", "then": CONTINUOUS_PHRASE,
     "why": "the required points fit the cap; the remaining cuts are denser than the cap (and/or closer than a 16th) "
            "so one phrase spanning them is the musical reading; accents at the required points, anchor and "
            "resolution"},
)
GESTURE_MIN_MEMBERS = 3                   # a gesture needs at least 3 cuts ...
GESTURE_MIN_SIXTEENTHS = 2                # ... and a span of at least two 16ths of the planned tempo
GESTURE_MAX_S = 4.0                       # accents.render_figure pre-roll limit
GESTURE_TICK_DB = (-24.0, -12.0)          # roll crescendo relative to the terminal accent (quiet: B034 guard)


@dataclass(frozen=True)
class HitCluster:
    id: str
    cue_id: str
    hit_ids: tuple
    targets_us: tuple
    gaps_ms: tuple
    span_ms: float
    min_gap_ms: float
    bpm: Optional[float]
    sixteenth_ms: Optional[float]
    min_spacing_ms: float
    capacity: int
    capacity_ids: tuple                   # greedy accent selection (mandatory first, then time) the cap allows
    n_mandatory: int
    n_preferred: int
    sub_metric: bool                      # min gap < one 16th of the planned tempo
    conflict_ids: tuple

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        for k in ("hit_ids", "targets_us", "gaps_ms", "capacity_ids", "conflict_ids"):
            d[k] = list(d[k])
        return d


@dataclass(frozen=True)
class ClusterPlan:
    cluster: HitCluster
    treatment: str
    rule: str
    source: str                           # "rule" | "owner"
    roles: dict                           # hit_id -> role
    anchor: Optional[str]
    resolution: Optional[str]
    gesture: Optional[dict] = None        # {"figure", "anchor_us", "resolution_us", "pre_roll_s", "division_s"}
    owner_request: Optional[str] = None
    notes: tuple = field(default_factory=tuple)

    @property
    def id(self) -> str:
        return self.cluster.id

    def to_dict(self) -> dict:
        return {"cluster": self.cluster.to_dict(), "cluster_id": self.id, "treatment": self.treatment,
                "rule": self.rule, "source": self.source, "roles": dict(self.roles), "anchor": self.anchor,
                "resolution": self.resolution, "gesture": self.gesture, "owner_request": self.owner_request,
                "notes": list(self.notes), "chosen_before_generation": True, "rules_version": RULES_VERSION}


# ------------------------------------------------------------------------------------------------ detection
def _class(h) -> str:
    return getattr(h, "hit_class", "preferred")


def _eligible(h) -> bool:
    return bool(getattr(h, "in_scope", True)) and _class(h) in ("mandatory", "preferred")


def min_spacing_s(bpm: Optional[float]) -> float:
    """The accent minimum spacing the arranger uses (Arranger._density): one beat of the planned tempo, floored."""
    beat_s = 60.0 / float(bpm) if bpm else 0.5
    return max(float(sc.ACCENT_MIN_SPACING_FLOOR_S), float(sc.ACCENT_MIN_SPACING_BEATS) * beat_s)


def greedy_capacity(hits: Sequence, spacing_s: float, max_per_10s: int) -> list:
    """Hits the accent density rules can articulate: mandatory first (time order), then preferred, each kept only if
    it is >= spacing from every kept hit and the 10 s count allows it. Returns ids in time order."""
    sp = int(round(spacing_s * 1e6))
    kept: list = []
    for h in sorted(hits, key=lambda x: (0 if _class(x) == "mandatory" else 1, int(x.target_us), x.id)):
        t = int(h.target_us)
        if any(abs(t - int(k.target_us)) < sp for k in kept):
            continue
        if sum(1 for k in kept if abs(t - int(k.target_us)) < 10_000_000) >= max_per_10s:
            continue
        kept.append(h)
    return [h.id for h in sorted(kept, key=lambda x: (int(x.target_us), x.id))]


def find_clusters(hits: Sequence, cue_id: str, bpm: Optional[float], conflicts: Sequence[dict] = (),
                  mode: str = "precision") -> list:
    """Clusters of one cue (HitSpec / HitPoint-like objects with id, target_us, hit_class, in_scope)."""
    elig = sorted([h for h in hits if _eligible(h)], key=lambda x: (int(x.target_us), x.id))
    if len(elig) < 2:
        return []
    sp_s = min_spacing_s(bpm)
    sp_us = int(round(sp_s * 1e6))
    idx = {h.id: k for k, h in enumerate(elig)}
    parent = list(range(len(elig)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for k in range(len(elig) - 1):
        if int(elig[k + 1].target_us) - int(elig[k].target_us) < sp_us:
            union(k, k + 1)
    conf_of: dict = {}
    for c in conflicts:
        if c.get("code") != "DENSITY_CONFLICT":
            continue
        ids = [x for x in list(c.get("hit_ids") or []) + ([c["anchor_hit_id"]] if c.get("anchor_hit_id") else [])
               if x in idx]
        for x in ids:
            conf_of.setdefault(x, set()).add(c.get("id"))
        for a, b in zip(ids, ids[1:]):
            lo, hi = sorted((idx[a], idx[b]))
            for j in range(lo, hi):                       # keep clusters contiguous in time
                union(j, j + 1)
    groups: dict = {}
    for k in range(len(elig)):
        groups.setdefault(find(k), []).append(elig[k])
    max10 = max(1, int(sc.ACCENT_MAX_PER_10S.get(mode, 6) or 1))
    out = []
    for g in sorted(groups.values(), key=lambda x: int(x[0].target_us)):
        if len(g) < 2:
            continue
        t = [int(h.target_us) for h in g]
        gaps = tuple(round((b - a) / 1000.0, 3) for a, b in zip(t, t[1:]))
        s16 = None if not bpm else 60000.0 / float(bpm) / 4.0
        cap_ids = greedy_capacity(g, sp_s, max10)
        out.append(HitCluster(
            id=f"{cue_id}.cluster.{g[0].id}..{g[-1].id}", cue_id=cue_id, hit_ids=tuple(h.id for h in g),
            targets_us=tuple(t), gaps_ms=gaps, span_ms=round((t[-1] - t[0]) / 1000.0, 3), min_gap_ms=min(gaps),
            bpm=None if not bpm else float(bpm), sixteenth_ms=None if s16 is None else round(s16, 3),
            min_spacing_ms=round(sp_s * 1000.0, 3), capacity=len(cap_ids), capacity_ids=tuple(cap_ids),
            n_mandatory=sum(1 for h in g if _class(h) == "mandatory"),
            n_preferred=sum(1 for h in g if _class(h) == "preferred"),
            sub_metric=bool(s16 is not None and min(gaps) < s16),
            conflict_ids=tuple(sorted({c for h in g for c in conf_of.get(h.id, ())}))))
    return out


# ------------------------------------------------------------------------------------------------ treatment
def choose_treatment(cl: HitCluster) -> tuple:
    """(treatment, rule id). Inputs are plan facts only (no measurement)."""
    if cl.n_mandatory > cl.capacity:
        return INDIVIDUAL_ACCENTS, R1
    return CONTINUOUS_PHRASE, R2


def plan_cluster(cl: HitCluster, hits_by_id: dict, owner: Optional[str] = None) -> ClusterPlan:
    rule_t, rule = choose_treatment(cl)
    notes = []
    if owner is not None and owner not in TREATMENTS:
        notes.append(f"owner treatment {owner!r} is not one of {TREATMENTS}: ignored")
        owner_eff = None
    else:
        owner_eff = owner
    treatment = owner_eff or rule_t
    source = "owner" if owner_eff else "rule"
    hs = [hits_by_id[i] for i in cl.hit_ids]
    mand = [h for h in hs if _class(h) == "mandatory"]
    roles: dict = {}
    anchor = resolution = None
    gesture = None
    if treatment == INDIVIDUAL_ACCENTS:
        for h in hs:
            roles[h.id] = ROLE_ACCENT_POINT if h.id in cl.capacity_ids else ROLE_OVER_CAP
    else:
        anchor = (mand[0] if mand else hs[0]).id
        resolution = hs[-1].id
        if source == "owner" and rule_t != CONTINUOUS_PHRASE:
            # owner chose a phrase over more required points than the cap: accents only at anchor and resolution;
            # the other mandatory members stay mandatory and are reported (CLUSTER_PHRASE_MEMBER), never demoted
            points = [anchor, resolution]
        else:
            points = list(dict.fromkeys([anchor] + [h.id for h in mand] + [resolution]))
            sp_us = int(round(cl.min_spacing_ms * 1000))
            t = {h.id: int(h.target_us) for h in hs}
            kept: list = []
            for p in sorted(points, key=lambda x: (0 if _class(hits_by_id[x]) == "mandatory" else 1, t[x])):
                if all(abs(t[p] - t[k]) >= sp_us for k in kept):
                    kept.append(p)
            if resolution not in kept:
                notes.append(f"resolution {resolution} is within the accent spacing of a required point: it is a "
                             "phrase member; the gesture still ends on it")
            points = kept
        for h in hs:
            roles[h.id] = (ROLE_ANCHOR if h.id == anchor else ROLE_RESOLUTION if h.id == resolution and h.id in points
                           else ROLE_ACCENT_POINT if h.id in points else ROLE_PHRASE_MEMBER)
        t0, t1 = int(hits_by_id[anchor].target_us), int(hits_by_id[resolution].target_us)
        s16 = (cl.sixteenth_ms or 0.0) / 1000.0
        if (len(hs) >= GESTURE_MIN_MEMBERS and s16 > 0 and (t1 - t0) / 1e6 >= GESTURE_MIN_SIXTEENTHS * s16
                and roles[resolution] == ROLE_RESOLUTION):
            pre = min((t1 - t0) / 1e6, GESTURE_MAX_S)
            gesture = {"figure": "roll", "anchor_hit_id": anchor, "resolution_hit_id": resolution,
                       "anchor_us": t0, "resolution_us": t1, "pre_roll_s": round(pre, 6), "division_s": round(s16, 6),
                       "tick_db": list(GESTURE_TICK_DB), "terminal": "impact",
                       "label": "synthetic accent (phrase gesture)", "counts_as": "the resolution hit's accent only"}
        else:
            notes.append("no gesture: cluster too short / too few cuts / no planned tempo; the phrase is the music "
                         "itself with accents at the accent points")
    return ClusterPlan(cluster=cl, treatment=treatment, rule=rule, source=source, roles=roles, anchor=anchor,
                       resolution=resolution, gesture=gesture, owner_request=owner, notes=tuple(notes))


def plan_cue(hits: Sequence, cue_id: str, bpm: Optional[float], conflicts: Sequence[dict] = (),
             owner_treatments: Optional[dict] = None, mode: str = "precision") -> list:
    if mode == "emotional":
        return []
    by_id = {h.id: h for h in hits}
    ow = owner_treatments or {}
    return [plan_cluster(cl, by_id, ow.get(cl.id)) for cl in find_clusters(hits, cue_id, bpm, conflicts, mode)]


def roles_for(plans: Sequence[ClusterPlan]) -> dict:
    """hit_id -> {"role", "cluster_id", "treatment"} for ArrangeOptions.cluster_roles."""
    return {hid: {"role": role, "cluster_id": p.id, "treatment": p.treatment}
            for p in plans for hid, role in p.roles.items()}


def plan_hash(plans: Sequence[ClusterPlan]) -> str:
    blob = json.dumps([p.to_dict() for p in plans], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def rules_dict() -> dict:
    return {"version": RULES_VERSION, "rules": [dict(r) for r in RULES], "treatments": list(TREATMENTS),
            "cluster_gap": "consecutive gap < max(ACCENT_MIN_SPACING_FLOOR_S, ACCENT_MIN_SPACING_BEATS beats at the "
                           "planned tempo), merged with preflight DENSITY_CONFLICT groups",
            "chosen_from": "plan facts only (hit times, classes, planned tempo, accent density cap), before "
                           "generation; never from measured results",
            "gesture": {"min_members": GESTURE_MIN_MEMBERS, "min_sixteenths": GESTURE_MIN_SIXTEENTHS,
                        "max_s": GESTURE_MAX_S, "tick_db": list(GESTURE_TICK_DB)}}


# ------------------------------------------------------------------------------------------------ class freeze
def class_snapshot(hits: Sequence) -> dict:
    """Hit classes and their sources, frozen BEFORE generation; sha256 over the sorted (id, class, source) list."""
    items = sorted((h.id, _class(h), str(getattr(h, "class_source", "default"))) for h in hits)
    blob = json.dumps(items, separators=(",", ":"))
    counts: dict = {}
    for _i, c, s in items:
        counts[f"{c}/{s}"] = counts.get(f"{c}/{s}", 0) + 1
    return {"taken": "before_generation", "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "classes": {i: {"hit_class": c, "class_source": s} for i, c, s in items}, "counts": counts}


def verify_class_snapshot(snapshot: dict, rows: Sequence[dict]) -> dict:
    """Every report row must carry the class it had before generation (arranger, regen and this module never mutate
    hit_class). Returns {"ok", "mismatches", "sha256_pre", "sha256_post"}."""
    cls = snapshot.get("classes", {})
    mism = []
    for r in rows:
        pre = cls.get(r["hit_id"])
        if pre is None:
            mism.append({"hit_id": r["hit_id"], "pre": None, "post": r.get("hit_class")})
        elif pre["hit_class"] != r.get("hit_class") or (
                r.get("class_source") is not None and pre["class_source"] != r.get("class_source")):
            mism.append({"hit_id": r["hit_id"], "pre": pre, "post": {"hit_class": r.get("hit_class"),
                                                                     "class_source": r.get("class_source")}})
    post_items = sorted((r["hit_id"], r.get("hit_class"), str(r.get("class_source", cls.get(r["hit_id"], {}).get(
        "class_source", "default")))) for r in rows)
    post = hashlib.sha256(json.dumps(post_items, separators=(",", ":")).encode("utf-8")).hexdigest()
    seen = {r["hit_id"] for r in rows}
    return {"ok": not mism, "mismatches": mism, "sha256_pre": snapshot.get("sha256"), "sha256_post": post,
            "rows": len(rows), "frozen": len(cls), "frozen_hits_without_report_row": sorted(set(cls) - seen)}


# ------------------------------------------------------------------------------------------------ outcomes
def options(plan: ClusterPlan, rows_by_id: Optional[dict] = None) -> list:
    """Owner options for a cluster (never applied by code except the recorded treatment). Coverage numbers from
    `rows_by_id` are MEASURED on that run; everything else is labelled expected."""
    cl = plan.cluster
    rows_by_id = rows_by_id or {}
    mand = [i for i in cl.hit_ids if (rows_by_id.get(i) or {}).get("hit_class", "mandatory") == "mandatory"]
    measured = None
    if rows_by_id:
        hon = [i for i in cl.hit_ids if (rows_by_id.get(i) or {}).get("status") == "HONOURED"]
        measured = {"members_honoured": len(hon), "members": len(cl.hit_ids),
                    "mandatory_honoured": sum(1 for i in hon if i in mand), "mandatory": len(mand),
                    "treatment_measured": plan.treatment, "honoured_ids": hon}
    anchor = plan.anchor or (mand[0] if mand else cl.hit_ids[0])
    last = cl.hit_ids[-1]
    return [
        {"id": "A", "kind": "CONTINUOUS_PHRASE", "params": {"cluster_treatments": {cl.id: CONTINUOUS_PHRASE}},
         "description": f"one phrase gesture (quiet 16th roll in crescendo) from {anchor} to {last}; accents only at "
                        f"{anchor} and {last}; the other cuts are carried by the phrase, not by individual accents",
         "musical_cost": "fewest added transients, most musical for a cut burst; intermediate cuts are not marked "
                         "individually",
         "coverage_effect": "intermediate mandatory cuts stay mandatory and UNRESOLVED (CLUSTER_PHRASE_MEMBER) "
                            "unless the music itself honours them; export then needs accept_unresolved or option C",
         "expected_mandatory_accent_points": 2, "gpu_calls": 0, "owner_decision": True},
        {"id": "B", "kind": "INDIVIDUAL_ACCENTS_AT_CAP", "params": {"cluster_treatments": {cl.id: INDIVIDUAL_ACCENTS}},
         "description": f"accent each required cut up to the density cap ({cl.capacity} accent(s) at "
                        f">= {cl.min_spacing_ms:g} ms spacing in this cluster); the cap is NOT raised",
         "musical_cost": "stabs at beat spacing inside a cut burst; can sound like added sound effects; needs "
                         "listening approval",
         "coverage_effect": f"at most {cl.capacity} of {cl.n_mandatory} mandatory cuts can get an accent; the rest "
                            "stay UNRESOLVED (CLUSTER_TREATMENT_REQUIRED)",
         "expected_mandatory_accent_points": min(cl.capacity, cl.n_mandatory), "gpu_calls": 0,
         "owner_decision": plan.treatment != INDIVIDUAL_ACCENTS},
        {"id": "C", "kind": "OWNER_DEMOTES_SELECTED_CUTS", "params": None,
         "description": "the OWNER reclassifies selected cuts of this cluster to preferred in the cue sheet BEFORE a "
                        "new run (PATCH hit_class; class_source becomes user). Code never does this.",
         "musical_cost": "none in itself; changes what the export gate requires",
         "coverage_effect": "demoted cuts leave the mandatory denominator and enter the eligible (preferred) one; "
                            "a new run is needed and is reported against the NEW, pre-generation class set",
         "gpu_calls": "one rerun", "owner_decision": True, "owner_only": True},
        {"id": "D", "kind": "ACCEPT_UNRESOLVED", "params": None,
         "description": "export with accept_unresolved (audited); coverage still counts the cuts as not honoured",
         "musical_cost": "none", "coverage_effect": "none (reported as USER_ACCEPTED_UNRESOLVED)",
         "gpu_calls": 0, "owner_decision": True},
        {"id": "DEFAULT", "kind": "NO_RESPONSE", "params": None,
         "description": f"if the owner does not decide: keep the recorded treatment ({plan.treatment}, "
                        f"{plan.source}), leave the unhonoured cuts UNRESOLVED and report them; export stays "
                        "blocked (409) until accept_unresolved", "owner_decision": False},
    ] + ([{"id": "MEASURED", "kind": "MEASURED_THIS_RUN", **measured}] if measured else [])


def annotate_rows(rows: Sequence[dict], plans: Sequence[ClusterPlan]) -> list:
    """Attach the cluster block to every member row; a non-honoured mandatory member that is UNRESOLVED gets reason
    CLUSTER_TREATMENT_REQUIRED (underlying typed reason kept). Never changes hit_class, status HONOURED, or counts."""
    by_id = {r["hit_id"]: r for r in rows}
    changed = []
    for p in plans:
        opts = None
        for hid in p.cluster.hit_ids:
            r = by_id.get(hid)
            if r is None:
                continue
            role = p.roles.get(hid)
            r["cluster"] = {"cluster_id": p.id, "treatment": p.treatment, "rule": p.rule, "source": p.source,
                            "role": role, "chosen_before_generation": True}
            if r["status"] == "HONOURED":
                continue
            if opts is None:
                opts = options(p)
            under = r.get("reason_code")
            if role == ROLE_PHRASE_MEMBER and under in (None, "NO_CONFIDENT_EVENT", R_PHRASE_MEMBER):
                under = R_PHRASE_MEMBER
            if under in PRESERVED_REASONS:
                pass                     # nothing was arranged / measurable there: the more basic reason stays
            elif r["status"] == "UNRESOLVED" and r.get("hit_class") == "mandatory":
                r["underlying_reason"] = under
                r["reason_code"] = R_CLUSTER
                r["detail"] = (f"{R_CLUSTER}: member of dense-cut cluster {p.id} ({p.treatment}, {p.rule}, role "
                               f"{role}); underlying {under}" + (f"; {r['detail']}" if r.get("detail") and
                                                                 r["detail"] != under else ""))
                changed.append(hid)
            elif r["status"] == "UNRESOLVED" and role == ROLE_PHRASE_MEMBER and under == R_PHRASE_MEMBER:
                r["underlying_reason"] = r.get("reason_code")
                r["reason_code"] = R_PHRASE_MEMBER
            r["alternatives"] = list(r.get("alternatives") or []) + [
                {"source": "cluster", "kind": "CLUSTER_TREATMENT", "cluster_id": p.id, "options": opts}]
    return changed


def report_block(plans: Sequence[ClusterPlan], rows: Sequence[dict]) -> list:
    by_id = {r["hit_id"]: r for r in rows}
    out = []
    for p in plans:
        d = p.to_dict()
        mem = [by_id[i] for i in p.cluster.hit_ids if i in by_id]
        d["members"] = [{"hit_id": r["hit_id"], "hit_class": r.get("hit_class"), "role": p.roles.get(r["hit_id"]),
                         "status": r["status"], "method": r.get("method"), "reason_code": r.get("reason_code"),
                         "underlying_reason": r.get("underlying_reason"), "error_ms": r.get("error_ms"),
                         "target_us": r.get("target_us")} for r in mem]
        d["mandatory_unresolved"] = [r["hit_id"] for r in mem if r.get("hit_class") == "mandatory"
                                     and r["status"] != "HONOURED"]
        d["owner_decision_required"] = bool(d["mandatory_unresolved"])
        d["options"] = options(p, by_id)
        out.append(d)
    return out
