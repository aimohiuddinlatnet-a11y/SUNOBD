"""Non-destructive revisions with undo/redo for score projects (docs/VID_ARCHITECTURE.md section 3).

Every edit appends a NEW immutable revision (a full cue-sheet snapshot, enforced by DB triggers). The project row
holds only a pointer, `current_revision_id`, plus a redo stack of revision ids. Rules:
  * edit(base_revision_id=...) must equal the current revision, else a 409-status INVALID_INPUT (stale base).
  * undo moves the pointer to the parent and pushes the old current onto the redo stack; at the root it is refused.
  * redo pops the stack; the popped revision must be a child of the current one.
  * a new edit after an undo clears the redo stack from the pointer's point of view, but the abandoned revisions
    stay in the table as a kept branch (never deleted) and can be reached again with checkout().
  * checkout() moves the pointer to any revision of the project (branch switch); it clears the redo stack.
Audit events (vs.revision, vs.undo, vs.redo, vs.checkout) carry ids, seq and op names only, no payload or prompts.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

from ..l23.errors import ErrorCode, L23Error
from . import store
from .cuesheet import default_hit_class, fill_legacy_hit_classes
from .models import (HIT_CLASSES, Author, Cue, CueSheet, HitPoint, IntensityCurve, Mode, ProjectSettings, RevisionOp,
                     ScoreProject)


def _project_row(c, project_id: str):
    r = c.execute("SELECT * FROM vs_score_project WHERE id=? AND deleted=0", (project_id,)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    return r


def _view(project_id: str) -> dict:
    p = store.get_project(project_id)
    rev = store.get_revision(p["current_revision_id"])  # type: ignore[index]
    return {"project_id": project_id, "revision_id": rev["id"], "seq": rev["seq"],  # type: ignore[index]
            "cuesheet": json.loads(_sheet(rev["id"], p["mode"]).to_json()),  # type: ignore[index]
            "can_undo": rev["parent_id"] is not None,  # type: ignore[index]
            "can_redo": bool(store.get_redo_stack(project_id)),
            "target_curve": _target_curve(rev["id"])}


def _sheet(revision_id: str, mode: str) -> CueSheet:
    """Stored cue sheet with the WP-16 per-mode class defaults filled in for pre-WP-16 hit payloads."""
    return fill_legacy_hit_classes(store.get_cuesheet(revision_id), mode)  # type: ignore[arg-type]


def _target_curve(revision_id: str) -> Optional[dict]:
    """The project's target intensity curve referenced by this revision's cue sheet (None when there is none)."""
    ref = store.get_cuesheet(revision_id).target_curve_ref  # type: ignore[union-attr]
    c = store.get_curve(ref) if ref else None
    if c is None or c.kind != "target":
        return None
    return {"id": c.id, "kind": c.kind, "sample_hz": c.sample_hz, "values": c.values}


def _sync_settings(project_id: str) -> None:
    """Make the project's settings row match the revision pointer. settings.update stores a full snapshot in
    cue sheet `global.settings`; the nearest revision (current or ancestor) holding one wins, so undo/redo/checkout
    restore the settings with the cue sheet. A project without any snapshot keeps its settings unchanged."""
    p = store.get_project(project_id)
    rid = p["current_revision_id"] if p else None
    while rid:
        rev = store.get_revision(rid)
        snap = store.get_cuesheet(rid).global_.get("settings")  # type: ignore[union-attr]
        if isinstance(snap, dict):
            try:
                new = ProjectSettings.model_validate_json(json.dumps(snap))
            except Exception:
                return
            if p["settings"] != json.loads(new.to_json()):  # type: ignore[index]
                store.set_settings(project_id, new)
            return
        rid = rev["parent_id"] if rev else None


def set_mode(project_id: str, mode: Mode, actor: str = "ui") -> dict:
    """Change the planning mode of a project (a project attribute, not a cue-sheet revision; the next draft uses it)."""
    if mode not in ("emotional", "scene_sync", "precision"):
        raise L23Error(ErrorCode.INVALID_INPUT, "mode must be emotional, scene_sync or precision")
    with store.transaction() as c:
        _project_row(c, project_id)
        c.execute("UPDATE vs_score_project SET mode=? WHERE id=?", (mode, project_id))
        store.audit(c, actor, "vs.project.mode", project_id, {"project_id": project_id, "mode": mode})
    return store.get_project(project_id)  # type: ignore[return-value]


def create_project(video_id: str, name: str, mode: Mode, settings: Optional[ProjectSettings] = None,
                   duration_us: Optional[int] = None, fps: str = "", actor: str = "ui") -> dict:
    """Create a project with an empty revision 1 (op project.create). Requires an existing, attested asset."""
    from . import rights
    asset = store.get_video_asset(video_id)
    if asset is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id")
    rights.check_video_attestation(video_id, "analysis", actor)
    settings = settings or ProjectSettings()
    proj = ScoreProject(id=store.new_id(), video_id=video_id, name=name, mode=mode, settings=settings)
    sheet = CueSheet(video_id=video_id, duration_us=asset["duration_us"] if duration_us is None else duration_us,
                     fps=fps or (f"{asset['fps_num']}/{asset['fps_den']}" if asset["fps_num"] else ""),
                     global_={"settings": json.loads(settings.to_json())})
    with store.transaction() as c:
        c.execute("INSERT INTO vs_score_project (id, video_id, name, mode, current_revision_id, redo_json,"
                  " settings_json, rights_flags_json, created_at) VALUES (?,?,?,?,NULL,'[]',?,?,?)",
                  (proj.id, video_id, proj.name, proj.mode, settings.to_json(), "{}", store.now_iso()))
        rev = store.insert_revision(c, proj.id, None, "system", "project.create", {}, sheet)
        c.execute("UPDATE vs_score_project SET current_revision_id=? WHERE id=?", (rev["id"], proj.id))
        store.audit(c, actor, "vs.project.create", proj.id, {"project_id": proj.id, "asset_id": video_id,
                                                              "mode": mode})
        store.audit(c, actor, "vs.revision", rev["id"], {"project_id": proj.id, "seq": 1, "op": "project.create"})
    return store.get_project(proj.id)  # type: ignore[return-value]


def current(project_id: str) -> dict:
    """Pointer state plus the current cue sheet."""
    if store.get_project(project_id) is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    return _view(project_id)


def _stale() -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, "base revision is not the current revision", status=409,
                    hint="Reload the project and apply the edit to the current revision.")


def commit(project_id: str, base_revision_id: str, op: RevisionOp, op_payload: dict[str, Any], sheet: CueSheet,
           author: Author = "user", actor: str = "ui") -> dict:
    """Append a revision holding `sheet`, child of base (which must be current). Clears the redo stack."""
    if not isinstance(sheet, CueSheet):
        raise L23Error(ErrorCode.INVALID_INPUT, "sheet must be a CueSheet")
    sheet = CueSheet.model_validate(sheet.model_dump(by_alias=True))  # re-validate (assignments bypass cross-checks)
    with store.transaction() as c:
        p = _project_row(c, project_id)
        if p["current_revision_id"] != base_revision_id:
            raise _stale()
        if sheet.video_id != p["video_id"]:
            raise L23Error(ErrorCode.INVALID_INPUT, "cue sheet belongs to another video")
        rev = store.insert_revision(c, project_id, base_revision_id, author, op, op_payload, sheet)
        c.execute("UPDATE vs_score_project SET current_revision_id=?, redo_json='[]' WHERE id=?",
                  (rev["id"], project_id))
        store.audit(c, actor, "vs.revision", rev["id"], {"project_id": project_id, "seq": rev["seq"], "op": op,
                                                         "author": author})
    return _view(project_id)


# --- cue-sheet ops ---------------------------------------------------------------------------------------------
# Each op mutates the plain-dict sheet in place. `ctx` carries the project id, the settings being edited and the
# curves to persist once the whole edit validated. Structural ops (delete/split/merge) refuse locked cues.
_GEN_INPUTS = ("prompt", "tempo_bpm", "key", "instruments", "intensity_start", "intensity_end", "vocal", "lyrics",
               "seed", "role", "start_us", "end_us")


def _op_cue_update(sheet: dict, op: dict, ctx: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    patch = op["fields"]
    if not isinstance(patch, dict) or {"id", "idx"} & set(patch):
        raise L23Error(ErrorCode.INVALID_INPUT, "cue.update fields must be a dict without id or idx")
    before = dict(cue)
    cue.update(patch)
    # VID-069: a changed generation input makes the cue's existing take stale (this cue only; an explicit gen_status wins)
    if "gen_status" not in patch and cue.get("gen_status") == "done" and any(
            k in patch and patch[k] != before.get(k) for k in _GEN_INPUTS):
        cue["gen_status"] = "stale"


def _op_cue_move(sheet: dict, op: dict, ctx: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    if (cue["start_us"], cue["end_us"]) != (op["start_us"], op["end_us"]) and cue.get("gen_status") == "done":
        cue["gen_status"] = "stale"  # the take was made for another span
    cue["start_us"], cue["end_us"] = op["start_us"], op["end_us"]


def _unlocked(cue: dict, what: str) -> None:
    if cue.get("locked"):
        raise L23Error(ErrorCode.INVALID_INPUT, f"cannot {what} a locked cue", hint="Unlock the cue first.")


def _op_cue_add(sheet: dict, op: dict, ctx: dict) -> None:
    try:
        cue = Cue(id=store.new_id(), idx=len(sheet["cues"]), start_us=op["start_us"], end_us=op["end_us"])
    except ValueError:  # pydantic ValidationError: end not after start, negative or non-integer times
        raise L23Error(ErrorCode.INVALID_INPUT, "cue.add needs integer start_us < end_us (>= 0)") from None
    sheet["cues"].append(json.loads(cue.to_json()))


def _op_cue_delete(sheet: dict, op: dict, ctx: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    _unlocked(cue, "delete")
    sheet["cues"] = [c for c in sheet["cues"] if c["id"] != cue["id"]]
    sheet["hit_points"] = [h for h in sheet["hit_points"] if h["cue_id"] != cue["id"]]


def _op_cue_split(sheet: dict, op: dict, ctx: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    _unlocked(cue, "split")
    at = op["at_us"]
    if not isinstance(at, int) or isinstance(at, bool) or not cue["start_us"] < at < cue["end_us"]:
        raise L23Error(ErrorCode.INVALID_INPUT, "split point must lie strictly inside the cue")
    frac = (at - cue["start_us"]) / (cue["end_us"] - cue["start_us"])
    mid = cue["intensity_start"] + (cue["intensity_end"] - cue["intensity_start"]) * frac
    second = dict(cue)
    second.update(id=store.new_id(), start_us=at, intensity_start=mid, scene_ids=list(cue["scene_ids"]),
                  instruments=list(cue["instruments"]), take_id=None, take_ids=[], gen_status="none")
    if cue["gen_status"] == "done":
        cue["gen_status"] = "stale"  # the first half's take was made for the longer span
    cue["end_us"], cue["intensity_end"] = at, mid
    sheet["cues"].append(second)
    for h in sheet["hit_points"]:
        if h["cue_id"] == cue["id"] and h["target_us"] >= at:
            h["cue_id"] = second["id"]


def _op_cue_merge(sheet: dict, op: dict, ctx: dict) -> None:
    a = _find(sheet["cues"], op["cue_id"], "cue")
    b = _find(sheet["cues"], op["with_cue_id"], "cue")
    if a is b:
        raise L23Error(ErrorCode.INVALID_INPUT, "cue.merge needs two different cues")
    _unlocked(a, "merge")
    _unlocked(b, "merge")
    first, last = sorted((a, b), key=lambda c: (c["start_us"], c["end_us"]))
    first["start_us"], first["end_us"] = min(a["start_us"], b["start_us"]), max(a["end_us"], b["end_us"])
    first["intensity_end"] = last["intensity_end"]
    first["scene_ids"] = list(dict.fromkeys([*first["scene_ids"], *last["scene_ids"]]))
    first["instruments"] = list(dict.fromkeys([*first["instruments"], *last["instruments"]]))
    if "done" in (first["gen_status"], last["gen_status"]) or first["take_id"]:
        first["gen_status"] = "stale"  # the take no longer matches the merged span
    sheet["cues"] = [c for c in sheet["cues"] if c["id"] != last["id"]]
    for h in sheet["hit_points"]:
        if h["cue_id"] == last["id"]:
            h["cue_id"] = first["id"]


def _check_class(value: Any) -> None:
    if not isinstance(value, str) or value not in HIT_CLASSES:
        raise L23Error(ErrorCode.INVALID_INPUT, "hit_class must be mandatory, preferred or optional")


def _op_hit_add(sheet: dict, op: dict, ctx: dict) -> None:
    hit = dict(op["hit"])
    hit.setdefault("id", store.new_id())
    hit.setdefault("origin", "user")
    ctx["snap_hits"].add(hit["id"])  # a hit the user adds is a manual marker unless the op says otherwise
    if "hit_class" in hit:
        _check_class(hit["hit_class"])
        hit["class_source"] = "user"
    else:
        hit["hit_class"] = default_hit_class(ctx["mode"], hit["kind"], hit["origin"])
        hit.setdefault("class_source", "default")
    sheet["hit_points"].append(hit)


def _op_hit_update(sheet: dict, op: dict, ctx: dict) -> None:
    hit = _find(sheet["hit_points"], op["hit_id"], "hit point")
    patch = op["fields"]
    if not isinstance(patch, dict) or "id" in patch or "class_source" in patch:
        raise L23Error(ErrorCode.INVALID_INPUT, "hit.update fields must be a dict without id or class_source")
    if "hit_class" in patch:
        # A class the user sets is recorded as user-owned, so no later automatic draft can overwrite it.
        _check_class(patch["hit_class"])
        patch = {**patch, "class_source": "user"}
    hit.update(patch)
    if "target_us" in patch:
        ctx["snap_hits"].add(hit["id"])


def _op_hit_remove(sheet: dict, op: dict, ctx: dict) -> None:
    _find(sheet["hit_points"], op["hit_id"], "hit point")
    sheet["hit_points"] = [h for h in sheet["hit_points"] if h["id"] != op["hit_id"]]


def _op_settings_update(sheet: dict, op: dict, ctx: dict) -> None:
    patch = op["fields"]
    if not isinstance(patch, dict) or not patch or "schema_version" in patch \
            or set(patch) - set(ProjectSettings.model_fields):
        raise L23Error(ErrorCode.INVALID_INPUT, "settings.update fields must be known ProjectSettings fields")
    new = {**ctx["settings"], **patch}
    if isinstance(patch.get("ducking"), dict):
        new["ducking"] = {**ctx["settings"].get("ducking", {}), **patch["ducking"]}
    try:
        ctx["settings"] = json.loads(ProjectSettings.model_validate_json(json.dumps(new)).to_json())
    except Exception:
        raise L23Error(ErrorCode.INVALID_INPUT, "settings.update produces invalid settings") from None
    sheet["global"] = {**sheet.get("global", {}), "settings": ctx["settings"]}


def _op_curve_update(sheet: dict, op: dict, ctx: dict) -> None:
    if op["kind"] != "target":
        raise L23Error(ErrorCode.INVALID_INPUT, "curve.update only edits the target curve")
    vals = op["values"]
    if not isinstance(vals, list) or not vals or len(vals) > 200_000 \
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
        raise L23Error(ErrorCode.INVALID_INPUT, "curve values must be a non-empty list of numbers")
    try:
        curve = IntensityCurve(id=store.new_id(), project_id=ctx["project_id"], kind="target",
                               sample_hz=op["sample_hz"], values=[float(v) for v in vals])
    except Exception:
        raise L23Error(ErrorCode.INVALID_INPUT, "invalid curve (sample_hz 1..1000, values 0..1)") from None
    ctx["curves"].append(curve)  # saved only after the whole edit validated; a new id per edit keeps undo exact
    sheet["target_curve_ref"] = curve.id


def _tiles(sheet: dict) -> bool:
    """True when the cues cover [0, duration] exactly: no gap, no overlap (a sheet that never did is left alone)."""
    cues = sorted(sheet.get("cues", []), key=lambda c: (c["start_us"], c["end_us"]))
    if not cues or cues[0]["start_us"] != 0:
        return False
    if any(a["end_us"] != b["start_us"] for a, b in zip(cues, cues[1:])):
        return False
    d = sheet.get("duration_us") or 0
    return not d or cues[-1]["end_us"] == d


def _snap_hits_to_frame(sheet: dict, hit_ids: set) -> None:
    """VID-070: a hit/marker the user placed or dragged lands on a video frame boundary (nearest frame)."""
    from fractions import Fraction
    fps = sheet.get("fps") or ""
    if not hit_ids or "/" not in fps:
        return
    try:
        a, b = fps.split("/")
        f = Fraction(int(a), int(b))
    except (ValueError, ZeroDivisionError):
        return
    if f <= 0:
        return
    for h in sheet["hit_points"]:
        if h["id"] in hit_ids and isinstance(h.get("target_us"), int):
            frame = round(Fraction(h["target_us"]) * f / 1_000_000)
            h["target_us"] = int(round(Fraction(frame) * 1_000_000 / f))


def _find(items: list[dict], item_id: Any, what: str) -> dict:
    for it in items:
        if it["id"] == item_id:
            return it
    raise L23Error(ErrorCode.INVALID_INPUT, f"unknown {what} id")


_OPS: dict[str, Callable[[dict, dict, dict], None]] = {
    "cue.update": _op_cue_update, "cue.move": _op_cue_move, "cue.add": _op_cue_add, "cue.delete": _op_cue_delete,
    "cue.split": _op_cue_split, "cue.merge": _op_cue_merge, "hit.add": _op_hit_add, "hit.update": _op_hit_update,
    "hit.remove": _op_hit_remove, "settings.update": _op_settings_update, "curve.update": _op_curve_update,
}
_STRUCTURAL = {"cue.add", "cue.delete", "cue.split", "cue.merge"}


def edit(project_id: str, base_revision_id: str, ops: list[dict], author: Author = "user",
         actor: str = "ui") -> dict:
    """Apply ops (cue.update, cue.move, cue.add, cue.delete, cue.split, cue.merge, hit.add, hit.update, hit.remove,
    settings.update, curve.update) to the current cue sheet as ONE new revision (undo/redo/checkout restore all of
    it, settings and target curve included)."""
    if not isinstance(ops, list) or not ops:
        raise L23Error(ErrorCode.INVALID_INPUT, "ops must be a non-empty list")
    p = store.get_project(project_id)
    if p is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    if p["current_revision_id"] != base_revision_id:
        raise _stale()
    sheet = json.loads(_sheet(base_revision_id, p["mode"]).to_json())
    ctx: dict[str, Any] = {"project_id": project_id, "settings": dict(p["settings"]), "curves": [],
                           "mode": p["mode"], "snap_hits": set()}
    was_tiled = _tiles(sheet)
    for op in ops:
        fn = _OPS.get(op.get("op")) if isinstance(op, dict) else None
        if fn is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unsupported op")
        try:
            fn(sheet, op, ctx)
        except (KeyError, TypeError):
            raise L23Error(ErrorCode.INVALID_INPUT, "op is missing a required field or has a wrong type") from None
    _snap_hits_to_frame(sheet, ctx["snap_hits"])
    if was_tiled and any(o["op"] in ("cue.move", "cue.split", "cue.merge") for o in ops) and not _tiles(sheet):
        raise L23Error(ErrorCode.INVALID_INPUT, "edit leaves a gap or overlap between cues",
                       hint="Move the neighbouring cue boundaries in the same edit so the cues still cover the video.")
    if any(o["op"] in _STRUCTURAL for o in ops):
        sheet["cues"].sort(key=lambda c: (c["start_us"], c["end_us"], c["id"]))
        for i, c in enumerate(sheet["cues"]):
            c["idx"] = i
    try:
        new_sheet = CueSheet.model_validate_json(json.dumps(sheet))
    except Exception:
        raise L23Error(ErrorCode.INVALID_INPUT, "edit produces an invalid cue sheet") from None
    for curve in ctx["curves"]:
        store.save_curve(curve)
    view = commit(project_id, base_revision_id, ops[0]["op"], {"ops": ops}, new_sheet, author, actor)
    if any(o["op"] == "settings.update" for o in ops):
        _sync_settings(project_id)
    return view


# --- pointer moves ---------------------------------------------------------------------------------------------
def undo(project_id: str, actor: str = "ui") -> dict:
    with store.transaction() as c:
        p = _project_row(c, project_id)
        cur = c.execute("SELECT * FROM vs_score_revision WHERE id=?", (p["current_revision_id"],)).fetchone()
        if cur["parent_id"] is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "nothing to undo")
        redo = json.loads(p["redo_json"]) + [cur["id"]]
        c.execute("UPDATE vs_score_project SET current_revision_id=?, redo_json=? WHERE id=?",
                  (cur["parent_id"], json.dumps(redo), project_id))
        store.audit(c, actor, "vs.undo", project_id, {"project_id": project_id, "from_seq": cur["seq"]})
    _sync_settings(project_id)
    return _view(project_id)


def redo(project_id: str, actor: str = "ui") -> dict:
    with store.transaction() as c:
        p = _project_row(c, project_id)
        stack = json.loads(p["redo_json"])
        if not stack:
            raise L23Error(ErrorCode.INVALID_INPUT, "nothing to redo")
        target = c.execute("SELECT * FROM vs_score_revision WHERE id=?", (stack[-1],)).fetchone()
        if target is None or target["parent_id"] != p["current_revision_id"]:
            c.execute("UPDATE vs_score_project SET redo_json='[]' WHERE id=?", (project_id,))
            raise L23Error(ErrorCode.INVALID_INPUT, "redo target is no longer reachable")
        c.execute("UPDATE vs_score_project SET current_revision_id=?, redo_json=? WHERE id=?",
                  (target["id"], json.dumps(stack[:-1]), project_id))
        store.audit(c, actor, "vs.redo", project_id, {"project_id": project_id, "to_seq": target["seq"]})
    _sync_settings(project_id)
    return _view(project_id)


def checkout(project_id: str, revision_id: str, actor: str = "ui") -> dict:
    """Move the pointer to any revision of this project (e.g. a kept branch). Clears the redo stack."""
    with store.transaction() as c:
        _project_row(c, project_id)
        r = c.execute("SELECT * FROM vs_score_revision WHERE id=? AND project_id=?",
                      (revision_id, project_id)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown revision id for this project")
        c.execute("UPDATE vs_score_project SET current_revision_id=?, redo_json='[]' WHERE id=?",
                  (revision_id, project_id))
        store.audit(c, actor, "vs.checkout", project_id, {"project_id": project_id, "seq": r["seq"]})
    _sync_settings(project_id)
    return _view(project_id)


def branches(project_id: str) -> list[dict]:
    """Leaf revisions (no children): the tips of every kept branch, with whether the pointer is on that line."""
    revs = store.list_revisions(project_id)
    parents = {r["parent_id"] for r in revs}
    cur = (store.get_project(project_id) or {}).get("current_revision_id")
    by_id = {r["id"]: r for r in revs}
    ancestors = set()
    x = cur
    while x:
        ancestors.add(x)
        x = by_id[x]["parent_id"]
    return [{"revision_id": r["id"], "seq": r["seq"], "active": r["id"] == cur or r["id"] in ancestors}
            for r in revs if r["id"] not in parents]
