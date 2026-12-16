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
from .models import Author, CueSheet, ProjectSettings, Mode, Cue, HitPoint, RevisionOp, ScoreProject


def _project_row(c, project_id: str):
    r = c.execute("SELECT * FROM vs_score_project WHERE id=? AND deleted=0", (project_id,)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    return r


def _view(project_id: str) -> dict:
    p = store.get_project(project_id)
    rev = store.get_revision(p["current_revision_id"])  # type: ignore[index]
    return {"project_id": project_id, "revision_id": rev["id"], "seq": rev["seq"],  # type: ignore[index]
            "cuesheet": json.loads(store.get_cuesheet(rev["id"]).to_json()),  # type: ignore[union-attr,index]
            "can_undo": rev["parent_id"] is not None,  # type: ignore[index]
            "can_redo": bool(store.get_redo_stack(project_id))}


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
                     fps=fps or (f"{asset['fps_num']}/{asset['fps_den']}" if asset["fps_num"] else ""))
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
def _op_cue_update(sheet: dict, op: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    patch = op.get("fields", {})
    if not isinstance(patch, dict) or {"id", "idx"} & set(patch):
        raise L23Error(ErrorCode.INVALID_INPUT, "cue.update fields must be a dict without id or idx")
    cue.update(patch)


def _op_cue_move(sheet: dict, op: dict) -> None:
    cue = _find(sheet["cues"], op["cue_id"], "cue")
    cue["start_us"], cue["end_us"] = op["start_us"], op["end_us"]


def _op_hit_add(sheet: dict, op: dict) -> None:
    hit = dict(op["hit"])
    hit.setdefault("id", store.new_id())
    sheet["hit_points"].append(hit)


def _op_hit_update(sheet: dict, op: dict) -> None:
    hit = _find(sheet["hit_points"], op["hit_id"], "hit point")
    patch = op.get("fields", {})
    if not isinstance(patch, dict) or "id" in patch:
        raise L23Error(ErrorCode.INVALID_INPUT, "hit.update fields must be a dict without id")
    hit.update(patch)


def _op_hit_remove(sheet: dict, op: dict) -> None:
    _find(sheet["hit_points"], op["hit_id"], "hit point")
    sheet["hit_points"] = [h for h in sheet["hit_points"] if h["id"] != op["hit_id"]]


def _find(items: list[dict], item_id: Any, what: str) -> dict:
    for it in items:
        if it["id"] == item_id:
            return it
    raise L23Error(ErrorCode.INVALID_INPUT, f"unknown {what} id")


_OPS: dict[str, Callable[[dict, dict], None]] = {
    "cue.update": _op_cue_update, "cue.move": _op_cue_move, "hit.add": _op_hit_add,
    "hit.update": _op_hit_update, "hit.remove": _op_hit_remove,
}


def edit(project_id: str, base_revision_id: str, ops: list[dict], author: Author = "user",
         actor: str = "ui") -> dict:
    """Apply ops (cue.update, cue.move, hit.add, hit.update, hit.remove) to the current cue sheet as ONE new
    revision. Other ops of the architecture (cue.split, cue.merge, settings.update, curve.update) are reserved."""
    if not isinstance(ops, list) or not ops:
        raise L23Error(ErrorCode.INVALID_INPUT, "ops must be a non-empty list")
    p = store.get_project(project_id)
    if p is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    if p["current_revision_id"] != base_revision_id:
        raise _stale()
    sheet = json.loads(store.get_cuesheet(base_revision_id).to_json())  # type: ignore[union-attr]
    for op in ops:
        fn = _OPS.get(op.get("op")) if isinstance(op, dict) else None
        if fn is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unsupported op")
        try:
            fn(sheet, op)
        except KeyError:
            raise L23Error(ErrorCode.INVALID_INPUT, "op is missing a required field") from None
    try:
        new_sheet = CueSheet.model_validate_json(json.dumps(sheet))
    except Exception:
        raise L23Error(ErrorCode.INVALID_INPUT, "edit produces an invalid cue sheet") from None
    return commit(project_id, base_revision_id, ops[0]["op"], {"ops": ops}, new_sheet, author, actor)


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
