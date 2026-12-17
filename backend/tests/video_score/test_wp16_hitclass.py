"""WP-16: hit classes (mandatory / preferred / optional), origin, accent_ok, recipe and class_source.

Covers: strict round trip, per-mode defaults, legacy payloads (no hit_class key) loading with the per-mode default,
undo/redo of a class change, INVALID_INPUT on bad values, locked cues, and redraft never overwriting user classes.
Fixture data only (synthetic scenes and curve, temp DB). No GPU, no audio, no network.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app import db  # noqa: E402
from app.l23 import ErrorCode, L23Error, store as l23_store  # noqa: E402
from app.video_score import cuesheet as cs, revisions, rights, store  # noqa: E402
from app.video_score.models import (Cue, CueSheet, HitPoint, ProjectSettings, VideoAsset)  # noqa: E402

ATT = {"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}


@pytest.fixture()
def fresh(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="hitclass_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    yield tmp
    if db._db is not None:
        db._db.close()


def code_of(fn, *a, **k):
    with pytest.raises(L23Error) as ei:
        fn(*a, **k)
    return ei.value.code


def make_project(mode="precision"):
    aid = rights.record_attestation(ATT)["id"]
    a = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path="C:/fixture/clip.mp4", sha256="cd" * 32,
                   fps_num=25, fps_den=1, duration_us=60_000_000, rights_attestation_id=aid, status="ready")
    store.insert_video_asset(a)
    rights.bind_attestation(aid, a.id)
    return revisions.create_project(a.id, "demo", mode)


def seed(p, hits, cues=None):
    """Commit a revision holding the given hit dicts (two cues: [0,30 s) and [30 s,60 s))."""
    sheet = CueSheet.model_validate_json(store.get_cuesheet(p["current_revision_id"]).to_json())
    sheet.cues = cues or [Cue(id="c0", idx=0, start_us=0, end_us=30_000_000),
                          Cue(id="c1", idx=1, start_us=30_000_000, end_us=60_000_000)]
    sheet.hit_points = [HitPoint.model_validate(h) for h in hits]
    return revisions.commit(p["id"], p["current_revision_id"], "cuesheet.draft", {}, sheet, "system")


def hit_of(view, hit_id):
    return next(h for h in view["cuesheet"]["hit_points"] if h["id"] == hit_id)


def scenes(bounds, types):
    out = []
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        out.append({"id": f"sc{i}", "video_id": "vid", "idx": i, "start_us": int(a * 1e6), "end_us": int(b * 1e6),
                    "boundary_type": "start" if i == 0 else types[i - 1], "boundary_conf": 0.9,
                    "motion_mean": 0.3, "motion_peak": 0.5})
    return out


MIXED = scenes([0, 4, 9, 12, 20, 26, 31, 38, 45, 60], ["cut", "cut", "fade", "cut", "dissolve", "cut", "cut", "cut"])
CURVE = [0.2] * 100 + [0.4] * 100 + [0.9] * 100 + [0.3] * 300


def draft(mode, **kw):
    return cs.draft_cuesheet("vid", 60_000_000, "25/1", MIXED, ProjectSettings(), mode, curve=CURVE, **kw)


# --- schema --------------------------------------------------------------------------------------------------
def test_round_trip_keeps_every_wp16_field():
    h = HitPoint(id="h1", cue_id="c", target_us=5_000_000, kind="cut", hit_class="optional", origin="vlm",
                 accent_ok=False, recipe="dissolve_swell", class_source="user")
    again = HitPoint.model_validate_json(h.to_json())
    assert again == h and again.hit_class == "optional" and again.accent_ok is False
    sheet = CueSheet(video_id="v", cues=[Cue(id="c", idx=0, start_us=0, end_us=10)], hit_points=[h])
    back = CueSheet.model_validate_json(sheet.to_json())
    assert back.hit_points[0].model_dump() == h.model_dump()
    assert sheet.to_json() == CueSheet.model_validate_json(sheet.to_json()).to_json()  # canonical, stable


def test_model_defaults_and_strict_types():
    h = HitPoint(id="h", cue_id="c", target_us=0, kind="cut")
    assert (h.hit_class, h.origin, h.accent_ok, h.recipe, h.class_source) == ("preferred", "scene", True, None,
                                                                              "default")
    with pytest.raises(ValidationError):
        HitPoint(id="h", cue_id="c", target_us=0, kind="cut", hit_class="required")
    with pytest.raises(ValidationError):
        HitPoint(id="h", cue_id="c", target_us=0, kind="cut", origin="magic")
    with pytest.raises(ValidationError):
        HitPoint(id="h", cue_id="c", target_us=0, kind="cut", recipe="drum_fill")
    with pytest.raises(ValidationError):
        HitPoint(id="h", cue_id="c", target_us=0, kind="cut", accent_ok="no")  # strict bool, no coercion
    with pytest.raises(ValidationError):
        HitPoint(id="h", cue_id="c", target_us=0, kind="cut", class_source="system")


def test_old_payload_without_wp16_keys_still_loads_with_fallback_defaults():
    legacy = {"id": "h", "cue_id": "c", "target_us": 5_000_000, "kind": "accent", "weight": 0.7}
    h = HitPoint.model_validate(legacy)
    assert h.hit_class == "preferred" and h.class_source == "default" and "hit_class" not in h.model_dump(
        exclude_unset=True)


# --- per-mode defaults ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode,kind,origin,expected", [
    ("precision", "cut", "scene", "preferred"),
    ("precision", "accent", "scene", "preferred"),
    ("precision", "climax", "system", "mandatory"),
    ("precision", "ending", "system", "mandatory"),
    ("precision", "accent", "user", "mandatory"),
    ("scene_sync", "cut", "scene", "preferred"),
    ("scene_sync", "climax", "system", "preferred"),
    ("scene_sync", "accent", "user", "preferred"),
    ("emotional", "climax", "system", "preferred"),
    ("emotional", "ending", "system", "preferred"),
    ("emotional", "accent", "user", "optional"),
])
def test_default_hit_class_table(mode, kind, origin, expected):
    assert cs.default_hit_class(mode, kind, origin) == expected


def test_precision_draft_defaults_scene_cuts_preferred_and_manual_marker_mandatory():
    sheet, _ = draft("precision", markers=[{"t_us": 7_500_000, "kind": "impact"}])
    by_t = {h.target_us: h for h in sheet.hit_points}
    manual = by_t[7_500_000]
    assert (manual.origin, manual.hit_class, manual.class_source) == ("user", "mandatory", "default")
    assert manual.recipe == "cut_hit"
    cut = by_t[4_000_000]  # scene boundary, cut
    assert (cut.origin, cut.hit_class, cut.recipe) == ("scene", "preferred", "cut_hit")
    fade = by_t[12_000_000]  # fade boundary becomes an accent hit
    assert (fade.kind, fade.hit_class, fade.recipe) == ("accent", "preferred", "fade_out_in")
    dis = by_t[26_000_000]  # dissolve boundary
    assert (dis.kind, dis.recipe) == ("accent", "dissolve_swell")


def test_precision_user_climax_is_mandatory_and_system_draft_adds_no_mandatory_scene_hit():
    settings = ProjectSettings(climax_us=26_000_000)
    sheet, _ = cs.draft_cuesheet("vid", 60_000_000, "25/1", MIXED, settings, "precision", curve=CURVE)
    climax = next(h for h in sheet.hit_points if h.kind == "climax")
    assert (climax.hit_class, climax.origin) == ("mandatory", "user")
    assert all(h.hit_class == "preferred" for h in sheet.hit_points if h.origin == "scene")


def test_scene_sync_defaults_are_preferred_and_recipes_follow_boundary():
    sheet, _ = draft("scene_sync", markers=[{"t_us": 30_000_000, "kind": "accent"}])
    assert sheet.hit_points and all(h.hit_class == "preferred" for h in sheet.hit_points)
    assert {h.origin for h in sheet.hit_points} <= {"scene", "system", "user"}
    end = next(h for h in sheet.hit_points if h.kind == "ending")
    assert (end.origin, end.recipe) == ("system", "fade_out_in")


def test_emotional_defaults_climax_ending_preferred_and_user_marker_optional(fresh):
    sheet, _ = draft("emotional")  # emotional drafts only climax and ending hits
    assert {h.kind for h in sheet.hit_points} == {"climax", "ending"}
    assert all(h.hit_class == "preferred" and h.recipe != "cut_hit" for h in sheet.hit_points)
    p = seed(make_project("emotional"), [])
    v = revisions.edit(p["project_id"], p["revision_id"], [
        {"op": "hit.add", "hit": {"id": "m", "cue_id": "c0", "target_us": 12_000_000, "kind": "accent"}}])
    assert hit_of(v, "m")["hit_class"] == "optional"


# --- legacy (pre-WP-16) stored revisions ----------------------------------------------------------------------
def write_legacy_revision(project_id, parent_id, sheet_dict):
    """A revision row whose stored snapshot has no WP-16 keys, as written before this change."""
    snap = json.dumps(sheet_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = store.sha256_text(snap)
    rid = store.new_id()
    with store.transaction() as c:
        seq = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM vs_score_revision WHERE project_id=?",
                        (project_id,)).fetchone()[0]
        c.execute("INSERT INTO vs_cue_sheet (revision_id, sha256, snapshot_json) VALUES (?,?,?)", (rid, digest, snap))
        c.execute("INSERT INTO vs_score_revision (id, project_id, parent_id, seq, created_at, author, op,"
                  " op_payload_json, cuesheet_sha256) VALUES (?,?,?,?,?,?,?,?,?)",
                  (rid, project_id, parent_id, seq, store.now_iso(), "system", "cuesheet.draft", "{}", digest))
        c.execute("UPDATE vs_score_project SET current_revision_id=? WHERE id=?", (rid, project_id))
    return rid


def legacy_dict(video_id):
    sheet = CueSheet(video_id=video_id, duration_us=60_000_000, cues=[
        Cue(id="c0", idx=0, start_us=0, end_us=60_000_000)],
        hit_points=[HitPoint(id="climax", cue_id="c0", target_us=40_000_000, kind="climax"),
                    HitPoint(id="cut", cue_id="c0", target_us=10_000_000, kind="cut"),
                    HitPoint(id="imp", cue_id="c0", target_us=20_000_000, kind="impact")])
    d = json.loads(sheet.to_json())
    for h in d["hit_points"]:
        for k in ("hit_class", "origin", "accent_ok", "recipe", "class_source"):
            h.pop(k)
    return d


@pytest.mark.parametrize("mode,expect", [
    ("precision", {"climax": "mandatory", "cut": "preferred", "imp": "preferred"}),
    ("scene_sync", {"climax": "preferred", "cut": "preferred", "imp": "preferred"}),
    ("emotional", {"climax": "preferred", "cut": "optional", "imp": "optional"}),
])
def test_legacy_cuesheet_loads_with_per_mode_defaults_and_store_unchanged(fresh, mode, expect):
    p = make_project(mode)
    rid = write_legacy_revision(p["id"], p["current_revision_id"], legacy_dict(p["video_id"]))
    before = store.raw_revision_bytes(rid)
    view = revisions.current(p["id"])
    assert view["revision_id"] == rid
    assert {h["id"]: h["hit_class"] for h in view["cuesheet"]["hit_points"]} == expect
    assert all(h["class_source"] == "default" for h in view["cuesheet"]["hit_points"])
    assert store.raw_revision_bytes(rid) == before  # the view never rewrites history
    assert "hit_class" not in store.conn().execute(
        "SELECT snapshot_json FROM vs_cue_sheet WHERE revision_id=?", (rid,)).fetchone()[0]


def test_legacy_hits_are_persisted_with_their_default_on_next_edit(fresh):
    p = make_project("precision")
    rid = write_legacy_revision(p["id"], p["current_revision_id"], legacy_dict(p["video_id"]))
    view = revisions.edit(p["id"], rid, [{"op": "hit.update", "hit_id": "cut", "fields": {"weight": 0.8}}])
    stored = store.get_cuesheet(view["revision_id"])
    assert {h.id: h.hit_class for h in stored.hit_points} == {"climax": "mandatory", "cut": "preferred",
                                                              "imp": "preferred"}
    assert all(h.class_source == "default" for h in stored.hit_points)


# --- class changes as revisions -------------------------------------------------------------------------------
def test_class_change_is_a_normal_undoable_revision(fresh):
    p = seed(make_project("precision"), [{"id": "h1", "cue_id": "c0", "target_us": 10_000_000, "kind": "cut"}])
    pid = p["project_id"]
    n_before = len(store.list_revisions(pid))
    v = revisions.edit(pid, p["revision_id"], [{"op": "hit.update", "hit_id": "h1",
                                                "fields": {"hit_class": "mandatory"}}])
    assert len(store.list_revisions(pid)) == n_before + 1
    assert store.get_revision(v["revision_id"])["op"] == "hit.update"
    h = hit_of(v, "h1")
    assert (h["hit_class"], h["class_source"]) == ("mandatory", "user")
    u = revisions.undo(pid)
    assert hit_of(u, "h1")["hit_class"] == "preferred" and hit_of(u, "h1")["class_source"] == "default"
    r = revisions.redo(pid)
    assert hit_of(r, "h1")["hit_class"] == "mandatory" and hit_of(r, "h1")["class_source"] == "user"
    assert revisions.current(pid)["can_redo"] is False


def test_class_change_to_each_value_and_back_round_trips(fresh):
    p = seed(make_project("scene_sync"), [{"id": "h1", "cue_id": "c0", "target_us": 10_000_000, "kind": "cut"}])
    cur = p["revision_id"]
    for value in ("optional", "mandatory", "preferred"):
        v = revisions.edit(p["project_id"], cur, [{"op": "hit.update", "hit_id": "h1",
                                                    "fields": {"hit_class": value}}])
        assert hit_of(v, "h1")["hit_class"] == value
        cur = v["revision_id"]


# --- validation -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["required", "", "MANDATORY", None, 1, ["mandatory"]])
def test_unknown_class_rejected_with_invalid_input_and_no_revision(fresh, bad):
    p = seed(make_project("precision"), [{"id": "h1", "cue_id": "c0", "target_us": 10_000_000, "kind": "cut"}])
    n = len(store.list_revisions(p["project_id"]))
    assert code_of(revisions.edit, p["project_id"], p["revision_id"], [
        {"op": "hit.update", "hit_id": "h1", "fields": {"hit_class": bad}}]) == ErrorCode.INVALID_INPUT
    assert code_of(revisions.edit, p["project_id"], p["revision_id"], [
        {"op": "hit.add", "hit": {"id": "h2", "cue_id": "c0", "target_us": 5, "kind": "cut", "hit_class": bad}}]
    ) == ErrorCode.INVALID_INPUT
    assert len(store.list_revisions(p["project_id"])) == n
    assert hit_of(revisions.current(p["project_id"]), "h1")["hit_class"] == "preferred"


def test_system_cannot_set_class_source_through_hit_update(fresh):
    p = seed(make_project("precision"), [{"id": "h1", "cue_id": "c0", "target_us": 10_000_000, "kind": "cut"}])
    assert code_of(revisions.edit, p["project_id"], p["revision_id"], [
        {"op": "hit.update", "hit_id": "h1", "fields": {"class_source": "user"}}]) == ErrorCode.INVALID_INPUT


def test_hit_add_defaults_follow_mode_and_mark_user_origin(fresh):
    p = seed(make_project("precision"), [])
    v = revisions.edit(p["project_id"], p["revision_id"], [
        {"op": "hit.add", "hit": {"id": "m1", "cue_id": "c0", "target_us": 3_000_000, "kind": "accent"}}])
    h = hit_of(v, "m1")
    assert (h["origin"], h["hit_class"], h["class_source"]) == ("user", "mandatory", "default")
    v = revisions.edit(p["project_id"], v["revision_id"], [
        {"op": "hit.add", "hit": {"id": "m2", "cue_id": "c0", "target_us": 4_000_000, "kind": "accent",
                                  "hit_class": "optional"}}])
    assert (hit_of(v, "m2")["hit_class"], hit_of(v, "m2")["class_source"]) == ("optional", "user")


# --- locked cues ----------------------------------------------------------------------------------------------
def test_reclassifying_a_hit_in_a_locked_cue_keeps_the_cue_and_take(fresh):
    cues = [Cue(id="c0", idx=0, start_us=0, end_us=30_000_000, locked=True, gen_status="done", take_id="t-1"),
            Cue(id="c1", idx=1, start_us=30_000_000, end_us=60_000_000)]
    p = seed(make_project("precision"), [{"id": "h1", "cue_id": "c0", "target_us": 10_000_000, "kind": "cut"}],
             cues=cues)
    v = revisions.edit(p["project_id"], p["revision_id"], [
        {"op": "hit.update", "hit_id": "h1", "fields": {"hit_class": "optional"}}])
    cue = next(c for c in v["cuesheet"]["cues"] if c["id"] == "c0")
    assert cue["locked"] is True and cue["gen_status"] == "done" and cue["take_id"] == "t-1"
    assert hit_of(v, "h1")["hit_class"] == "optional"
    # structural edits of a locked cue stay refused, classification is not a structural edit
    assert code_of(revisions.edit, p["project_id"], v["revision_id"], [
        {"op": "cue.delete", "cue_id": "c0"}]) == ErrorCode.INVALID_INPUT


# --- redraft never silently changes user classes --------------------------------------------------------------
def test_redraft_keeps_user_set_class_on_matching_hit():
    first, _ = draft("precision")
    cut = next(h for h in first.hit_points if h.target_us == 4_000_000)
    prev = CueSheet.model_validate_json(first.to_json())
    prev.hit_points = [h.model_copy(update={"hit_class": "optional", "class_source": "user"}) if h.id == cut.id else h
                       for h in prev.hit_points]
    again, rep = draft("scene_sync", previous=prev)  # a mode change would give a different default
    kept = next(h for h in again.hit_points if h.target_us == 4_000_000)
    assert (kept.hit_class, kept.class_source) == ("optional", "user")
    assert rep["carried_hits"]["matched"] >= 1


def test_redraft_keeps_unmatched_mandatory_and_user_hits_instead_of_dropping_them():
    first, _ = draft("precision", markers=[{"t_us": 45_500_000, "kind": "impact"}])
    marker = next(h for h in first.hit_points if h.target_us == 45_500_000)
    assert marker.hit_class == "mandatory"
    prev = CueSheet.model_validate_json(first.to_json())
    other = [s for s in MIXED if s["start_us"] == 4_000_000]  # draft a sheet from fewer scenes: the marker is unmatched
    new, rep = cs.draft_cuesheet("vid", 60_000_000, "25/1", other, ProjectSettings(), "precision", curve=CURVE,
                                 previous=prev)
    kept = [h for h in new.hit_points if h.target_us == 45_500_000]
    assert len(kept) == 1 and kept[0].hit_class == "mandatory"
    assert rep["carried_hits"]["kept_unmatched"] >= 1
    assert len({h.id for h in new.hit_points}) == len(new.hit_points)  # no id collisions after carrying


def test_redraft_without_previous_is_unchanged_default_behaviour():
    a, _ = draft("precision")
    b, rep = cs.draft_cuesheet("vid", 60_000_000, "25/1", MIXED, ProjectSettings(), "precision", curve=CURVE)
    assert a.to_json() == b.to_json()
    assert rep["carried_hits"] == {"matched": 0, "kept_unmatched": 0}


def test_apply_cuesheet_still_validates_and_keeps_classes(fresh):
    p = make_project("precision")
    sheet, _ = cs.draft_cuesheet(p["video_id"], 60_000_000, "25/1", MIXED, ProjectSettings(), "precision",
                                 curve=CURVE, markers=[{"t_us": 33_000_000, "kind": "impact"}])
    view = cs.apply_cuesheet(p["id"], p["current_revision_id"], json.loads(sheet.to_json()), scenes=MIXED)
    m = next(h for h in view["cuesheet"]["hit_points"] if h["target_us"] == 33_000_000)
    assert m["hit_class"] == "mandatory" and m["origin"] == "user"
