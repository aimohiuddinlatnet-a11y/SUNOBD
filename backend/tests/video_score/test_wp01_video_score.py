"""WP-01: schemas, vs_* store, revisions, rights. Temp DB per test, fake data only (no real video, no GPU)."""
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
from app.video_score import register_video_score, revisions, rights, store  # noqa: E402
from app.video_score.models import (Attestation, Cue, CueSheet, HitPoint, ProjectSettings, SceneSegment,  # noqa: E402
                                    Take, VideoAsset)

SECRET_PATH = r"C:\Users\someone\private\movie_final.mp4"
DIALOGUE = "i will find you and i will kill you"


@pytest.fixture()
def fresh(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="vstest_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    yield tmp
    if db._db is not None:
        db._db.close()


def reopen(monkeypatch):
    """Simulate a process restart: drop the connection and the 'schema applied' caches."""
    db._db.close()
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)


def code_of(fn, *a, **k):
    with pytest.raises(L23Error) as ei:
        fn(*a, **k)
    return ei.value.code


ATT = {"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}


def make_asset(att=ATT, attest=True, duration_us=60_000_000):
    aid = None
    if attest:
        aid = rights.record_attestation(att)["id"]
    a = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path=SECRET_PATH, sha256="ab" * 32,
                   fps_num=25, fps_den=1, duration_us=duration_us, rights_attestation_id=aid, status="ready")
    store.insert_video_asset(a)
    if aid:
        rights.bind_attestation(aid, a.id)
    return a.id


def make_project(asset_id=None):
    asset_id = asset_id or make_asset()
    return revisions.create_project(asset_id, "demo", "scene_sync")


def cue(i, start, end, **kw):
    return Cue(id=f"cue{i}", idx=i, start_us=start, end_us=end, prompt=DIALOGUE, **kw)


def seed_cues(p):
    """Revision 2 = two cues and a hit point."""
    sheet = CueSheet.model_validate_json(store.get_cuesheet(p["current_revision_id"]).to_json())
    sheet.cues = [cue(0, 0, 10_000_000), cue(1, 10_000_000, 20_000_000)]
    sheet.hit_points = [HitPoint(id="h1", cue_id="cue1", target_us=10_000_000, kind="cut")]
    return revisions.commit(p["id"], p["current_revision_id"], "cuesheet.draft", {}, sheet, "system")


# --- schema ---------------------------------------------------------------------------------------------------
def test_schema_versioned_and_idempotent(fresh, monkeypatch):
    assert store.schema_version() == 1
    reopen(monkeypatch)
    assert store.schema_version() == 1
    with db._lock:
        n = db.get_db().execute("SELECT COUNT(*) FROM vs_schema").fetchone()[0]
    assert n == 1


def test_tables_exist(fresh):
    store.schema_version()
    with db._lock:
        names = {r[0] for r in db.get_db().execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("video_asset", "scene_segment", "cue_sheet", "cue", "hit_point", "intensity_curve", "score_project",
              "score_revision", "take", "attestation"):
        assert f"vs_{t}" in names


def test_models_reject_unknown_and_mistyped_fields():
    with pytest.raises(ValidationError):
        Cue(id="c", idx=0, start_us=0, end_us=10, bogus=1)
    with pytest.raises(ValidationError):
        Cue(id="c", idx=0, start_us=0.5, end_us=10)  # float seconds-style time rejected (strict int)
    with pytest.raises(ValidationError):
        Cue(id="c", idx=0, start_us="0", end_us=10)  # no coercion
    with pytest.raises(ValidationError):
        Cue(id="c", idx=0, start_us=10, end_us=10)
    with pytest.raises(ValidationError):
        Attestation(owns_or_licensed=True, third_party_music_present=False, extra=True)
    with pytest.raises(ValidationError):
        Attestation(owns_or_licensed="yes", third_party_music_present=False)
    with pytest.raises(ValidationError):
        ProjectSettings(sync_strength=1.5)
    with pytest.raises(ValidationError):
        CueSheet(video_id="v", schema_version=2)
    with pytest.raises(ValidationError):
        CueSheet.model_validate({"video_id": "v", "cues": [], "hit_points": [], "nope": 1})
    with pytest.raises(ValidationError):
        CueSheet(video_id="v", hit_points=[HitPoint(id="h", cue_id="missing", target_us=0, kind="cut")])
    with pytest.raises(ValidationError):
        SceneSegment(id="s", video_id="v", idx=0, start_frame=5, end_frame=1, start_us=0, end_us=1, boundary_conf=1.0)
    assert CueSheet(video_id="v").schema_version == 1


def test_canonical_json_is_stable():
    a = CueSheet(video_id="v", cues=[cue(0, 0, 5)])
    b = CueSheet.model_validate_json(a.to_json())
    assert a.to_json() == b.to_json()
    assert "schema_version" in json.loads(a.to_json())


def test_edit_with_unknown_field_rejected_and_nothing_written(fresh):
    p = seed_cues(make_project())
    before = len(store.list_revisions(p["project_id"]))
    code = code_of(revisions.edit, p["project_id"], p["revision_id"],
                   [{"op": "cue.update", "cue_id": "cue0", "fields": {"bogus": 1}}])
    assert code == ErrorCode.INVALID_INPUT
    assert len(store.list_revisions(p["project_id"])) == before


# --- persistence ----------------------------------------------------------------------------------------------
def test_persistence_across_reopen(fresh, monkeypatch):
    aid = make_asset()
    p = revisions.create_project(aid, "demo", "precision", ProjectSettings(genre="orchestral", sync_strength=0.8))
    v = seed_cues(p)
    scenes = [SceneSegment(id="s0", video_id=aid, idx=0, start_frame=0, end_frame=100, start_us=0, end_us=4_000_000,
                           boundary_type="start", boundary_conf=1.0)]
    store.replace_scenes(aid, scenes)
    take = store.insert_take(Take(id="t1", cue_id="cue0", project_id=p["id"], audio_path=r"C:\x\t1.wav",
                                  sample_rate=48000, duration_samples=480000, ace_model="turbo-test",
                                  params={"seed": 7}, seed=7))
    reopen(monkeypatch)
    p2 = store.get_project(p["id"])
    assert p2["mode"] == "precision" and p2["settings"]["genre"] == "orchestral"
    assert p2["current_revision_id"] == v["revision_id"]
    assert store.get_cuesheet(v["revision_id"]).cues[1].id == "cue1"
    assert [s["id"] for s in store.list_scenes(aid)] == ["s0"]
    assert store.get_take("t1")["ace_model"] == "turbo-test" and take["params"] == {"seed": 7}
    assert store.get_video_asset(aid)["duration_us"] == 60_000_000
    assert [r["seq"] for r in store.list_revisions(p["id"])] == [1, 2]


def test_paths_not_returned_by_default(fresh):
    aid = make_asset()
    assert "path" not in store.get_video_asset(aid)
    assert store.get_video_asset(aid, include_path=True)["path"] == SECRET_PATH
    p = make_project(aid)
    store.insert_take(Take(id="t", cue_id="c", project_id=p["id"], audio_path="/x/y.wav", sample_rate=1, duration_samples=1))
    assert "audio_path" not in store.get_take("t")


# --- undo / redo / branching ----------------------------------------------------------------------------------
def test_undo_redo_pointer(fresh):
    p = seed_cues(make_project())
    pid = p["project_id"]
    e1 = revisions.edit(pid, p["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "A"}}])
    e2 = revisions.edit(pid, e1["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "B"}}])
    assert e2["cuesheet"]["cues"][0]["title"] == "B" and e2["seq"] == 4
    u = revisions.undo(pid)
    assert u["revision_id"] == e1["revision_id"] and u["cuesheet"]["cues"][0]["title"] == "A" and u["can_redo"]
    u = revisions.undo(pid)
    assert u["revision_id"] == p["revision_id"] and u["cuesheet"]["cues"][0]["title"] == ""
    r = revisions.redo(pid)
    assert r["revision_id"] == e1["revision_id"]
    r = revisions.redo(pid)
    assert r["revision_id"] == e2["revision_id"] and not r["can_redo"]
    assert code_of(revisions.redo, pid) == ErrorCode.INVALID_INPUT
    assert len(store.list_revisions(pid)) == 4  # undo/redo created nothing


def test_undo_at_root_refused(fresh):
    p = make_project()
    assert code_of(revisions.undo, p["id"]) == ErrorCode.INVALID_INPUT
    assert revisions.current(p["id"])["can_undo"] is False


def test_edit_after_undo_branches_and_keeps_old_branch(fresh):
    p = seed_cues(make_project())
    pid, base = p["project_id"], p["revision_id"]
    a = revisions.edit(pid, base, [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "A"}}])
    revisions.undo(pid)
    b = revisions.edit(pid, base, [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "B"}}])
    assert b["can_redo"] is False  # redo branch dropped from the pointer's view
    assert code_of(revisions.redo, pid) == ErrorCode.INVALID_INPUT
    revs = store.list_revisions(pid)
    assert len(revs) == 4  # branch A still there
    assert {r["parent_id"] for r in revs if r["seq"] in (3, 4)} == {base}
    assert len(revisions.branches(pid)) == 2
    c = revisions.checkout(pid, a["revision_id"])
    assert c["cuesheet"]["cues"][0]["title"] == "A"
    assert revisions.undo(pid)["revision_id"] == base


def test_stale_base_is_409(fresh):
    p = seed_cues(make_project())
    pid = p["project_id"]
    revisions.edit(pid, p["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "A"}}])
    with pytest.raises(L23Error) as ei:
        revisions.edit(pid, p["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "Z"}}])
    assert ei.value.status == 409


def test_pointer_survives_reopen(fresh, monkeypatch):
    p = seed_cues(make_project())
    pid = p["project_id"]
    revisions.edit(pid, p["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "A"}}])
    revisions.undo(pid)
    reopen(monkeypatch)
    assert revisions.current(pid)["revision_id"] == p["revision_id"]
    assert revisions.redo(pid)["cuesheet"]["cues"][0]["title"] == "A"


def test_hit_and_move_ops(fresh):
    p = seed_cues(make_project())
    pid = p["project_id"]
    r = revisions.edit(pid, p["revision_id"], [
        {"op": "hit.add", "hit": {"id": "h2", "cue_id": "cue0", "target_us": 5_000_000, "kind": "accent"}},
        {"op": "hit.update", "hit_id": "h1", "fields": {"weight": 0.9}},
        {"op": "cue.move", "cue_id": "cue1", "start_us": 11_000_000, "end_us": 21_000_000}])
    hits = {h["id"]: h for h in r["cuesheet"]["hit_points"]}
    assert set(hits) == {"h1", "h2"} and hits["h1"]["weight"] == 0.9
    r = revisions.edit(pid, r["revision_id"], [{"op": "hit.remove", "hit_id": "h2"}])
    assert [h["id"] for h in r["cuesheet"]["hit_points"]] == ["h1"]
    assert code_of(revisions.edit, pid, r["revision_id"], [{"op": "hit.remove", "hit_id": "nope"}]) == ErrorCode.INVALID_INPUT
    assert code_of(revisions.edit, pid, r["revision_id"], [{"op": "cue.split", "cue_id": "cue0"}]) == ErrorCode.INVALID_INPUT


# --- non-destructive ------------------------------------------------------------------------------------------
def test_old_revisions_unchanged_byte_for_byte(fresh):
    p = seed_cues(make_project())
    pid = p["project_id"]
    ids = [r["id"] for r in store.list_revisions(pid)]
    snap = {i: store.raw_revision_bytes(i) for i in ids}
    cur = p["revision_id"]
    for n in range(3):
        cur = revisions.edit(pid, cur, [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": f"t{n}"}}])["revision_id"]
    revisions.undo(pid)
    revisions.undo(pid)
    revisions.edit(pid, store.get_project(pid)["current_revision_id"],
                   [{"op": "cue.update", "cue_id": "cue1", "fields": {"title": "x"}}])
    for i in ids:
        assert store.raw_revision_bytes(i) == snap[i]


def test_revision_rows_are_immutable_in_db(fresh):
    p = seed_cues(make_project())
    rid = p["revision_id"]
    with db._lock:
        c = db.get_db()
        for sql in ("UPDATE vs_score_revision SET op='x' WHERE id=?", "DELETE FROM vs_score_revision WHERE id=?",
                    "UPDATE vs_cue_sheet SET snapshot_json='{}' WHERE revision_id=?",
                    "DELETE FROM vs_cue WHERE revision_id=?", "UPDATE vs_hit_point SET weight=0 WHERE revision_id=?"):
            with pytest.raises(Exception, match="immutable"):
                c.execute(sql, (rid,))


def test_snapshot_tamper_detected(fresh, monkeypatch):
    p = seed_cues(make_project())
    with db._lock:
        c = db.get_db()
        c.execute("DROP TRIGGER vs_cue_sheet_no_update")
        c.execute("UPDATE vs_cue_sheet SET snapshot_json = replace(snapshot_json, 'cue0', 'cueX') WHERE revision_id=?",
                  (p["revision_id"],))
        c.commit()
    assert code_of(store.get_cuesheet, p["revision_id"]) == ErrorCode.INVALID_INPUT


# --- rights ---------------------------------------------------------------------------------------------------
def test_attestation_required_for_analysis_generation_export(fresh):
    aid = make_asset(attest=False)
    for purpose in rights.PURPOSES:
        assert code_of(rights.check_video_attestation, aid, purpose) == ErrorCode.RIGHTS_REQUIRED
    assert code_of(revisions.create_project, aid, "demo", "emotional") == ErrorCode.RIGHTS_REQUIRED
    assert code_of(rights.check_video_attestation, "unknown", "analysis") == ErrorCode.RIGHTS_REQUIRED
    assert code_of(rights.check_video_attestation, aid, "bogus") == ErrorCode.INVALID_INPUT


def test_attestation_must_claim_ownership(fresh):
    assert code_of(rights.record_attestation, {"owns_or_licensed": False, "third_party_music_present": False}) \
        == ErrorCode.RIGHTS_REQUIRED
    assert code_of(rights.record_attestation, {"owns_or_licensed": True}) == ErrorCode.INVALID_INPUT
    assert code_of(rights.record_attestation, {**ATT, "extra": 1}) == ErrorCode.INVALID_INPUT


def test_attested_asset_passes_and_revoke_blocks(fresh):
    aid = make_asset()
    att = rights.check_video_attestation(aid, "analysis")
    assert att["owns_or_licensed"] and att["asset_id"] == aid
    rights.revoke_attestation(att["id"])
    assert code_of(rights.check_video_attestation, aid, "export") == ErrorCode.RIGHTS_REQUIRED


def test_attestation_binds_to_one_asset(fresh):
    a1 = make_asset()
    a2 = make_asset(attest=False)
    att = store.get_video_asset(a1)["rights_attestation_id"]
    assert code_of(rights.bind_attestation, att, a2) == ErrorCode.INVALID_INPUT


def test_reference_audio_gate(fresh):
    default = make_asset()  # allow_reference_audio False
    assert code_of(rights.check_reference_audio, default) == ErrorCode.RIGHTS_REQUIRED
    ok = make_asset({**ATT, "allow_reference_audio": True})
    assert rights.check_reference_audio(ok)["allow_reference_audio"] is True
    music = make_asset({**ATT, "allow_reference_audio": True, "third_party_music_present": True})
    assert code_of(rights.check_reference_audio, music) == ErrorCode.RIGHTS_REQUIRED
    licensed = make_asset({**ATT, "allow_reference_audio": True, "third_party_music_present": True,
                           "third_party_music_licensed": True})
    assert rights.check_reference_audio(licensed)
    no_att = make_asset(attest=False)
    assert code_of(rights.check_reference_audio, no_att) == ErrorCode.RIGHTS_REQUIRED
    # flag on but attestation later revoked
    rights.revoke_attestation(store.get_video_asset(ok)["rights_attestation_id"])
    assert code_of(rights.check_reference_audio, ok) == ErrorCode.RIGHTS_REQUIRED


# --- audit ----------------------------------------------------------------------------------------------------
def test_audit_chain_intact_and_events_present(fresh):
    p = seed_cues(make_project())
    revisions.edit(p["project_id"], p["revision_id"], [{"op": "cue.update", "cue_id": "cue0", "fields": {"title": "A"}}])
    revisions.undo(p["project_id"])
    revisions.redo(p["project_id"])
    aid = make_asset()
    with pytest.raises(L23Error):
        rights.check_reference_audio(aid)
    rights.check_video_attestation(aid, "analysis")
    chain = l23_store.verify_audit_chain()
    assert chain["ok"] and chain["count"] >= 8
    actions = {e["action"] for e in l23_store.list_audit(500)["items"]}
    assert {"vs.attestation.record", "vs.attestation.bind", "vs.project.create", "vs.revision", "vs.undo", "vs.redo",
            "vs.reference_audio.denied"} <= actions


def test_audit_chain_intact_after_reopen_and_detects_tamper(fresh, monkeypatch):
    make_project()
    reopen(monkeypatch)
    assert l23_store.verify_audit_chain()["ok"]
    with db._lock:
        c = db.get_db()
        c.execute("DROP TRIGGER audit_event_no_update")
        c.execute("UPDATE audit_event SET action='vs.hacked' WHERE id=1")
        c.commit()
    assert l23_store.verify_audit_chain()["ok"] is False


def test_rolled_back_operation_leaves_no_audit_row(fresh):
    p = seed_cues(make_project())
    n = l23_store.verify_audit_chain()["count"]
    with pytest.raises(L23Error):
        revisions.edit(p["project_id"], "stale-id", [{"op": "hit.remove", "hit_id": "h1"}])
    assert l23_store.verify_audit_chain()["count"] == n


def test_no_path_or_dialogue_in_audit(fresh):
    aid = make_asset({**ATT, "allow_reference_audio": True})
    p = revisions.create_project(aid, "demo", "scene_sync")
    p = seed_cues({"id": p["id"], "current_revision_id": p["current_revision_id"]})
    revisions.edit(p["project_id"], p["revision_id"],
                   [{"op": "cue.update", "cue_id": "cue0", "fields": {"prompt": DIALOGUE, "lyrics": DIALOGUE}}])
    revisions.undo(p["project_id"])
    rights.check_reference_audio(aid)
    with pytest.raises(L23Error):
        rights.check_video_attestation(make_asset(attest=False), "export")
    store.soft_delete_project(p["project_id"])
    blob = json.dumps(l23_store.list_audit(500)["items"]).lower()
    for needle in ("movie_final", "private", "someone", ".mp4", "users\\\\", "kill you", "find you"):
        assert needle not in blob
    assert l23_store.verify_audit_chain()["ok"]


def test_register_includes_router_under_prefix():
    included = []

    class App:
        def include_router(self, r, **kw):
            included.append((r, kw))
    assert register_video_score(App()) is True
    assert len(included) == 1
    assert any(getattr(rt, "path", "").startswith("/api/video-score") for rt in included[0][0].routes)
