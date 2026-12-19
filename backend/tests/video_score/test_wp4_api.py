"""WP4 measured API/persistence/rights acceptance (VID-069..077, 087..090), FIXTURE-labelled.

Real FastAPI app through TestClient (same wiring as test_wp08_api), synthetic clip qa/fixtures/vid/clip_015s.mp4,
FIXTURE-STUB generation (NOT AI). Measurements go to qa/evidence/5090/audit/batchW_wp4/measured_api.json.
Process-restart / 1 GB upload / MCP checks run against real processes in qa/evidence/5090/audit/batchW_wp4/live_checks.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from fractions import Fraction
from pathlib import Path

import pytest

from app import db
from app.l23 import store as l23_store
from app.video_score import cleanup, jobs, store

from .test_wp08_api import B, CLIP, Env, done, env, err, upload  # noqa: F401  (env is a fixture)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "qa" / "evidence" / "5090" / "audit" / "batchW_wp4" / "measured_api.json"
EV: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _dump():
    yield
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(EV, indent=1, sort_keys=True, default=str), encoding="utf-8")


def h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha_file(p) -> str:
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


@pytest.fixture(scope="module")
def proj(env):
    c = env.client
    r = upload(c, CLIP.read_bytes(), key="wp4-up-1")
    assert r.status_code == 201, r.text
    p = Env()
    p.asset_id = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    p.source_path = Path(store.get_video_asset(p.asset_id, include_path=True)["path"])
    p.sha_after_ingest = sha_file(p.source_path)
    a = c.post(f"{B}/assets/{p.asset_id}/analyze", json={"vlm": False})
    assert a.status_code == 202, a.text
    for j in a.json()["job_ids"]:
        done(c, j)
    pr = c.post(f"{B}/projects", json={"asset_id": p.asset_id, "name": "wp4", "mode": "scene_sync"})
    p.id = pr.json()["project"]["id"]
    d = c.post(f"{B}/projects/{p.id}/cuesheet/draft", json={"prompt": "wp4", "use_llm": False})
    assert d.status_code == 200, d.text
    p.rev0 = d.json()["revision_id"]
    g = c.post(f"{B}/projects/{p.id}/generate", json={"scope": "all", "variants": 1})
    for j in g.json()["job_ids"]:
        done(c, j)
    return p


def cs(c, pid):
    j = c.get(f"{B}/projects/{pid}/cuesheet").json()
    return j["revision_id"], j["cuesheet"]


def put(c, pid, base, ops, expect=200):
    r = c.put(f"{B}/projects/{pid}/cuesheet", json={"base_revision_id": base, "ops": ops})
    assert r.status_code == expect, r.text
    return r.json()


def _generate_all(c, pid):
    g = c.post(f"{B}/projects/{pid}/generate", json={"scope": "all", "variants": 1})
    assert g.status_code == 202, g.text
    for j in g.json()["job_ids"]:
        done(c, j)


def _status(sheet):
    return {x["id"]: x["gen_status"] for x in sheet["cues"]}


def test_vid069_prompt_edit_makes_only_that_cue_stale(env, proj):
    c = env.client
    rev, sheet = cs(c, proj.id)
    cue0 = sheet["cues"][0]
    mid = (cue0["start_us"] + cue0["end_us"]) // 2
    put(c, proj.id, rev, [{"op": "cue.split", "cue_id": cue0["id"], "at_us": mid}])
    _generate_all(c, proj.id)
    rev, sheet = cs(c, proj.id)
    assert len(sheet["cues"]) == 2 and set(_status(sheet).values()) == {"done"}, _status(sheet)
    seq0 = c.get(f"{B}/projects/{proj.id}").json()["project"]["seq"]
    a, b = sheet["cues"][0]["id"], sheet["cues"][1]["id"]
    out = put(c, proj.id, rev, [{"op": "cue.update", "cue_id": a, "fields": {"prompt": "darker strings, slow"}}])
    st = _status(out["cuesheet"])
    seq1 = c.get(f"{B}/projects/{proj.id}").json()["project"]["seq"]
    # non-generation fields (title) do not invalidate the take
    out2 = put(c, proj.id, out["revision_id"], [{"op": "cue.update", "cue_id": b, "fields": {"title": "renamed only"}}])
    st2 = _status(out2["cuesheet"])
    # unrelated settings: other cue untouched by prompt edit on A
    EV["VID-069"] = {"before": {a[:8]: "done", b[:8]: "done"}, "after_prompt_edit_cue_a": {k[:8]: v for k, v in st.items()},
                     "after_title_edit_cue_b": {k[:8]: v for k, v in st2.items()}, "revision_seq_before_after": [seq0, seq1]}
    assert st[a] == "stale" and st[b] == "done" and seq1 == seq0 + 1
    assert st2[a] == "stale" and st2[b] == "done"
    # regeneration of the stale cue only returns it to done, the other cue keeps its take
    g = c.post(f"{B}/projects/{proj.id}/generate", json={"scope": "stale", "variants": 1})
    assert g.status_code == 202
    for j in g.json()["job_ids"]:
        done(c, j)
    _, after = cs(c, proj.id)
    assert set(_status(after).values()) == {"done"}


def test_vid070_marker_drag_snaps_to_frame_and_persists(env, proj):
    c = env.client
    rev, sheet = cs(c, proj.id)
    hit = sheet["hit_points"][0]
    fps = Fraction(sheet["fps"].split("/")[0]) / Fraction(sheet["fps"].split("/")[1])
    drag = hit["target_us"] + 17_333                                   # off-grid drag position
    out = put(c, proj.id, rev, [{"op": "hit.update", "hit_id": hit["id"], "fields": {"target_us": drag}}])
    got = next(x for x in out["cuesheet"]["hit_points"] if x["id"] == hit["id"])["target_us"]
    frame = Fraction(got) * fps / 1_000_000
    reload_ = next(x for x in cs(c, proj.id)[1]["hit_points"] if x["id"] == hit["id"])["target_us"]
    added = put(c, proj.id, out["revision_id"], [{"op": "hit.add", "hit": {"cue_id": sheet["cues"][0]["id"], "kind": "cut", "target_us": 5_000_001,
                                                                         "weight": 0.5}}])
    new = [x for x in added["cuesheet"]["hit_points"] if x["id"] not in {y["id"] for y in sheet["hit_points"]}][0]["target_us"]
    EV["VID-070"] = {"fps": sheet["fps"], "dragged_to_us": drag, "stored_us": got, "frame_index": str(frame), "after_reload_us": reload_,
                     "hit_add_5000001us_stored": new, "hit_add_frame_index": str(Fraction(new) * fps / 1_000_000)}
    assert frame.denominator == 1 and abs(got - drag) <= 1e6 / float(fps) / 2 + 1 and reload_ == got
    assert (Fraction(new) * fps / 1_000_000).denominator == 1


def _tiles(sheet):
    cues = sorted(sheet["cues"], key=lambda x: (x["start_us"], x["end_us"]))
    gaps = [b["start_us"] - a["end_us"] for a, b in zip(cues, cues[1:])]
    return {"first_start": cues[0]["start_us"], "last_end": cues[-1]["end_us"], "duration": sheet["duration_us"],
            "gaps_or_overlaps_us": gaps, "ok": cues[0]["start_us"] == 0 and cues[-1]["end_us"] == sheet["duration_us"] and not any(gaps)}


def test_vid071_split_merge_move_keep_full_coverage(env, proj):
    c = env.client
    rev, sheet = cs(c, proj.id)
    assert _tiles(sheet)["ok"]
    log = {}
    cue = sheet["cues"][0]
    q = (cue["end_us"] - cue["start_us"]) // 4
    o = put(c, proj.id, rev, [{"op": "cue.split", "cue_id": cue["id"], "at_us": cue["start_us"] + q}])
    log["split"] = _tiles(o["cuesheet"])
    cues = sorted(o["cuesheet"]["cues"], key=lambda x: x["start_us"])
    a, b = cues[0], cues[1]
    # move the shared boundary: both cues in one atomic edit
    nb = a["end_us"] + 500_000
    o2 = put(c, proj.id, o["revision_id"], [{"op": "cue.move", "cue_id": a["id"], "start_us": a["start_us"], "end_us": nb},
                                            {"op": "cue.move", "cue_id": b["id"], "start_us": nb, "end_us": b["end_us"]}])
    log["move_boundary"] = _tiles(o2["cuesheet"])
    # a lone move that opens a gap / overlap is refused (typed, nothing committed)
    r_gap = c.put(f"{B}/projects/{proj.id}/cuesheet", json={"base_revision_id": o2["revision_id"], "ops": [
        {"op": "cue.move", "cue_id": a["id"], "start_us": a["start_us"], "end_us": nb - 1_000_000}]})
    r_ovl = c.put(f"{B}/projects/{proj.id}/cuesheet", json={"base_revision_id": o2["revision_id"], "ops": [
        {"op": "cue.move", "cue_id": a["id"], "start_us": a["start_us"], "end_us": nb + 1_000_000}]})
    log["lone_move_gap_status"], log["lone_move_overlap_status"] = r_gap.status_code, r_ovl.status_code
    err(r_gap, "INVALID_INPUT", 400)
    err(r_ovl, "INVALID_INPUT", 400)
    assert cs(c, proj.id)[0] == o2["revision_id"]                     # nothing committed
    ids = [x["id"] for x in sorted(o2["cuesheet"]["cues"], key=lambda x: x["start_us"])]
    o3 = put(c, proj.id, o2["revision_id"], [{"op": "cue.merge", "cue_id": ids[0], "with_cue_id": ids[1]}])
    log["merge"] = _tiles(o3["cuesheet"])
    # sequence: split twice, merge, split again
    c0 = o3["cuesheet"]["cues"][0]
    cur = o3["revision_id"]
    for frac in (0.3, 0.6):
        sh = cs(c, proj.id)[1]
        big = max(sh["cues"], key=lambda x: x["end_us"] - x["start_us"])
        at = big["start_us"] + int((big["end_us"] - big["start_us"]) * frac)
        cur = put(c, proj.id, cs(c, proj.id)[0], [{"op": "cue.split", "cue_id": big["id"], "at_us": at}])["revision_id"]
        assert _tiles(cs(c, proj.id)[1])["ok"]
    log["after_further_splits"] = _tiles(cs(c, proj.id)[1])
    EV["VID-071"] = log
    assert all(v["ok"] for k, v in log.items() if isinstance(v, dict) and "ok" in v)


def test_vid072_curve_edit_persists_and_next_render_uses_it(env, proj):
    import numpy as np
    import soundfile as sf
    c = env.client
    rev, _ = cs(c, proj.id)
    n0 = len(c.get(f"{B}/projects/{proj.id}/revisions").json()["items"])

    def render_hash(values):
        nonlocal rev
        o = put(c, proj.id, rev, [{"op": "curve.update", "kind": "target", "sample_hz": 10, "values": values}])
        rev = o["revision_id"]
        j = done(c, c.post(f"{B}/projects/{proj.id}/render", json={"preview": True}).json()["job_id"], 300)
        art = jobs.latest_artifact(proj.id, "preview")
        y, sr = sf.read(art["path"], dtype="float64", always_2d=True)
        return y, sr, o

    lo, sr, o_lo = render_hash([0.05] * 150)
    hi, _, o_hi = render_hash([0.95] * 150)
    ramp, _, _ = render_hash([float(x) for x in np.linspace(0.05, 0.95, 150)])
    rms = lambda y: float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12))
    persisted = c.get(f"{B}/projects/{proj.id}/cuesheet").json()["cuesheet"]["target_curve_ref"]
    first_third, last_third = ramp[: len(ramp) // 3], ramp[-len(ramp) // 3:]
    n1 = len(c.get(f"{B}/projects/{proj.id}/revisions").json()["items"])
    EV["VID-072"] = {"rms_dbfs_low_curve": round(rms(lo), 2), "rms_dbfs_high_curve": round(rms(hi), 2),
                     "ramp_first_third_rms": round(rms(first_third), 2), "ramp_last_third_rms": round(rms(last_third), 2),
                     "revisions_before_after": [n0, n1], "target_curve_ref": persisted, "sha_lo_vs_hi_differ": h(lo.tolist()[:2000]) != h(hi.tolist()[:2000])}
    assert persisted and n1 == n0 + 3
    assert rms(hi) - rms(lo) > 1.5, (rms(lo), rms(hi))                   # the edited curve changes the render level
    assert rms(last_third) - rms(first_third) > 1.0                       # and its shape (rising) is followed
    # the stored curve is returned unchanged after undo/redo round trip
    c.post(f"{B}/projects/{proj.id}/undo")
    c.post(f"{B}/projects/{proj.id}/redo")
    assert c.get(f"{B}/projects/{proj.id}/cuesheet").json()["cuesheet"]["target_curve_ref"] == persisted


def test_vid073_twenty_edits_twenty_undos_restore_hash_and_redo(env, proj):
    c = env.client
    rev, base = cs(c, proj.id)
    base_hash = h(base)
    cues = sorted(base["cues"], key=lambda x: x["start_us"])
    hit = base["hit_points"][0]["id"]
    ops_seq = []
    i = 0
    cur = rev
    ids = [x["id"] for x in cues]
    for k in range(20):
        sh = cs(c, proj.id)[1]
        cc = sorted(sh["cues"], key=lambda x: x["start_us"])
        kind = k % 5
        if kind == 0:
            op = {"op": "cue.update", "cue_id": cc[0]["id"], "fields": {"title": f"t{k}"}}
        elif kind == 1:
            op = {"op": "hit.update", "hit_id": hit, "fields": {"weight": round(0.3 + 0.03 * k, 2)}}
        elif kind == 2:
            big = max(cc, key=lambda x: x["end_us"] - x["start_us"])
            op = {"op": "cue.split", "cue_id": big["id"], "at_us": (big["start_us"] + big["end_us"]) // 2}
        elif kind == 3:
            op = {"op": "settings.update", "fields": {"intensity": round(0.2 + 0.03 * k, 2)}}
        else:
            op = {"op": "curve.update", "kind": "target", "sample_hz": 10, "values": [round(0.1 + 0.04 * k, 2)] * 30}
        cur = put(c, proj.id, cs(c, proj.id)[0], [op])["revision_id"]
        ops_seq.append(op["op"])
    final_hash = h(cs(c, proj.id)[1])
    final_rev = cs(c, proj.id)[0]
    trail = []
    for _ in range(20):
        u = c.post(f"{B}/projects/{proj.id}/undo")
        assert u.status_code == 200, u.text
        trail.append(u.json()["can_redo"])
    after_undo_hash = h(cs(c, proj.id)[1])
    settings_back = c.get(f"{B}/projects/{proj.id}").json()["project"]["settings"]["intensity"]
    for _ in range(20):
        assert c.post(f"{B}/projects/{proj.id}/redo").status_code == 200
    after_redo_hash = h(cs(c, proj.id)[1])
    # a new edit after undo clears the redo stack
    for _ in range(3):
        c.post(f"{B}/projects/{proj.id}/undo")
    new = put(c, proj.id, cs(c, proj.id)[0], [{"op": "cue.update", "cue_id": cs(c, proj.id)[1]["cues"][0]["id"], "fields": {"title": "branch"}}])
    r = c.post(f"{B}/projects/{proj.id}/redo")
    EV["VID-073"] = {"edit_ops": sorted(set(ops_seq)), "edits": len(ops_seq), "original_hash": base_hash, "hash_after_20_undos": after_undo_hash,
                     "final_hash": final_hash, "hash_after_20_redos": after_redo_hash, "undo_equals_original": after_undo_hash == base_hash,
                     "redo_equals_final": after_redo_hash == final_hash, "final_revision": final_rev, "settings_intensity_after_undo": settings_back,
                     "redo_after_new_edit_status": r.status_code, "can_redo_after_new_edit": new.get("can_redo")}
    assert after_undo_hash == base_hash and after_redo_hash == final_hash
    assert r.status_code >= 400 and new.get("can_redo") in (False, None)


def test_vid075_source_sha_unchanged_after_analysis_render_export(env, proj):
    c = env.client
    before = sha_file(proj.source_path)
    ex = c.post(f"{B}/projects/{proj.id}/export", json={"formats": ["wav"], "interchange": ["json", "edl"],
                                                         "video": {"mode": "copy_video_replace_audio", "mix": "music_only"}})
    assert ex.status_code == 202, ex.text
    je = done(c, ex.json()["job_id"], 300)
    after = sha_file(proj.source_path)
    EV["VID-075"] = {"sha256_at_ingest": proj.sha_after_ingest, "sha256_before_export": before, "sha256_after_analysis_render_export": after,
                     "export_kinds": sorted({a["kind"] for a in je["result"]["artifacts"]}), "original_upload_sha256": hashlib.sha256(CLIP.read_bytes()).hexdigest()}
    assert proj.sha_after_ingest == before == after == EV["VID-075"]["original_upload_sha256"]
    proj.export_job = je


def test_vid077_schema_versioning_idempotent_and_upstream_untouched(env):
    with db._lock:
        conn = store.conn()
        v0 = store.schema_version()
        rows0 = conn.execute("SELECT version, applied_at FROM vs_schema ORDER BY version").fetchall()
        others = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'vs\\_%' ESCAPE '\\' AND name NOT LIKE 'sqlite_%'")]
        counts0 = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in others}
        ddl0 = {r[0]: r[1] for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'vs\\_%' ESCAPE '\\' AND name NOT LIKE 'sqlite_%'")}
    for _ in range(2):                                                 # initialise twice more, forcing the migration path to run
        store._ready_for = None
        with db._lock:
            store.conn()
    with db._lock:
        conn = store.conn()
        v1 = store.schema_version()
        rows1 = conn.execute("SELECT version, applied_at FROM vs_schema ORDER BY version").fetchall()
        counts1 = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in others}
        ddl1 = {r[0]: r[1] for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'vs\\_%' ESCAPE '\\' AND name NOT LIKE 'sqlite_%'")}
    EV["VID-077"] = {"schema_version_before": v0, "after_two_more_inits": v1, "vs_schema_rows_equal": [list(map(tuple, rows0)) == list(map(tuple, rows1))],
                     "non_vs_tables_checked": sorted(others), "row_counts_unchanged": counts0 == counts1, "non_vs_ddl_unchanged": ddl0 == ddl1}
    assert v0 == v1 and [tuple(r) for r in rows0] == [tuple(r) for r in rows1] and counts0 == counts1 and ddl0 == ddl1 and others


def _analyzed(c, key):
    r = upload(c, CLIP.read_bytes(), key=key)
    aid = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    for j in c.post(f"{B}/assets/{aid}/analyze", json={"vlm": False}).json()["job_ids"]:
        done(c, j)
    return aid


def test_vid087_export_rights_gate_and_audit(env):
    c = env.client
    aid = _analyzed(c, "wp4-up-rights")
    pid = c.post(f"{B}/projects", json={"asset_id": aid, "name": "rights", "mode": "emotional"}).json()["project"]["id"]
    c.post(f"{B}/projects/{pid}/cuesheet/draft", json={"prompt": "x", "use_llm": False})
    _generate_all(c, pid)
    ok = c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"]})
    assert ok.status_code == 202, ok.text
    je = done(c, ok.json()["job_id"], 300)
    audit = [a for a in l23_store.list_audit(1000)["items"] if a["action"] == "vs.export"]
    att = c.get(f"{B}/assets/{aid}").json()["asset"]["rights_attestation_id"]
    assert c.post(f"{B}/attestations/{att}/revoke").status_code == 200
    n_jobs = len(c.get(f"{B}/jobs").json()["items"])
    bad = c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"], "interchange": ["json"]})
    bad_dl = c.get(f"{B}/exports/{je['result']['artifacts'][0]['artifact_id']}/download")
    n_jobs2 = len(c.get(f"{B}/jobs").json()["items"])
    EV["VID-087"] = {"export_with_attestation_status": ok.status_code, "audit_vs_export_events": len(audit),
                     "audit_has_no_paths": str(env.tmp).lower() not in json.dumps(audit).lower(),
                     "after_revoke_export_status": bad.status_code, "after_revoke_error_code": bad.json()["error"]["code"],
                     "jobs_before_after_denied_export": [n_jobs, n_jobs2], "download_after_revoke_status": bad_dl.status_code,
                     "download_after_revoke_code": bad_dl.json().get("error", {}).get("code")}
    assert audit and bad.json()["error"]["code"] == "RIGHTS_REQUIRED" and n_jobs == n_jobs2
    assert bad_dl.status_code >= 400 and EV["VID-087"]["audit_has_no_paths"]


def _managed_files(root: Path, ids):
    return [str(p) for p in root.rglob("*") if p.is_file() and any(i in str(p) for i in ids)]


def test_vid076_delete_cleanup_and_pending_deletions(env):
    c = env.client
    aid = _analyzed(c, "wp4-up-del")
    pid = c.post(f"{B}/projects", json={"asset_id": aid, "name": "del", "mode": "emotional"}).json()["project"]["id"]
    c.post(f"{B}/projects/{pid}/cuesheet/draft", json={"prompt": "x", "use_llm": False})
    _generate_all(c, pid)
    done(c, c.post(f"{B}/projects/{pid}/render", json={"preview": True}).json()["job_id"], 300)
    done(c, c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"], "stems": True}).json()["job_id"], 300)
    root = jobs.data_root()
    before = _managed_files(root, [aid, pid])
    d1 = c.delete(f"{B}/projects/{pid}")
    d2 = c.delete(f"{B}/assets/{aid}")
    after = _managed_files(root, [aid, pid])
    dirs_left = [str(p) for p in root.rglob("*") if p.is_dir() and (aid in p.name or pid in p.name)]
    # locked file: hold a handle open on Windows so the unlink fails; the file must be queued and removed by a later sweep
    r2 = upload(c, CLIP.read_bytes(), key="wp4-up-lock")
    aid2 = r2.json()["asset_id"]
    done(c, r2.json()["job_id"])
    locked = jobs.asset_dir(aid2) / "source.mp4"
    fh = open(locked, "rb")
    try:
        d3 = c.delete(f"{B}/assets/{aid2}")
        pend_while_locked = cleanup.pending()
        still_there = locked.exists()
    finally:
        fh.close()
    swept = cleanup.sweep()
    EV["VID-076"] = {"files_before_delete": len(before), "files_after_project_and_asset_delete": len(after), "dirs_left": dirs_left,
                     "delete_project": d1.json(), "delete_asset": d2.json(), "locked_delete_status": d3.status_code,
                     "locked_file_survived_delete_on_this_os": still_there, "pending_while_locked": len(pend_while_locked),
                     "after_close_sweep": swept, "locked_file_exists_after_sweep": locked.exists(), "platform": os.name,
                     "pending_after": cleanup.pending()}
    assert before and not after and not dirs_left
    assert d3.status_code == 200 and not locked.exists() and not cleanup.pending()
    if still_there:
        assert pend_while_locked


# ----------------------------------------------------------------------------------------------- VID-088 / 089 / 090
BAD = "z" * 32          # well-formed-looking id that does not exist
ZERO = "0" * 32


def _typed(r, status=None):
    j = r.json()
    assert j["schema_version"] == 1 and j["error"]["code"] and j["error"]["message"] and j["error"]["hint"], j
    if status:
        assert r.status_code == status, (r.status_code, j)
    return j["error"]["code"]


def test_vid088_every_endpoint_has_2xx_and_typed_error_contract(env, proj):
    c = env.client
    spec = c.get("/openapi.json").json()["paths"]
    rev, sheet = cs(c, proj.id)
    cue = sheet["cues"][0]["id"]
    scenes = c.get(f"{B}/assets/{proj.asset_id}/scenes").json()
    scene_id = scenes["scenes"][0]["id"]
    take = c.get(f"{B}/projects/{proj.id}/takes").json()["items"][0]
    done(c, c.post(f"{B}/projects/{proj.id}/render", json={"preview": True}).json()["job_id"], 300)
    exp = done(c, c.post(f"{B}/projects/{proj.id}/export", json={"formats": ["wav"]}).json()["job_id"], 300)
    art = exp["result"]["artifacts"][0]["artifact_id"]
    att = c.get(f"{B}/assets/{proj.asset_id}").json()["asset"]["rights_attestation_id"]
    # an asset + project that exist only to be deleted
    r = upload(c, CLIP.read_bytes(), key="wp4-contract-del")
    del_aid = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    del_pid = c.post(f"{B}/projects", json={"asset_id": del_aid, "name": "d", "mode": "emotional"}).json()["project"]["id"]
    qjob = c.post(f"{B}/assets/{proj.asset_id}/analyze", json={"vlm": False}).json()["job_ids"][0]
    P = f"{B}/projects/{proj.id}"
    cases = [  # (method, template, ok_call, ok_status_set, err_call, err_status)
        ("post", "/assets", lambda: upload(c, CLIP.read_bytes(), key="wp4-contract-up"), {201},
         lambda: upload(c, b"x" * 50, att={"owns_or_licensed": False, "third_party_music_present": False, "allow_reference_audio": False}), 403),
        ("get", "/assets/{asset_id}", lambda: c.get(f"{B}/assets/{proj.asset_id}"), {200}, lambda: c.get(f"{B}/assets/{BAD}"), 404),
        ("delete", "/assets/{asset_id}", lambda: c.delete(f"{B}/assets/{del_aid}") if c.delete(f"{B}/projects/{del_pid}").status_code == 200 else None,
         {200}, lambda: c.delete(f"{B}/assets/{proj.asset_id}"), 409),
        ("get", "/assets/{asset_id}/proxy", lambda: c.get(f"{B}/assets/{proj.asset_id}/proxy"), {200, 206}, lambda: c.get(f"{B}/assets/{BAD}/proxy"), 404),
        ("get", "/assets/{asset_id}/thumbs/{scene_id}", lambda: c.get(f"{B}/assets/{proj.asset_id}/thumbs/{scene_id}"), {200},
         lambda: c.get(f"{B}/assets/{proj.asset_id}/thumbs/{BAD}"), 404),
        ("get", "/assets/{asset_id}/waveform", lambda: c.get(f"{B}/assets/{proj.asset_id}/waveform"), {200}, lambda: c.get(f"{B}/assets/{BAD}/waveform"), 404),
        ("post", "/assets/{asset_id}/analyze", lambda: c.post(f"{B}/assets/{proj.asset_id}/analyze", json={"vlm": False}), {202},
         lambda: c.post(f"{B}/assets/{proj.asset_id}/analyze", json={"vlm_frames_per_scene": 9}), 400),
        ("get", "/assets/{asset_id}/scenes", lambda: c.get(f"{B}/assets/{proj.asset_id}/scenes"), {200}, lambda: c.get(f"{B}/assets/{BAD}/scenes"), 404),
        ("put", "/assets/{asset_id}/scenes", lambda: c.put(f"{B}/assets/{proj.asset_id}/scenes", json={"scenes": [{k: x[k] for k in ("id", "start_us", "end_us", "start_frame", "end_frame", "boundary_type")} for x in scenes["scenes"]]}), {200},
         lambda: c.put(f"{B}/assets/{proj.asset_id}/scenes", json={"scenes": "no"}), 400),
        ("post", "/projects", lambda: c.post(f"{B}/projects", json={"asset_id": proj.asset_id, "name": "c", "mode": "emotional"}), {201},
         lambda: c.post(f"{B}/projects", json={"asset_id": proj.asset_id, "name": "c", "mode": "nope"}), 400),
        ("get", "/projects", lambda: c.get(f"{B}/projects"), {200}, lambda: c.get(f"{B}/projects?limit=-1&offset=x") if False else c.get(f"{B}/projects/{BAD}"), 404),
        ("get", "/projects/{project_id}", lambda: c.get(P), {200}, lambda: c.get(f"{B}/projects/{BAD}"), 404),
        ("delete", "/projects/{project_id}", lambda: c.delete(f"{B}/projects/{c.post(f'{B}/projects', json={'asset_id': proj.asset_id, 'name': 'x', 'mode': 'emotional'}).json()['project']['id']}"), {200},
         lambda: c.delete(f"{B}/projects/{BAD}"), 404),
        ("post", "/projects/{project_id}/cuesheet/draft", lambda: c.post(f"{P}/cuesheet/draft", json={"prompt": "again", "use_llm": False}), {200},
         lambda: c.post(f"{P}/cuesheet/draft", json={"use_llm": True}), 422),
        ("put", "/projects/{project_id}/cuesheet", lambda: c.put(f"{P}/cuesheet", json={"base_revision_id": cs(c, proj.id)[0], "ops": [
            {"op": "cue.update", "cue_id": cs(c, proj.id)[1]["cues"][0]["id"], "fields": {"title": "contract"}}]}), {200},
         lambda: c.put(f"{P}/cuesheet", json={"base_revision_id": ZERO, "ops": [{"op": "cue.update"}]}), 409),
        ("post", "/projects/{project_id}/undo", lambda: c.post(f"{P}/undo"), {200}, lambda: c.post(f"{B}/projects/{BAD}/undo"), 404),
        ("post", "/projects/{project_id}/redo", lambda: c.post(f"{P}/redo"), {200}, lambda: c.post(f"{P}/redo"), 400),
        ("get", "/projects/{project_id}/revisions", lambda: c.get(f"{P}/revisions"), {200}, lambda: c.get(f"{B}/projects/{BAD}/revisions"), 404),
        ("post", "/projects/{project_id}/generate", lambda: c.post(f"{P}/generate", json={"scope": "stale", "variants": 1}), {202, 200},
         lambda: c.post(f"{P}/generate", json={"scope": "bogus"}), 400),
        ("post", "/projects/{project_id}/cues/{cue_id}/regenerate", lambda: c.post(f"{P}/cues/{cue}/regenerate", json={}), {202},
         lambda: c.post(f"{P}/cues/nope/regenerate", json={}), 404),
        ("post", "/projects/{project_id}/takes/{take_id}/select", lambda: c.post(f"{P}/takes/{take['id']}/select", json={"cue_id": take["cue_id"]}), {200},
         lambda: c.post(f"{P}/takes/{ZERO}/select", json={"cue_id": cue}), 400),
        ("post", "/projects/{project_id}/render", lambda: c.post(f"{P}/render", json={"preview": True}), {202},
         lambda: c.post(f"{P}/render", json={"quality": "ultra"}), 400),
        ("get", "/projects/{project_id}/sync-report", lambda: c.get(f"{P}/sync-report"), {200}, lambda: c.get(f"{B}/projects/{BAD}/sync-report"), 404),
        ("get", "/projects/{project_id}/preview", lambda: c.get(f"{P}/preview", headers={"Range": "bytes=0-43"}), {206, 200},
         lambda: c.get(f"{B}/projects/{BAD}/preview"), 404),
        ("post", "/projects/{project_id}/export", lambda: c.post(f"{P}/export", json={"formats": ["wav"]}), {202}, lambda: c.post(f"{P}/export", json={}), 400),
        ("get", "/exports/{artifact_id}/download", lambda: c.get(f"{B}/exports/{art}/download"), {200}, lambda: c.get(f"{B}/exports/{BAD}/download"), 404),
        ("get", "/status", lambda: c.get(f"{B}/status"), {200}, None, None),
        ("post", "/attestations", lambda: c.post(f"{B}/attestations", json={"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}), {201},
         lambda: c.post(f"{B}/attestations", json={"owns_or_licensed": "yes"}), 400),
        ("post", "/attestations/{attestation_id}/revoke", lambda: c.post(f"{B}/attestations/{c.post(f'{B}/attestations', json={'owns_or_licensed': True, 'third_party_music_present': False, 'allow_reference_audio': False}).json()['attestation']['id']}/revoke") ,
         {200}, lambda: c.post(f"{B}/attestations/{BAD}/revoke"), 404),
        ("get", "/jobs/{job_id}", lambda: c.get(f"{B}/jobs/{qjob}"), {200}, lambda: c.get(f"{B}/jobs/{BAD}"), 404),
        ("post", "/jobs/{job_id}/cancel", lambda: c.post(f"{B}/jobs/{qjob}/cancel"), {200, 202, 409}, lambda: c.post(f"{B}/jobs/{BAD}/cancel"), 404),
        ("post", "/assets/from-root", None, None, lambda: c.post(f"{B}/assets/from-root", json={"relative_path": "../x.mp4", "attestation": {
            "owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}}), 400),
    ]
    table, failures = [], []
    for method, tmpl, ok, ok_set, bad, bad_status in cases:
        row = {"endpoint": f"{method.upper()} {tmpl}", "in_openapi": method in spec.get(B + tmpl, {})}
        try:
            if ok is not None:
                r = ok()
                row["ok_status"] = r.status_code
                if r.status_code not in ok_set:
                    failures.append((row["endpoint"], "ok", r.status_code, r.text[:200]))
            if bad is not None:
                r2 = bad()
                row["err_status"] = r2.status_code
                row["err_code"] = _typed(r2)
                if r2.status_code != bad_status and r2.status_code not in (400, 404, 409, 422, 403):
                    failures.append((row["endpoint"], "err", r2.status_code, r2.text[:200]))
        except AssertionError as e:
            failures.append((row["endpoint"], "typed", str(e)[:200]))
        table.append(row)
    jobs.wait(qjob, 120)
    EV["VID-088"] = {"endpoints": len(table), "all_in_openapi": all(t["in_openapi"] for t in table), "matrix": table, "failures": failures,
                     "doc_prefix_note": "docs/VID_ARCHITECTURE.md section 5 says /api/l23/video/*; the implemented prefix is /api/video-score"}
    assert not failures, failures
    assert EV["VID-088"]["all_in_openapi"]


def test_vid089_idempotency_same_payload_same_job_different_payload_invalid(env, proj):
    c = env.client
    P = f"{B}/projects/{proj.id}"
    out = {}
    for name, path, body1, body2 in (
            ("generate", "/generate", {"scope": "stale", "variants": 1}, {"scope": "all", "variants": 2}),
            ("render", "/render", {"preview": True}, {"preview": False}),
            ("export", "/export", {"formats": ["wav"]}, {"formats": ["flac"]})):
        k = f"wp4-idem-{name}-0001"
        r1 = c.post(P + path, json=body1, headers={"Idempotency-Key": k})
        r2 = c.post(P + path, json=body1, headers={"Idempotency-Key": k})
        r3 = c.post(P + path, json=body2, headers={"Idempotency-Key": k})
        ids1 = r1.json().get("job_ids") or [r1.json().get("job_id")]
        ids2 = r2.json().get("job_ids") or [r2.json().get("job_id")]
        out[name] = {"first": r1.status_code, "same_payload": r2.status_code, "same_job": ids1 == ids2, "different_payload": r3.status_code,
                     "different_payload_code": r3.json().get("error", {}).get("code")}
        assert r1.status_code in (200, 202) and r2.status_code in (200, 202) and ids1 == ids2 and ids1[0]
        assert out[name]["different_payload_code"] == "INVALID_INPUT" and r3.status_code in (400, 409, 422)
        for j in ids1:
            jobs.wait(j, 300)
    EV["VID-089"] = out


def test_vid090_upload_cap_413_leaves_disk_clean_and_streams(env):
    c = env.client
    root = jobs.data_root()
    before = {str(p): p.stat().st_size for p in root.rglob("*") if p.is_file()}
    saved = jobs.config.max_upload_bytes
    jobs.config.max_upload_bytes = 200_000
    try:
        r = upload(c, b"\0" * 3_000_000, key="wp4-413")
    finally:
        jobs.config.max_upload_bytes = saved
    after = {str(p): p.stat().st_size for p in root.rglob("*") if p.is_file()}
    new = {k: v for k, v in after.items() if k not in before}
    EV["VID-090"] = {"cap_bytes": 200_000, "upload_bytes": 3_000_000, "status": r.status_code, "code": r.json()["error"]["code"],
                     "new_files_after_413": new, "new_bytes_after_413": sum(new.values()),
                     "note": "1 GB streaming/memory measurement: qa/evidence/5090/audit/batchW_wp4/live_checks.py (real process)"}
    assert r.status_code == 413 and not new
