"""WP-11 tests: the Score Studio UI client (frontend/src/api/videoScore.ts) against the REAL backend router.

A node test cannot start FastAPI, so this module (1) reads the route table the UI client declares between its
ROUTE_TABLE_BEGIN/END markers, checks every row exists in app.openapi() with the right method, and checks that every
path literal the client code calls is in that table; (2) drives each UI api function (same URL, method, body shape)
through the FastAPI TestClient and asserts the response fields the UI reads; (3) tests the cue sheet ops added for the
UI (cue.add/delete/split/merge, settings.update, curve.update) with undo/redo.

FIXTURE NOTICE: clips are the synthetic qa/fixtures/vid files and generation uses the labelled StubAdapter
("FIXTURE-STUB (not AI)"). Nothing here is evidence of AI quality and no VID row is marked PASS.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402
from app.video_score import jobs, media, register_video_score, store  # noqa: E402
from app.video_score.generate import StubAdapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
CLIP = FIX / "clip_015s.mp4"
UI_CLIENT = ROOT / "source" / "frontend" / "src" / "api" / "videoScore.ts"
B = "/api/video-score"
# exactly what the UI store sends (stores/videoScore.ts confirmAttestation)
UI_ATT = {"schema_version": 1, "owns_or_licensed": True, "third_party_music_present": False,
          "allow_reference_audio": False, "third_party_music_licensed": False}


def _ffmpeg_ok() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


pytestmark = pytest.mark.skipif(not CLIP.exists() or not _ffmpeg_ok() or not UI_CLIENT.exists(),
                                reason="fixture clip, ffmpeg or the UI client file missing")


def ui_route_table() -> list[tuple[str, str]]:
    txt = UI_CLIENT.read_text(encoding="utf-8")
    block = txt.split("ROUTE_TABLE_BEGIN", 1)[1].split("ROUTE_TABLE_END", 1)[0]
    rows = []
    for line in block.splitlines():
        m = re.match(r"//\s+(GET|POST|PUT|PATCH|DELETE)\s+(/\S*)", line)
        if m:
            rows.append((m.group(1).lower(), m.group(2)))
    return rows


def ui_code_paths() -> set[str]:
    """Every path literal the client calls through request()/json()/URL helpers, params normalised to {}."""
    code = re.sub(r"^\s*//.*$", "", UI_CLIENT.read_text(encoding="utf-8"), flags=re.M)
    found = set()
    for m in re.finditer(r"""(?:request(?:<[^>]*(?:<[^>]*>[^>]*)*>)?|json(?:<[^>]*>)?)\(\s*[`']([^`']+)[`']""", code):
        found.add(m.group(1))
    for m in re.finditer(r"`\$\{BASE\}(/[^`]+)`", code):
        found.add(m.group(1))
    return {re.sub(r"\$\{[^}]*\}", "{}", p) for p in found}


def norm(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def multipart(parts):
    bd = "----vswp11boundary"
    out = b""
    for name, data, fn in parts:
        disp = f'form-data; name="{name}"' + (f'; filename="{fn}"' if fn else "")
        out += f"--{bd}\r\nContent-Disposition: {disp}\r\n".encode()
        if fn:
            out += b"Content-Type: application/octet-stream\r\n"
        out += b"\r\n" + data + b"\r\n"
    return out + f"--{bd}--\r\n".encode(), f"multipart/form-data; boundary={bd}"


class Env:
    pass


@pytest.fixture(scope="module")
def env():
    tmp = tempfile.mkdtemp(prefix="vswp11_")
    saved = (db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for)
    db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
    l23_store._ready_for = store._ready_for = jobs._ready_for = None
    media.set_approved_roots([FIX])
    jobs.config.adapter = StubAdapter()
    jobs.config.vlm_stub = True
    jobs.config.ingest_proxy = True
    app = FastAPI()
    register_l23(app)
    assert register_video_score(app) is True
    e = Env()
    e.app, e.client, e.tmp = app, TestClient(app, base_url="http://127.0.0.1:9000"), Path(tmp)
    yield e
    jobs.shutdown()
    media.set_approved_roots(None)
    jobs.config.adapter = None
    jobs.config.vlm_stub = False
    if db._db is not None:
        db._db.close()
    db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for = saved


def done(job_id: str, timeout=120):
    j = jobs.wait(job_id, timeout)
    assert j["status"] == "done", (j["error"], j["type"])
    return j


@pytest.fixture(scope="module")
def flow(env):
    """The UI's import sequence: upload (UI attestation + multipart), poll asset, analyze, scenes, project, draft."""
    c = env.client
    body, ctype = multipart([("attestation", json.dumps(UI_ATT).encode(), None), ("file", CLIP.read_bytes(), "movie.mp4")])  # UI field order
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ctype, "Idempotency-Key": "vs-ui-1"})
    assert r.status_code == 201, r.text
    f = Env()
    f.asset_id = r.json()["asset_id"]
    done(r.json()["job_id"])
    a = c.post(f"{B}/assets/{f.asset_id}/analyze", json={"vlm": False, "vlm_frames_per_scene": 1})
    assert a.status_code == 202, a.text
    for jid in a.json()["job_ids"]:
        done(jid)
    f.project_id = c.post(f"{B}/projects", json={"asset_id": f.asset_id, "name": "UI", "mode": "scene_sync",
                                                 "settings": {}}).json()["project"]["id"]
    d = c.post(f"{B}/projects/{f.project_id}/cuesheet/draft", json={"prompt": "", "use_llm": False})
    assert d.status_code == 200, d.text
    return f


# --- route table vs the real app ---------------------------------------------------------------------------------
def test_every_ui_route_exists_in_openapi_with_its_method(env):
    spec = env.client.get("/openapi.json").json()["paths"]
    by_norm = {norm(p): v for p, v in spec.items() if p.startswith(B)}
    rows = ui_route_table()
    assert len(rows) >= 25
    for method, path in rows:
        full = norm(B + path.split(" ")[0])
        assert full in by_norm, f"UI route not in the backend: {method.upper()} {path}"
        assert method in by_norm[full], f"UI route has the wrong method: {method.upper()} {path}"


def test_every_path_the_ui_code_calls_is_in_its_route_table():
    table = {norm(p) for _, p in ui_route_table()}
    called = ui_code_paths()
    assert called, "no path literals found in the UI client: the extractor is broken"
    assert called <= table, f"called by code but not in the table: {sorted(called - table)}"
    assert table - called <= {"/assets/{}/proxy", "/assets/{}/thumbs/{}", "/projects/{}/takes/{}/audio",
                              "/projects/{}/preview", "/exports/{}/download"}, \
        f"in the table but never called (and not a media URL): {sorted(table - called)}"


# --- every UI api function against the real answers --------------------------------------------------------------
def test_status_has_the_fields_readCapabilities_maps(env):
    j = env.client.get(f"{B}/status").json()
    assert isinstance(j["gpu_gate"]["held"], bool)
    assert isinstance(j["vlm"]["model_configured"], bool)
    assert isinstance(j["generation"]["real"], bool)
    assert "ffmpeg" in j["ffmpeg"] and set(j["ffmpeg"]["formats"]) >= {"wav", "mp3", "flac"}
    assert all(isinstance(v["available"], bool) for v in j["ffmpeg"]["formats"].values())


def test_asset_project_and_envelopes_the_ui_reads(env, flow):
    c = env.client
    a = c.get(f"{B}/assets/{flow.asset_id}").json()["asset"]            # getAsset
    assert a["status"] == "ready" and "duration_us" in a
    sc = c.get(f"{B}/assets/{flow.asset_id}/scenes").json()             # getScenes
    assert sc["scenes"] and set(sc) >= {"scenes", "visual_curve", "dialogue_regions"}
    assert set(sc["visual_curve"]) >= {"sample_hz", "values"}
    items = c.get(f"{B}/projects").json()["items"]                      # listProjects
    assert any(p["id"] == flow.project_id for p in items)
    g = c.get(f"{B}/projects/{flow.project_id}").json()                 # getProject / readState
    p = g["project"]
    assert p["mode"] == "scene_sync" and p["video_id"] == flow.asset_id and "settings" in p
    assert p["revision_id"] == p["current_revision_id"]
    assert p["cuesheet"]["cues"] and "hit_points" in p["cuesheet"]
    assert isinstance(p["can_undo"], bool) and isinstance(p["can_redo"], bool) and "target_curve" in p
    flow.rev = p["revision_id"]
    flow.cues = p["cuesheet"]["cues"]


def test_mode_patch_keeps_the_project_and_redrafts(env, flow):
    c = env.client
    r = c.patch(f"{B}/projects/{flow.project_id}", json={"mode": "emotional"})
    assert r.status_code == 200 and r.json()["project"]["mode"] == "emotional"
    assert r.json()["project"]["id"] == flow.project_id
    d = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "calm", "use_llm": False})
    assert d.status_code == 200, d.text
    assert set(d.json()) >= {"revision_id", "cuesheet", "can_undo", "can_redo", "target_curve"}
    assert d.json()["can_undo"] is True
    assert c.get(f"{B}/projects/{flow.project_id}").json()["project"]["mode"] == "emotional"
    assert c.patch(f"{B}/projects/{flow.project_id}", json={"mode": "x"}).status_code == 400
    assert c.patch(f"{B}/projects/{flow.project_id}", json={}).status_code == 400
    flow.rev = d.json()["revision_id"]
    flow.cues = d.json()["cuesheet"]["cues"]


def test_edit_undo_redo_answers_carry_the_revision_state(env, flow):
    c = env.client
    pj, cue = flow.project_id, flow.cues[0]
    r = c.put(f"{B}/projects/{pj}/cuesheet", json={"base_revision_id": flow.rev, "ops": [
        {"op": "cue.update", "cue_id": cue["id"], "fields": {"title": "Renamed"}}]})
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) >= {"revision_id", "cuesheet", "seq", "can_undo", "can_redo", "target_curve"}
    assert next(x for x in j["cuesheet"]["cues"] if x["id"] == cue["id"])["title"] == "Renamed"
    assert j["can_redo"] is False
    u = c.post(f"{B}/projects/{pj}/undo", json={}).json()
    assert u["revision_id"] == flow.rev and u["can_redo"] is True
    rd = c.post(f"{B}/projects/{pj}/redo", json={}).json()
    assert rd["revision_id"] == j["revision_id"] and rd["can_redo"] is False
    # the UI's old op field names are rejected by the backend, not silently accepted
    bad = c.put(f"{B}/projects/{pj}/cuesheet", json={"base_revision_id": rd["revision_id"], "ops": [
        {"op": "cue.update", "cue_id": cue["id"], "patch": {"title": "x"}}]})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "INVALID_INPUT"
    flow.rev = c.get(f"{B}/projects/{pj}").json()["project"]["revision_id"]


def test_generate_takes_audio_select_render_export_jobs(env, flow):
    c = env.client
    pj = flow.project_id
    cue = c.get(f"{B}/projects/{pj}").json()["project"]["cuesheet"]["cues"][0]
    g = c.post(f"{B}/projects/{pj}/generate", json={"cue_ids": [cue["id"]], "scope": "cues", "variants": 2})
    assert g.status_code == 202, g.text
    for jid in g.json()["job_ids"]:                                     # UI: getJob until not queued/running
        jb = c.get(f"{B}/jobs/{jid}").json()["job"]
        assert jb["status"] in ("queued", "running", "done", "failed")
        done(jid)
    takes = c.get(f"{B}/projects/{pj}/takes").json()["items"]           # listTakes
    mine = [t for t in takes if t["cue_id"] == cue["id"]]
    assert len(mine) == 2 and {"id", "cue_id", "sample_rate", "duration_samples", "ace_task", "ace_model", "seed",
                               "created_at"} <= set(mine[0])
    assert all("audio_path" not in t for t in takes)
    # take audio: bytes, range support, only this project's takes
    a = c.get(f"{B}/projects/{pj}/takes/{mine[0]['id']}/audio")
    assert a.status_code == 200 and a.headers["content-type"].startswith("audio/wav") and a.content[:4] == b"RIFF"
    assert a.headers.get("accept-ranges") == "bytes"
    rg = c.get(f"{B}/projects/{pj}/takes/{mine[0]['id']}/audio", headers={"Range": "bytes=0-99"})
    assert rg.status_code == 206 and len(rg.content) == 100 and rg.headers["content-range"].startswith("bytes 0-99/")
    assert c.get(f"{B}/projects/{pj}/takes/{'0' * 32}/audio").status_code == 404
    assert c.get(f"{B}/projects/{pj}/takes/not-an-id/audio").status_code == 400
    # a take of another project is not served through this project's URL
    other = c.post(f"{B}/projects", json={"asset_id": flow.asset_id, "name": "other", "mode": "emotional",
                                          "settings": {}}).json()["project"]["id"]
    assert c.get(f"{B}/projects/{other}/takes/{mine[0]['id']}/audio").status_code == 404
    # a take row whose file is outside the app data root is refused
    outside = env.tmp.parent / "outside_take.wav"
    outside.write_bytes(b"RIFF0000WAVE")
    from app.video_score.models import Take
    t = store.insert_take(Take(id=store.new_id(), cue_id=cue["id"], project_id=pj, audio_path=str(outside),
                               sample_rate=44100, duration_samples=1))
    assert c.get(f"{B}/projects/{pj}/takes/{t['id']}/audio").status_code == 404
    outside.unlink()
    sel = c.post(f"{B}/projects/{pj}/takes/{mine[1]['id']}/select", json={"cue_id": cue["id"]})
    assert sel.status_code == 200 and set(sel.json()) >= {"revision_id", "cuesheet", "can_undo", "can_redo", "target_curve"}
    assert next(x for x in sel.json()["cuesheet"]["cues"] if x["id"] == cue["id"])["take_id"] == mine[1]["id"]

    rr = c.post(f"{B}/projects/{pj}/render", json={"preview": True, "quality": "draft"})
    assert rr.status_code == 202 and rr.json()["job_id"]
    done(rr.json()["job_id"])
    sr = c.get(f"{B}/projects/{pj}/sync-report").json()                 # getSyncReport reads .report
    assert "report" in sr and sr["artifact_id"]
    pv = c.get(f"{B}/projects/{pj}/preview")
    assert pv.status_code == 200 and pv.content[:4] == b"RIFF"

    ex = c.post(f"{B}/projects/{pj}/export", json={"formats": ["wav"], "stems": False, "video": None,
                                                   "interchange": ["json"]}, headers={"Idempotency-Key": "vs-ui-x"})
    assert ex.status_code == 202, ex.text
    job_id = ex.json()["job_id"]
    done(job_id)
    job = c.get(f"{B}/jobs/{job_id}").json()["job"]                     # getExportJob reads result.artifacts
    arts = [a["artifact_id"] for a in job["result"]["artifacts"]]
    assert job["status"] == "done" and len(arts) >= 2 and job["error"] is None
    dl = c.get(f"{B}/exports/{arts[0]}/download")
    assert dl.status_code == 200 and len(dl.content) > 0


def test_unknown_ui_routes_are_not_served(env, flow):
    """The two paths the UI used to guess must not exist (a stale client would otherwise 404 silently)."""
    c = env.client
    assert c.get(f"{B}/projects/{flow.project_id}/exports/{'0' * 32}").status_code in (404, 405)


# --- cue sheet ops added for the UI --------------------------------------------------------------------------------
def new_project(env, flow, name="ops"):
    c = env.client
    p = c.post(f"{B}/projects", json={"asset_id": flow.asset_id, "name": name, "mode": "emotional", "settings": {}}).json()["project"]
    return p["id"], p["revision_id"], p["cuesheet"]["duration_us"]


def put(env, pj, rev, *ops):
    return env.client.put(f"{B}/projects/{pj}/cuesheet", json={"base_revision_id": rev, "ops": list(ops)})


def test_cue_add_delete_split_merge_with_undo_redo(env, flow):
    c = env.client
    pj, rev, dur = new_project(env, flow)
    r = put(env, pj, rev, {"op": "cue.add", "start_us": 0, "end_us": 6_000_000},
            {"op": "cue.add", "start_us": 6_000_000, "end_us": 10_000_000})
    assert r.status_code == 200, r.text
    cues = r.json()["cuesheet"]["cues"]
    assert [x["idx"] for x in cues] == [0, 1] and cues[0]["start_us"] == 0
    a, b = cues[0]["id"], cues[1]["id"]
    rev1 = r.json()["revision_id"]
    hit = {"cue_id": a, "target_us": 4_000_000, "kind": "accent", "weight": 0.5}
    r = put(env, pj, rev1, {"op": "hit.add", "hit": hit})
    rev2 = r.json()["revision_id"]
    assert r.status_code == 200 and len(r.json()["cuesheet"]["hit_points"]) == 1

    s = put(env, pj, rev2, {"op": "cue.split", "cue_id": a, "at_us": 3_000_000})
    assert s.status_code == 200, s.text
    sc = s.json()["cuesheet"]
    assert [(x["start_us"], x["end_us"]) for x in sc["cues"]] == [(0, 3_000_000), (3_000_000, 6_000_000), (6_000_000, 10_000_000)]
    assert [x["idx"] for x in sc["cues"]] == [0, 1, 2]
    second = sc["cues"][1]["id"]
    assert sc["hit_points"][0]["cue_id"] == second              # the hit at 4 s moved to the second half
    rev3 = s.json()["revision_id"]

    m = put(env, pj, rev3, {"op": "cue.merge", "cue_id": a, "with_cue_id": second})
    assert m.status_code == 200, m.text
    mc = m.json()["cuesheet"]
    assert [(x["start_us"], x["end_us"]) for x in mc["cues"]] == [(0, 6_000_000), (6_000_000, 10_000_000)]
    assert mc["hit_points"][0]["cue_id"] == a
    rev4 = m.json()["revision_id"]

    d = put(env, pj, rev4, {"op": "cue.delete", "cue_id": a})
    assert d.status_code == 200
    dc = d.json()["cuesheet"]
    assert [x["id"] for x in dc["cues"]] == [b] and dc["hit_points"] == [] and dc["cues"][0]["idx"] == 0

    # undo walks back through every structural edit, redo forward again
    for expect in (rev4, rev3, rev2, rev1):
        assert c.post(f"{B}/projects/{pj}/undo", json={}).json()["revision_id"] == expect
    assert c.post(f"{B}/projects/{pj}/redo", json={}).json()["revision_id"] == rev2
    # a stale base is refused with 409
    assert put(env, pj, rev1, {"op": "cue.delete", "cue_id": a}).status_code == 409


def test_structural_op_validation(env, flow):
    pj, rev, dur = new_project(env, flow, "validate")
    r = put(env, pj, rev, {"op": "cue.add", "start_us": 0, "end_us": 5_000_000},
            {"op": "cue.add", "start_us": 5_000_000, "end_us": 9_000_000})
    cues, rev = r.json()["cuesheet"]["cues"], r.json()["revision_id"]
    a, b = cues[0]["id"], cues[1]["id"]
    bad = [
        {"op": "cue.add", "start_us": 5, "end_us": 5},                       # empty span
        {"op": "cue.add", "start_us": 0, "end_us": dur + 1},                 # past the video
        {"op": "cue.add", "start_us": -1, "end_us": 3},
        {"op": "cue.add", "start_us": 0},                                    # missing field
        {"op": "cue.delete", "cue_id": "nope"},
        {"op": "cue.split", "cue_id": a, "at_us": 0},                        # not strictly inside
        {"op": "cue.split", "cue_id": a, "at_us": 5_000_000},
        {"op": "cue.split", "cue_id": a, "at_us": 2.5},
        {"op": "cue.merge", "cue_id": a, "with_cue_id": a},
        {"op": "cue.merge", "cue_id": a, "with_cue_id": "nope"},
        {"op": "cue.bogus"},
        {"op": "curve.update", "kind": "visual", "sample_hz": 10, "values": [0.1]},
        {"op": "curve.update", "kind": "target", "sample_hz": 10, "values": []},
        {"op": "curve.update", "kind": "target", "sample_hz": 10, "values": [1.5]},
        {"op": "curve.update", "kind": "target", "sample_hz": 0, "values": [0.5]},
        {"op": "curve.update", "kind": "target", "sample_hz": 10, "values": [True]},
        {"op": "settings.update", "fields": {}},
        {"op": "settings.update", "fields": {"nope": 1}},
        {"op": "settings.update", "fields": {"intensity": 2.0}},
        {"op": "settings.update", "fields": {"schema_version": 1}},
        {"op": "settings.update"},
    ]
    for op in bad:
        r = put(env, pj, rev, op)
        assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_INPUT", (op, r.status_code, r.text)
    # a failed op in a batch leaves no revision behind
    r = put(env, pj, rev, {"op": "cue.delete", "cue_id": a}, {"op": "cue.delete", "cue_id": "nope"})
    assert r.status_code == 400
    assert env.client.get(f"{B}/projects/{pj}").json()["project"]["revision_id"] == rev
    # locked cues refuse structural edits until unlocked
    r = put(env, pj, rev, {"op": "cue.update", "cue_id": b, "fields": {"locked": True}})
    rev = r.json()["revision_id"]
    for op in ({"op": "cue.delete", "cue_id": b}, {"op": "cue.split", "cue_id": b, "at_us": 6_000_000},
               {"op": "cue.merge", "cue_id": a, "with_cue_id": b}):
        assert put(env, pj, rev, op).status_code == 400


def test_settings_update_is_a_revision_and_undo_restores_the_project_settings(env, flow):
    c = env.client
    pj, rev, _ = new_project(env, flow, "settings")
    before = c.get(f"{B}/projects/{pj}").json()["project"]["settings"]
    r = put(env, pj, rev, {"op": "settings.update", "fields": {"intensity": 0.8, "genre": "orchestral",
                                                               "ducking": {"depth_db": 12.0}}})
    assert r.status_code == 200, r.text
    rev1 = r.json()["revision_id"]
    s1 = c.get(f"{B}/projects/{pj}").json()["project"]["settings"]
    assert s1["intensity"] == 0.8 and s1["genre"] == "orchestral"
    assert s1["ducking"] == {"depth_db": 12.0, "attack_ms": before["ducking"]["attack_ms"],
                             "release_ms": before["ducking"]["release_ms"]}
    r = put(env, pj, rev1, {"op": "settings.update", "fields": {"intensity": 0.2}})
    rev2 = r.json()["revision_id"]
    assert c.get(f"{B}/projects/{pj}").json()["project"]["settings"]["intensity"] == 0.2
    assert c.get(f"{B}/projects/{pj}").json()["project"]["settings"]["genre"] == "orchestral"
    c.post(f"{B}/projects/{pj}/undo", json={})
    assert c.get(f"{B}/projects/{pj}").json()["project"]["settings"]["intensity"] == 0.8
    c.post(f"{B}/projects/{pj}/undo", json={})
    assert c.get(f"{B}/projects/{pj}").json()["project"]["settings"] == before
    c.post(f"{B}/projects/{pj}/redo", json={})
    c.post(f"{B}/projects/{pj}/redo", json={})
    assert c.get(f"{B}/projects/{pj}").json()["project"]["revision_id"] == rev2
    assert c.get(f"{B}/projects/{pj}").json()["project"]["settings"]["intensity"] == 0.2


def test_curve_update_target_curve_round_trip_and_undo(env, flow):
    c = env.client
    pj, rev, _ = new_project(env, flow, "curve")
    r = put(env, pj, rev, {"op": "curve.update", "kind": "target", "sample_hz": 4, "values": [0.0, 0.5, 1.0, 1]})
    assert r.status_code == 200, r.text
    tc = r.json()["target_curve"]
    assert tc["kind"] == "target" and tc["sample_hz"] == 4 and tc["values"] == [0.0, 0.5, 1.0, 1.0] and tc["id"]
    assert r.json()["cuesheet"]["target_curve_ref"] == tc["id"]
    assert c.get(f"{B}/projects/{pj}").json()["project"]["target_curve"] == tc
    u = c.post(f"{B}/projects/{pj}/undo", json={}).json()
    assert u["target_curve"] is None and u["cuesheet"]["target_curve_ref"] is None
    rd = c.post(f"{B}/projects/{pj}/redo", json={}).json()
    assert rd["target_curve"] == tc
