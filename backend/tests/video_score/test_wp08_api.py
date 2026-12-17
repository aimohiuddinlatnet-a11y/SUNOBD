"""WP-08 tests: REST router + job dispatch, driven through FastAPI TestClient.

FIXTURE NOTICE: videos are the synthetic clips in qa/fixtures/vid; generation uses the labelled StubAdapter
("FIXTURE-STUB (not AI)") and the VLM stub. Nothing here is evidence of AI quality and no VID row is marked PASS.
"""
from __future__ import annotations

import json
import logging
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402
from app.video_score import jobs, media, register_video_score, rights, store  # noqa: E402
from app.video_score.generate import StubAdapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
CLIP = FIX / "clip_015s.mp4"
ATT = {"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}
SECRET_PROMPT = "zq-secret-prompt-wolves-at-dawn"
B = "/api/video-score"


def _ffmpeg_ok() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


pytestmark = pytest.mark.skipif(not CLIP.exists() or not _ffmpeg_ok(), reason="fixture clip or ffmpeg missing")


def multipart(parts: list[tuple[str, bytes, str | None]]) -> tuple[bytes, str]:
    bd = "----vsboundary7f3a"
    out = b""
    for name, data, fn in parts:
        out += f"--{bd}\r\n".encode()
        disp = f'form-data; name="{name}"' + (f'; filename="{fn}"' if fn else "")
        out += f"Content-Disposition: {disp}\r\n".encode()
        if fn:
            out += b"Content-Type: application/octet-stream\r\n"
        out += b"\r\n" + data + b"\r\n"
    out += f"--{bd}--\r\n".encode()
    return out, f"multipart/form-data; boundary={bd}"


def upload(c: TestClient, data: bytes, att=ATT, key=None, fn="movie.mp4", order=("attestation", "file")):
    parts = {"attestation": ("attestation", json.dumps(att).encode(), None), "file": ("file", data, fn)}
    body, ctype = multipart([parts[k] for k in order if k in parts])
    h = {"Content-Type": ctype}
    if key:
        h["Idempotency-Key"] = key
    return c.post(f"{B}/assets", content=body, headers=h)


class Env:
    pass


@pytest.fixture(scope="module")
def env():
    tmp = tempfile.mkdtemp(prefix="vswp08_")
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
    e.log = []

    class H(logging.Handler):
        def emit(self, rec):
            e.log.append(rec.getMessage())
    h = H(level=logging.INFO)
    logging.getLogger().addHandler(h)
    logging.getLogger().setLevel(logging.INFO)
    e.handler = h
    yield e
    logging.getLogger().removeHandler(h)
    jobs.shutdown()
    media.set_approved_roots(None)
    jobs.config.adapter = None
    jobs.config.vlm_stub = False
    if db._db is not None:
        db._db.close()
    db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for = saved


def err(r, code, status=None):
    j = r.json()
    assert j["schema_version"] == 1 and j["error"]["code"] == code, j
    assert j["error"]["hint"]
    if status:
        assert r.status_code == status, (r.status_code, j)
    return j


def done(c: TestClient, job_id: str, timeout=120):
    j = jobs.wait(job_id, timeout)
    assert j["status"] == "done", (j["error"], j["type"])
    return j


@pytest.fixture(scope="module")
def flow(env):
    """Upload + ingest + analyze (with VLM stub) once; project drafted and generated once."""
    c = env.client
    r = upload(c, CLIP.read_bytes(), key="flow-upload-1")
    assert r.status_code == 201, r.text
    f = Env()
    f.asset_id, f.ingest_job = r.json()["asset_id"], r.json()["job_id"]
    f.upload_resp = r.json()
    done(c, f.ingest_job)
    a = c.post(f"{B}/assets/{f.asset_id}/analyze", json={"vlm": True})
    assert a.status_code == 202, a.text
    f.analyze = a.json()
    for jid in a.json()["job_ids"]:
        done(c, jid)
    p = c.post(f"{B}/projects", json={"asset_id": f.asset_id, "name": "Ad 15", "mode": "scene_sync"})
    assert p.status_code == 201, p.text
    f.project_id = p.json()["project"]["id"]
    return f


# --- contract ------------------------------------------------------------------------------------------------
EXPECTED = [
    ("post", "/assets"), ("get", "/assets/{asset_id}"), ("delete", "/assets/{asset_id}"),
    ("get", "/assets/{asset_id}/proxy"), ("get", "/assets/{asset_id}/thumbs/{scene_id}"),
    ("get", "/assets/{asset_id}/waveform"), ("post", "/assets/{asset_id}/analyze"),
    ("get", "/assets/{asset_id}/scenes"), ("put", "/assets/{asset_id}/scenes"), ("post", "/projects"),
    ("get", "/projects"), ("get", "/projects/{project_id}"), ("delete", "/projects/{project_id}"),
    ("post", "/projects/{project_id}/cuesheet/draft"), ("put", "/projects/{project_id}/cuesheet"),
    ("post", "/projects/{project_id}/undo"), ("post", "/projects/{project_id}/redo"),
    ("get", "/projects/{project_id}/revisions"), ("post", "/projects/{project_id}/generate"),
    ("post", "/projects/{project_id}/cues/{cue_id}/regenerate"),
    ("post", "/projects/{project_id}/takes/{take_id}/select"), ("post", "/projects/{project_id}/render"),
    ("get", "/projects/{project_id}/sync-report"), ("get", "/projects/{project_id}/preview"),
    ("post", "/projects/{project_id}/export"), ("get", "/exports/{artifact_id}/download"), ("get", "/status"),
    ("post", "/attestations"), ("post", "/attestations/{attestation_id}/revoke"), ("get", "/jobs/{job_id}"),
    ("post", "/jobs/{job_id}/cancel"), ("post", "/assets/from-root"),
]


def test_openapi_lists_every_architecture_endpoint(env):
    spec = env.client.get("/openapi.json").json()["paths"]
    for method, path in EXPECTED:
        assert method in spec.get(B + path, {}), (method, path)


def test_status_and_labels(env):
    j = env.client.get(f"{B}/status").json()
    assert j["generation"]["real"] is False and "FIXTURE" in j["generation"]["adapter"]
    assert j["network_egress"] is False and j["queue"]["peak"] <= 1


# --- upload / rights / limits --------------------------------------------------------------------------------
def test_upload_ingest_asset_fields_and_no_paths(env, flow):
    c = env.client
    a = c.get(f"{B}/assets/{flow.asset_id}").json()["asset"]
    assert a["status"] == "ready" and a["duration_us"] > 14_000_000 and a["width"] > 0 and a["fps_num"] > 0
    assert a["audio_present"] is True and a["has_proxy"] is True
    blob = json.dumps([a, flow.upload_resp])
    assert str(env.tmp) not in blob and "source.mp4" not in blob and "path" not in a
    # stored inside the app-owned dir, under a server-chosen name
    stored = store.get_video_asset(flow.asset_id, include_path=True)["path"]
    assert Path(stored).parent == jobs.asset_dir(flow.asset_id) and Path(stored).name == "source.mp4"


def test_upload_filename_traversal_is_ignored(env):
    r = upload(env.client, CLIP.read_bytes(), fn="..\\..\\evil/../x.mp4")
    assert r.status_code == 201
    p = Path(store.get_video_asset(r.json()["asset_id"], include_path=True)["path"])
    assert p.name == "source.mp4" and jobs.asset_dir(r.json()["asset_id"]) == p.parent
    done(env.client, r.json()["job_id"])


def test_upload_requires_attestation_before_file(env):
    c = env.client
    n0 = len(c.get(f"{B}/assets").json()["items"])
    r = upload(c, b"x" * 100, order=("file", "attestation"))
    err(r, "RIGHTS_REQUIRED", 403)
    r = upload(c, b"x" * 100, order=("file",))
    err(r, "RIGHTS_REQUIRED", 403)
    r = upload(c, b"x" * 100, att={**ATT, "owns_or_licensed": False})
    err(r, "RIGHTS_REQUIRED", 403)
    r = upload(c, b"x" * 100, att={"owns_or_licensed": "yes"})
    err(r, "INVALID_INPUT", 400)
    assert len(c.get(f"{B}/assets").json()["items"]) == n0
    assert not [d for d in (jobs.data_root() / "assets").iterdir()
                if not store.get_video_asset(d.name)]  # no orphan dirs
    actions = [i["action"] for i in l23_store.list_audit(500)["items"]]
    assert "vs.upload.denied" in actions


def test_upload_size_cap_413_leaves_no_files(env):
    c = env.client
    old = jobs.config.max_upload_bytes
    jobs.config.max_upload_bytes = 200_000
    try:
        before = set((jobs.data_root() / "assets").iterdir())
        r = upload(c, b"\0" * 400_000)
        err(r, "INVALID_INPUT", 413)
        assert set((jobs.data_root() / "assets").iterdir()) == before
    finally:
        jobs.config.max_upload_bytes = old


def test_corrupt_upload_gives_unsupported_media_job_error(env):
    c = env.client
    r = upload(c, (FIX / "corrupt_text_named_mp4.mp4").read_bytes())
    assert r.status_code == 201
    j = jobs.wait(r.json()["job_id"], 60)
    assert j["status"] == "failed" and j["error"]["code"] == "UNSUPPORTED_MEDIA"
    assert c.get(f"{B}/assets/{r.json()['asset_id']}").json()["asset"]["status"] == "failed"
    # the job endpoint exposes a typed code without a path
    assert str(env.tmp) not in json.dumps(c.get(f"{B}/jobs/{j['id']}").json())


def test_upload_idempotency(env):
    c = env.client
    data = CLIP.read_bytes()
    r1 = upload(c, data, key="idem-up-1")
    r2 = upload(c, data, key="idem-up-1")
    assert r1.status_code == 201 and r2.status_code == 200 and r2.headers["Idempotent-Replay"] == "true"
    assert r1.json()["asset_id"] == r2.json()["asset_id"] and r1.json()["job_id"] == r2.json()["job_id"]
    dirs = [d for d in (jobs.data_root() / "assets").iterdir() if d.is_dir()]
    assert len({d.name for d in dirs}) == len(dirs)
    err(upload(c, data + b"zz", key="idem-up-1"), "INVALID_INPUT", 400)
    done(c, r1.json()["job_id"])


# --- path safety ---------------------------------------------------------------------------------------------
def test_from_root_only_relative_inside_configured_root(env):
    c = env.client
    assert c.get(f"{B}/media-roots").json() == {"schema_version": 1, "roots": [{"index": 0}]}
    for rel in ("..\\x.mp4", "../x.mp4", "a/../../x.mp4", "C:\\Windows\\win.ini", "/etc/passwd", "\\\\srv\\s\\x",
                "http://evil/x.mp4", "nope.mp4"):
        r = c.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": rel, "attestation": ATT})
        assert r.status_code in (400, 404), (rel, r.text)
        assert r.json()["error"]["code"] == "INVALID_INPUT"
    err(c.post(f"{B}/assets/from-root", json={"root_index": 5, "relative_path": "clip_015s.mp4",
                                              "attestation": ATT}), "INVALID_INPUT", 400)
    err(c.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": "clip_015s.mp4",
                                              "attestation": {**ATT, "owns_or_licensed": False}}),
        "RIGHTS_REQUIRED", 403)
    # a raw path field is rejected as an unknown field
    err(c.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": "clip_015s.mp4", "attestation": ATT,
                                              "path": "C:/x.mp4"}), "INVALID_INPUT", 400)
    r = c.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": "clip_015s.mp4", "attestation": ATT})
    assert r.status_code == 201, r.text
    done(c, r.json()["job_id"])
    # deleting a referenced asset never touches the root file
    assert c.delete(f"{B}/assets/{r.json()['asset_id']}").json()["deleted"] is True
    assert CLIP.exists()


def test_malformed_ids_bodies_and_unknowns_are_typed(env):
    c = env.client
    err(c.get(f"{B}/assets/not-an-id"), "INVALID_INPUT", 400)
    err(c.get(f"{B}/assets/" + "0" * 32), "INVALID_INPUT", 404)
    err(c.get(f"{B}/projects/" + "0" * 32), "INVALID_INPUT", 404)
    err(c.get(f"{B}/jobs/nope"), "INVALID_INPUT", 400)
    err(c.post(f"{B}/projects", content=b"{not json", headers={"Content-Type": "application/json"}),
        "INVALID_INPUT", 400)
    err(c.post(f"{B}/projects", json=["x"]), "INVALID_INPUT", 400)
    err(c.post(f"{B}/projects", json={"asset_id": "0" * 32}), "INVALID_INPUT", 400)
    err(c.post(f"{B}/projects", json={"asset_id": "0" * 32, "name": "x", "mode": "emotional"}),
        "INVALID_INPUT", 404)


# --- analysis ------------------------------------------------------------------------------------------------
def test_analysis_results_proxy_thumb_waveform(env, flow):
    c = env.client
    assert len(flow.analyze["job_ids"]) == 2
    s = c.get(f"{B}/assets/{flow.asset_id}/scenes").json()
    assert len(s["scenes"]) >= 3 and s["visual_curve"]["values"] and s["heuristic"] is True
    assert all("thumb_path" not in x for x in s["scenes"])
    assert any(x["vlm_model"] == "STUB-NOT-AI" for x in s["scenes"])  # stub is labelled, never passed off as AI
    sid = s["scenes"][0]["id"]
    assert c.get(f"{B}/assets/{flow.asset_id}/thumbs/{sid}").headers["content-type"] == "image/jpeg"
    px = c.get(f"{B}/assets/{flow.asset_id}/proxy", headers={"Range": "bytes=0-99"})
    assert px.status_code == 206 and len(px.content) == 100
    w = c.get(f"{B}/assets/{flow.asset_id}/waveform").json()
    assert w["bins"] > 10 and max(w["peaks"]) > 0
    # analyze before ingest finished is refused; unknown asset is typed
    err(c.post(f"{B}/assets/{'1' * 32}/analyze", json={}), "INVALID_INPUT", 404)
    err(c.post(f"{B}/assets/{flow.asset_id}/analyze", json={"vlm_frames_per_scene": 9}), "INVALID_INPUT", 400)


def test_analyze_idempotency_key(env, flow):
    c = env.client
    h = {"Idempotency-Key": "an-1"}
    r1 = c.post(f"{B}/assets/{flow.asset_id}/analyze", json={"vlm": False}, headers=h)
    r2 = c.post(f"{B}/assets/{flow.asset_id}/analyze", json={"vlm": False}, headers=h)
    assert r1.status_code == 202 and r2.status_code == 200 and r2.headers["Idempotent-Replay"] == "true"
    assert r1.json()["job_ids"] == r2.json()["job_ids"]
    err(c.post(f"{B}/assets/{flow.asset_id}/analyze", json={"vlm": True}, headers=h), "INVALID_INPUT", 400)
    for j in r1.json()["job_ids"]:
        done(c, j)


def test_scene_edit_marks_user_edited(env, flow):
    c = env.client
    sc = c.get(f"{B}/assets/{flow.asset_id}/scenes").json()["scenes"]
    first = sc[0]
    r = c.put(f"{B}/assets/{flow.asset_id}/scenes", json={"scenes": [
        {"id": s["id"], "start_us": s["start_us"], "end_us": s["end_us"]} for s in sc]})
    assert r.status_code == 200 and all(s["user_edited"] for s in r.json()["scenes"])
    err(c.put(f"{B}/assets/{flow.asset_id}/scenes", json={"scenes": [{"id": first["id"], "thumb_path": "x"}]}),
        "INVALID_INPUT", 400)
    err(c.put(f"{B}/assets/{flow.asset_id}/scenes", json={"scenes": [
        {"id": first["id"], "start_us": 0, "end_us": 9_000_000},
        {"id": sc[1]["id"], "start_us": 5_000_000, "end_us": 9_500_000}]}), "INVALID_INPUT", 400)


# --- cue sheet / revisions -----------------------------------------------------------------------------------
def test_draft_edit_undo_redo_and_stale_409(env, flow):
    c = env.client
    p0 = c.get(f"{B}/projects/{flow.project_id}").json()["project"]
    assert p0["seq"] == 1 and p0["cuesheet"]["cues"] == []
    d = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": SECRET_PROMPT, "use_llm": False})
    assert d.status_code == 200, d.text
    rev1, sheet = d.json()["revision_id"], d.json()["cuesheet"]
    assert len(sheet["cues"]) >= 1
    flow.cue_ids = [x["id"] for x in sheet["cues"]]
    err(c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"use_llm": True}), "UNSUPPORTED_TASK", 422)
    e = c.put(f"{B}/projects/{flow.project_id}/cuesheet", json={"base_revision_id": rev1, "ops": [
        {"op": "cue.update", "cue_id": flow.cue_ids[0], "fields": {"title": "Opening"}}]})
    assert e.status_code == 200, e.text
    rev2 = e.json()["revision_id"]
    assert e.json()["cuesheet"]["cues"][0]["title"] == "Opening"
    err(c.put(f"{B}/projects/{flow.project_id}/cuesheet", json={"base_revision_id": rev1, "ops": [
        {"op": "cue.update", "cue_id": flow.cue_ids[0], "fields": {"title": "Stale"}}]}), "INVALID_INPUT", 409)
    err(c.put(f"{B}/projects/{flow.project_id}/cuesheet", json={"base_revision_id": rev2, "ops": [
        {"op": "cue.split"}]}), "INVALID_INPUT", 400)
    u = c.post(f"{B}/projects/{flow.project_id}/undo").json()
    assert u["revision_id"] == rev1 and u["can_redo"] is True
    r = c.post(f"{B}/projects/{flow.project_id}/redo").json()
    assert r["revision_id"] == rev2
    revs = c.get(f"{B}/projects/{flow.project_id}/revisions").json()["items"]
    assert [x["op"] for x in revs][:3] == ["project.create", "cuesheet.draft", "cue.update"]
    assert c.get(f"{B}/projects/{flow.project_id}/cuesheet").json()["revision_id"] == rev2


# --- generate / render / export ------------------------------------------------------------------------------
def test_generate_select_render_export_download_and_audit_scan(env, flow):
    c = env.client
    sockets = []
    real = socket.socket.connect

    def guard(self, addr, *a, **k):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        sockets.append(host)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"external connection attempted: {host}")
        return real(self, addr, *a, **k)
    socket.socket.connect = guard  # type: ignore[assignment]
    try:
        r = c.post(f"{B}/projects/{flow.project_id}/generate", json={"scope": "all", "variants": 2},
                   headers={"Idempotency-Key": "gen-1"})
        assert r.status_code == 202, r.text
        j = done(c, r.json()["job_ids"][0])
        assert j["result"]["adapter"].startswith("FIXTURE-STUB") and j["result"]["ai_output_takes"] == 0
        assert j["result"]["fixture_takes"] >= len(flow.cue_ids)
        rep = c.post(f"{B}/projects/{flow.project_id}/generate", json={"scope": "all", "variants": 2},
                     headers={"Idempotency-Key": "gen-1"})
        assert rep.status_code == 200 and rep.json()["job_ids"] == r.json()["job_ids"]
        takes = c.get(f"{B}/projects/{flow.project_id}/takes").json()["items"]
        cue0 = flow.cue_ids[0]
        mine = [t for t in takes if t["cue_id"] == cue0]
        assert len(mine) == 2 and all("audio_path" not in t for t in takes)
        sel = c.post(f"{B}/projects/{flow.project_id}/takes/{mine[1]['id']}/select", json={"cue_id": cue0})
        assert sel.status_code == 200
        assert next(x for x in sel.json()["cuesheet"]["cues"] if x["id"] == cue0)["take_id"] == mine[1]["id"]
        err(c.post(f"{B}/projects/{flow.project_id}/takes/{mine[0]['id']}/select", json={"cue_id": flow.cue_ids[-1]})
            if len(flow.cue_ids) > 1 else c.post(f"{B}/projects/{flow.project_id}/takes/{'2' * 32}/select",
                                                  json={"cue_id": cue0}), "INVALID_INPUT", 400)
        # regenerate one cue: one more take for that cue, others untouched
        n_before = len(c.get(f"{B}/projects/{flow.project_id}/takes").json()["items"])
        rg = c.post(f"{B}/projects/{flow.project_id}/cues/{cue0}/regenerate",
                    json={"prompt_override": SECRET_PROMPT, "seed": 7})
        assert rg.status_code == 202
        done(c, rg.json()["job_id"])
        assert len(c.get(f"{B}/projects/{flow.project_id}/takes").json()["items"]) == n_before + 1
        err(c.post(f"{B}/projects/{flow.project_id}/cues/nope/regenerate", json={}), "INVALID_INPUT", 404)
        # render
        rr = c.post(f"{B}/projects/{flow.project_id}/render", json={"preview": True})
        assert rr.status_code == 202
        jr = done(c, rr.json()["job_id"])
        assert jr["result"]["fixture_takes_only"] is True
        sr = c.get(f"{B}/projects/{flow.project_id}/sync-report").json()
        assert sr["report"]["hits_total"] >= 0 and "note" in sr["report"]
        pv = c.get(f"{B}/projects/{flow.project_id}/preview", headers={"Range": "bytes=0-43"})
        assert pv.status_code == 206 and pv.content[:4] == b"RIFF"
        # export
        ex = c.post(f"{B}/projects/{flow.project_id}/export", json={
            "formats": ["wav", "flac"], "stems": True, "interchange": ["json", "csv", "edl", "fcpxml"],
            "video": {"mode": "copy_video_replace_audio", "mix": "music_only"}})
        assert ex.status_code == 202, ex.text
        je = done(c, ex.json()["job_id"], 300)
        kinds = {a["kind"] for a in je["result"]["artifacts"]}
        assert {"audio.wav", "audio.flac", "stem", "stem.merged", "cuesheet.json", "cuesheet.csv", "edl",
                "fcpxml", "video"} <= kinds, kinds
        wav = next(a for a in je["result"]["artifacts"] if a["kind"] == "audio.wav")
        d = c.get(f"{B}/exports/{wav['artifact_id']}/download")
        assert d.status_code == 200 and d.content[:4] == b"RIFF" and len(d.content) == wav["bytes"]
        flow.wav_artifact = wav["artifact_id"]
        # the preview artifact is not downloadable through the export route
        pa = jobs.latest_artifact(flow.project_id, "preview")
        err(c.get(f"{B}/exports/{pa['id']}/download"), "INVALID_INPUT", 404)
        err(c.post(f"{B}/projects/{flow.project_id}/export", json={"video": {"mode": "reencode"}}),
            "UNSUPPORTED_TASK", 422)
        err(c.post(f"{B}/projects/{flow.project_id}/export", json={}), "INVALID_INPUT", 400)
        err(c.post(f"{B}/projects/{flow.project_id}/export", json={"formats": ["ogg"]}), "INVALID_INPUT", 400)
    finally:
        socket.socket.connect = real  # type: ignore[assignment]
    assert not [h for h in sockets if h not in ("127.0.0.1", "::1", "localhost")]
    # audit chain intact; no path / prompt / VLM summary / dialogue anywhere in audit or logs
    assert l23_store.verify_audit_chain()["ok"]
    blob = json.dumps(l23_store.list_audit(500)["items"]).lower()
    logs = "\n".join(env.log).lower()
    for needle in (SECRET_PROMPT, str(env.tmp).lower(), "source.mp4", "stub scene"):
        assert needle not in blob, needle
        assert needle not in logs, needle
    actions = {i["action"] for i in l23_store.list_audit(500)["items"]}
    assert {"vs.asset.create", "vs.job.create", "vs.job.done", "vs.revision", "vs.generate", "vs.export",
            "vs.render", "vs.attestation.bind"} <= actions
    # vlm summary text from the stub is not in the audit either
    sc = store.list_scenes(flow.asset_id)
    for s in sc:
        if s.get("vlm_summary"):
            assert s["vlm_summary"].lower() not in blob


def test_single_worker_one_job_at_a_time(env, flow):
    s = jobs.concurrency_stats()
    assert s["peak"] == 1


def test_queued_job_can_be_cancelled(env, flow):
    c = env.client
    slow = StubAdapter(sleep_s=0.6)
    jobs.config.adapter = slow
    try:
        g = c.post(f"{B}/projects/{flow.project_id}/generate", json={"scope": "all"}).json()["job_ids"][0]
        time.sleep(0.2)
        r = c.post(f"{B}/projects/{flow.project_id}/render", json={"preview": True}).json()["job_id"]
        cj = c.post(f"{B}/jobs/{r}/cancel").json()["job"]
        assert cj["status"] == "cancelled" and cj["error"]["code"] == "CANCELED"
        done(c, g, 120)
        assert jobs.get_job(r)["status"] == "cancelled"
    finally:
        jobs.config.adapter = StubAdapter()


def test_engine_error_codes_are_typed_in_job(env, flow):
    from app.l23.errors import ErrorCode
    c = env.client
    jobs.config.adapter = StubAdapter(fail_with=ErrorCode.GPU_BUSY)
    try:
        r = c.post(f"{B}/projects/{flow.project_id}/generate", json={"scope": "all"})
        j = jobs.wait(r.json()["job_ids"][0], 60)
        assert j["status"] == "failed" and j["error"]["code"] == "GPU_BUSY"
    finally:
        jobs.config.adapter = StubAdapter()


# --- rights gate ---------------------------------------------------------------------------------------------
def test_revoked_attestation_blocks_everything_and_queues_nothing(env):
    c = env.client
    r = upload(c, CLIP.read_bytes())
    asset_id = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    done(c, c.post(f"{B}/assets/{asset_id}/analyze", json={}).json()["job_ids"][0])
    pj = c.post(f"{B}/projects", json={"asset_id": asset_id, "name": "R", "mode": "emotional"}).json()["project"]["id"]
    c.post(f"{B}/projects/{pj}/cuesheet/draft", json={})
    att_id = store.get_video_asset(asset_id)["rights_attestation_id"]
    assert c.post(f"{B}/attestations/{att_id}/revoke").json()["attestation"]["revoked_at"]
    n_jobs = len(jobs.list_jobs())
    err(c.post(f"{B}/assets/{asset_id}/analyze", json={}), "RIGHTS_REQUIRED", 403)
    err(c.post(f"{B}/projects/{pj}/generate", json={}), "RIGHTS_REQUIRED", 403)
    err(c.post(f"{B}/projects/{pj}/render", json={}), "RIGHTS_REQUIRED", 403)
    err(c.post(f"{B}/projects/{pj}/export", json={"formats": ["wav"]}), "RIGHTS_REQUIRED", 403)
    err(c.post(f"{B}/projects/{pj}/cuesheet/draft", json={}), "RIGHTS_REQUIRED", 403)
    assert len(jobs.list_jobs()) == n_jobs  # nothing was queued
    assert "vs.rights.denied" in [i["action"] for i in l23_store.list_audit(500)["items"]]


def test_download_rechecks_attestation(env, flow):
    c = env.client
    art = jobs.get_artifact(flow.wav_artifact)
    att_id = store.get_video_asset(art["asset_id"])["rights_attestation_id"]
    assert c.get(f"{B}/exports/{flow.wav_artifact}/download").status_code == 200
    rights.revoke_attestation(att_id)
    err(c.get(f"{B}/exports/{flow.wav_artifact}/download"), "RIGHTS_REQUIRED", 403)


def test_job_start_gate_rechecks_rights(env):
    """A revoke between submit and start is honoured by the job itself (use-time re-check)."""
    c = env.client
    r = upload(c, CLIP.read_bytes())
    asset_id = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    gate = threading.Event()
    orig = jobs._handlers["vs.analyze_scenes"]

    def blocker(ctx):
        gate.wait(10)
        return orig(ctx)
    jobs._handlers["vs.analyze_scenes"] = blocker
    try:
        jid = c.post(f"{B}/assets/{asset_id}/analyze", json={}).json()["job_ids"][0]
        rights.revoke_attestation(store.get_video_asset(asset_id)["rights_attestation_id"])
        gate.set()
        j = jobs.wait(jid, 60)
    finally:
        jobs._handlers["vs.analyze_scenes"] = orig
        gate.set()
    assert j["status"] == "failed" and j["error"]["code"] == "RIGHTS_REQUIRED"


def test_attestation_endpoints(env):
    c = env.client
    err(c.post(f"{B}/attestations", json={**ATT, "owns_or_licensed": False}), "RIGHTS_REQUIRED", 403)
    err(c.post(f"{B}/attestations", json={"owns_or_licensed": True}), "INVALID_INPUT", 400)
    a = c.post(f"{B}/attestations", json=ATT)
    assert a.status_code == 201
    assert c.get(f"{B}/attestations/{a.json()['attestation']['id']}").json()["attestation"]["owns_or_licensed"]


# --- redaction -----------------------------------------------------------------------------------------------
def test_scrub_removes_prompt_vlm_summary_transcript_paths():
    out = jobs.scrub({"prompt": "wolves", "vlm_summary": "a man", "transcript": "kill you", "caption": "x",
                      "ok": 3, "note": r"see C:\Users\me\movie.mp4", "nested": [{"dialogue": "hi", "id": "a"}]})
    s = json.dumps(out)
    for needle in ("wolves", "a man", "kill you", "movie.mp4", "hi\""):
        assert needle not in s
    assert out["ok"] == 3 and out["nested"][0]["id"] == "a"


def test_delete_asset_and_project_flow(env):
    c = env.client
    r = upload(c, CLIP.read_bytes())
    aid = r.json()["asset_id"]
    done(c, r.json()["job_id"])
    pj = c.post(f"{B}/projects", json={"asset_id": aid, "name": "D", "mode": "emotional"}).json()["project"]["id"]
    err(c.delete(f"{B}/assets/{aid}"), "INVALID_INPUT", 409)
    assert c.delete(f"{B}/projects/{pj}").json()["deleted"] is True
    assert c.delete(f"{B}/assets/{aid}").json()["deleted"] is True
    assert not jobs.asset_dir(aid).exists()
    err(c.get(f"{B}/assets/{aid}"), "INVALID_INPUT", 404)
