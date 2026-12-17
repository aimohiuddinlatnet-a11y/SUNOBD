"""WP-21 tests: arrangement API (POST /arrange, GET /arrangement, POST /hits/{id}/correct), export gate (409
ARRANGEMENT_CONFLICT, audited accept_unresolved), idempotency, rights gate, GPU budget, GPU never touched.

FIXTURE NOTICE: the video is the synthetic clip qa/fixtures/vid/clip_015s.mp4; generation and repaint use the labelled
StubAdapter ("FIXTURE-STUB (not AI)", a click track). Nothing here is evidence of AI quality or of musical sync on a
real model; no VID row is marked PASS from these tests. Live GPU runs are separate (owner / coordinator).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402
from app.video_score import generate, jobs, media, register_video_score, revisions, store  # noqa: E402
from app.video_score.arrange import report as RP  # noqa: E402
from app.video_score.generate import StubAdapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
CLIP = FIX / "clip_015s.mp4"
ATT = {"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}
B = "/api/video-score"
HIT_FIELDS = {"hit_id", "cue_id", "hit_class", "kind", "target_us", "tolerance_ms", "status", "method", "measured_us",
              "error_ms", "error_frames", "within_tolerance", "reason_code", "alternatives", "config_hash", "step",
              "attempts", "baseline", "event_confidence"}


def _ffmpeg_ok() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


pytestmark = pytest.mark.skipif(not CLIP.exists() or not _ffmpeg_ok(), reason="fixture clip or ffmpeg missing")


def _multipart(parts):
    bd = "----vsboundary21"
    out = b""
    for name, data, fn in parts:
        out += f"--{bd}\r\n".encode()
        out += (f'Content-Disposition: form-data; name="{name}"' + (f'; filename="{fn}"' if fn else "") + "\r\n").encode()
        if fn:
            out += b"Content-Type: application/octet-stream\r\n"
        out += b"\r\n" + data + b"\r\n"
    return out + f"--{bd}--\r\n".encode(), f"multipart/form-data; boundary={bd}"


def _upload(c):
    body, ctype = _multipart([("attestation", json.dumps(ATT).encode(), None), ("file", CLIP.read_bytes(), "m.mp4")])
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ctype})
    assert r.status_code == 201, r.text
    return r.json()


def _done(job_id, timeout=300):
    j = jobs.wait(job_id, timeout)
    assert j["status"] == "done", (j["error"], j["type"])
    return j


def _err(r, code, status):
    j = r.json()
    assert r.status_code == status, (r.status_code, j)
    assert j["schema_version"] == 1 and j["error"]["code"] == code, j
    return j


class Env:
    pass


@pytest.fixture(scope="module")
def env():
    tmp = tempfile.mkdtemp(prefix="vswp21_")
    saved = (db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for, RP._ready_for)
    db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
    l23_store._ready_for = store._ready_for = jobs._ready_for = RP._ready_for = None
    media.set_approved_roots([FIX])
    stub = StubAdapter()
    jobs.config.adapter = stub
    jobs.config.vlm_stub = True
    cap = Path(tmp) / "caps.json"       # FIXTURE capability probe: repaint "verified" for the stub only
    cap.write_text(json.dumps({"models": {m: {"repaint": {"ok": True}} for m in ("acestep-v15-turbo",
                                                                                  "acestep-v15-base")}}))
    jobs.config.capabilities_path = str(cap)
    # GPU never touched: the real adapter must never be constructed by these tests
    real_init = generate.HarnessAdapter.__init__

    def boom(self, *a, **k):
        raise AssertionError("HarnessAdapter (real GPU) constructed in a stub test")
    generate.HarnessAdapter.__init__ = boom
    app = FastAPI()
    register_l23(app)
    assert register_video_score(app) is True
    e = Env()
    e.client, e.stub, e.tmp = TestClient(app, base_url="http://127.0.0.1:9000"), stub, Path(tmp)
    c = e.client
    up = _upload(c)
    e.asset_id = up["asset_id"]
    _done(up["job_id"])
    for jid in c.post(f"{B}/assets/{e.asset_id}/analyze", json={}).json()["job_ids"]:
        _done(jid)
    yield e
    generate.HarnessAdapter.__init__ = real_init
    jobs.shutdown()
    media.set_approved_roots(None)
    jobs.config.adapter = None
    jobs.config.vlm_stub = False
    jobs.config.capabilities_path = None
    if db._db is not None:
        db._db.close()
    (db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for,
     RP._ready_for) = saved


def _project(env, mode, name="A"):
    c = env.client
    p = c.post(f"{B}/projects", json={"asset_id": env.asset_id, "name": name, "mode": mode})
    assert p.status_code == 201, p.text
    pid = p.json()["project"]["id"]
    d = c.post(f"{B}/projects/{pid}/cuesheet/draft", json={})
    assert d.status_code == 200, d.text
    return pid


def _arrange(env, pid, body=None, key=None):
    h = {"Idempotency-Key": key} if key else {}
    r = env.client.post(f"{B}/projects/{pid}/arrange", json=body or {}, headers=h)
    assert r.status_code in (200, 202), r.text
    return r


@pytest.fixture(scope="module")
def precision(env):
    pid = _project(env, "precision", "P")
    n0 = len(env.stub.calls)
    r = _arrange(env, pid, key="arr-key-1")
    j = _done(r.json()["job_id"])
    a = env.client.get(f"{B}/projects/{pid}/arrangement")
    assert a.status_code == 200, a.text
    f = Env()
    f.pid, f.job, f.resp, f.arr, f.calls = pid, j, r.json(), a.json(), env.stub.calls[n0:]
    f.accent_audio = env.client.get(f"{B}/projects/{pid}/arrangement/accents/audio")
    return f


# --- contract ------------------------------------------------------------------------------------------------
def test_openapi_lists_arrangement_endpoints(env):
    spec = env.client.get("/openapi.json").json()["paths"]
    for m, pth in (("post", "/projects/{project_id}/arrange"), ("get", "/projects/{project_id}/arrangement"),
                   ("post", "/projects/{project_id}/arrangement/plan"),
                   ("post", "/projects/{project_id}/hits/{hit_id}/correct"),
                   ("get", "/projects/{project_id}/arrangement/accents/audio")):
        assert m in spec.get(B + pth, {}), (m, pth)


def test_plan_is_cpu_only_and_returns_preflight(env):
    pid = _project(env, "precision", "plan")
    n0 = len(env.stub.calls)
    r = env.client.post(f"{B}/projects/{pid}/arrangement/plan")
    assert r.status_code == 200, r.text
    pre = r.json()["preflight"]
    assert {"ok_for_gpu", "cues", "blocking_conflicts", "conflicts"} <= set(pre)
    assert all(c["meter"] in (None, "4/4") for c in pre["cues"])
    assert len(env.stub.calls) == n0                       # no engine call
    _err(env.client.get(f"{B}/projects/{pid}/arrangement"), "INVALID_INPUT", 404)


def test_arrange_response_report_and_labels(env, precision):
    resp = precision.resp
    assert "preflight" in resp and resp["job_id"]
    arr = precision.arr["arrangement"]
    rep = arr["report"]
    assert arr["status"] == "done" and arr["current"] is True and arr["kind"] == "arrange"
    assert rep["measured_on"] == "final_render" and rep["sample_rate"] == 48000
    assert rep["labels"]["fixture"] is True and rep["labels"]["ai_output_takes"] is False
    assert rep["continuity"]["listening_approval"] == "pending"
    sheet = revisions.current(precision.pid)["cuesheet"]
    ids = {h["id"] for h in sheet["hit_points"]}
    rows = {h["hit_id"]: h for h in rep["hits"]}
    assert set(rows) == ids                                # every hit reported: nothing dropped
    for h in rep["hits"]:
        assert HIT_FIELDS <= set(h), set(HIT_FIELDS) - set(h)
        assert h["status"] in ("HONOURED", "UNRESOLVED", "EXCLUDED_BY_MODE")
        if h["status"] == "HONOURED":
            assert h["within_tolerance"] and abs(h["error_ms"]) <= h["tolerance_ms"] + 1e-6
            assert h["method"] in ("NATIVE", "WARP", "BAR_EDIT", "ACCENT_SYNTH", "ACCENT_AI", "REPAINT")
        else:
            assert h["reason_code"]                        # typed reason, never silent
        if h["hit_class"] == "mandatory" and h["status"] != "HONOURED":
            assert h["hit_id"] in rep["export_gate"]["unresolved_mandatory"]
        assert h["tolerance_ms"] <= h["tolerance_hit_ms"] + 1e-9     # tolerance never loosened
        assert h["hit_class"] == next(x for x in sheet["hit_points"] if x["id"] == h["hit_id"])["hit_class"]
    agg = rep["aggregates"]
    assert agg["mandatory_total"] == sum(1 for h in rep["hits"] if h["hit_class"] == "mandatory")
    assert rep["gpu"]["calls"] <= rep["gpu"]["budget"]["max_calls"] == 12      # 15 s video -> 30 s tier
    assert rep["chance_level"]["positions"] >= 0 and "baseline" in rep


def test_generation_requests_pulse_and_meter_at_gen_bpm(env, precision):
    gens = [c for c in precision.calls if c["task"] == "text2music"]
    assert gens, "base takes were generated through the stub"
    plans = precision.arr["arrangement"]["plans"]["plans"]
    bpms = {p["gen_bpm"] for p in plans.values()}
    for c in gens:
        assert c["timesignature"] == "4"
        assert "steady rhythmic pulse" in c["caption"]
        assert c["bpm"] in bpms


def test_idempotency_key_replay_and_rerun_reuses_arranged_take(env, precision):
    c = env.client
    r2 = c.post(f"{B}/projects/{precision.pid}/arrange", json={}, headers={"Idempotency-Key": "arr-key-1"})
    assert r2.status_code == 200 and r2.headers.get("Idempotent-Replay") == "true"
    assert r2.json()["job_id"] == precision.resp["job_id"]
    rev0 = revisions.current(precision.pid)["revision_id"]
    n0 = len(env.stub.calls)
    j = _done(_arrange(env, precision.pid, {"generate": "missing"}).json()["job_id"])
    assert j["status"] == "done"
    rep2 = c.get(f"{B}/projects/{precision.pid}/arrangement").json()["arrangement"]["report"]
    assert revisions.current(precision.pid)["revision_id"] == rev0         # identical audio -> no new revision
    rep1 = precision.arr["arrangement"]["report"]
    assert [c_["arranged_take_id"] for c_ in rep2["cues"]] == [c_["arranged_take_id"] for c_ in rep1["cues"]]
    key = ("hit_id", "status", "method", "measured_us", "reason_code")
    assert [{k: h[k] for k in key} for h in rep2["hits"]] == [{k: h[k] for k in key} for h in rep1["hits"]]
    assert not [x for x in env.stub.calls[n0:] if x["task"] == "text2music"]     # takes exist: no regeneration


def test_export_gate_409_then_audited_accept(env, precision):
    c = env.client
    pid = precision.pid
    cur = revisions.current(pid)
    cue = cur["cuesheet"]["cues"][0]
    # a new mandatory hit makes the arrangement stale: nothing measured on this revision -> gate blocks
    r = c.put(f"{B}/projects/{pid}/cuesheet", json={"base_revision_id": cur["revision_id"], "ops": [
        {"op": "hit.add", "hit": {"id": "h_wp21_gate", "cue_id": cue["id"], "kind": "impact",
                                  "target_us": cue["start_us"] + 1_234_567, "hit_class": "mandatory",
                                  "tolerance_ms": 40}}]})
    assert r.status_code == 200, r.text
    n_jobs = len(jobs.list_jobs(pid))
    x = c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"]})
    j = _err(x, "ARRANGEMENT_CONFLICT", 409)
    assert "h_wp21_gate" in [u["hit_id"] for u in j["unresolved_mandatory"]]
    assert all(u["reason_code"] for u in j["unresolved_mandatory"])
    assert len(jobs.list_jobs(pid)) == n_jobs                               # nothing queued
    _err(c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"], "accept_unresolved": ["other"]}),
         "ARRANGEMENT_CONFLICT", 409)
    _err(c.post(f"{B}/projects/{pid}/hits/h_wp21_gate/correct", json={}), "INVALID_INPUT", 409)  # stale
    ok = c.post(f"{B}/projects/{pid}/export", json={"formats": ["wav"], "accept_unresolved": True,
                                                    "author": "owner-test"})
    assert ok.status_code == 202, ok.text
    _done(ok.json()["job_id"])
    acts = [i for i in l23_store.list_audit(1000)["items"] if i["action"] == "vs.arrangement.accept_unresolved"]
    assert acts, "acceptance must be audited"


def test_correct_hit_one_ladder_pass(env):
    c = env.client
    pid = _project(env, "precision", "corr")
    _done(_arrange(env, pid).json()["job_id"])
    rep = c.get(f"{B}/projects/{pid}/arrangement").json()["arrangement"]
    target = next((h for h in rep["report"]["hits"] if h["status"] != "HONOURED"
                   and h["status"] != "EXCLUDED_BY_MODE"), rep["report"]["hits"][0])
    _err(c.post(f"{B}/projects/{pid}/hits/{target['hit_id']}/correct", json={"strategy": "magic"}),
         "INVALID_INPUT", 400)
    _err(c.post(f"{B}/projects/{pid}/hits/nope/correct", json={}), "INVALID_INPUT", 404)
    r = c.post(f"{B}/projects/{pid}/hits/{target['hit_id']}/correct", json={"strategy": "auto"})
    assert r.status_code == 202, r.text
    _done(r.json()["job_id"])
    new = c.get(f"{B}/projects/{pid}/arrangement").json()["arrangement"]
    assert new["kind"] == "correct" and new["parent_id"] == rep["arrangement_id"]
    assert new["report"]["correction"]["hit_id"] == target["hit_id"]
    assert {h["hit_id"] for h in new["report"]["hits"]} == {h["hit_id"] for h in rep["report"]["hits"]}
    corrected = [cu for cu in new["report"]["cues"] if cu["corrected"]]
    assert [cu["cue_id"] for cu in corrected] == [target["cue_id"]]


def test_emotional_never_accents_and_restricts_strategies(env):
    c = env.client
    pid = _project(env, "emotional", "emo")
    _done(_arrange(env, pid, {"accents": True, "ai_accents": True}).json()["job_id"])
    rep = c.get(f"{B}/projects/{pid}/arrangement").json()["arrangement"]["report"]
    assert rep["accent_layer"] is False and all(not cu["accents"] for cu in rep["cues"])
    assert rep["options"]["accents"] is False
    for h in rep["hits"]:
        assert h["method"] not in ("ACCENT_SYNTH", "ACCENT_AI", "BAR_EDIT", "REPAINT")
        for a in h["attempts"]:
            assert a["step"] in ("NATIVE", "WARP")
    hid = rep["hits"][0]["hit_id"]
    for s in ("accent", "repaint", "bar_edit"):
        _err(c.post(f"{B}/projects/{pid}/hits/{hid}/correct", json={"strategy": s}), "INVALID_INPUT", 400)


def test_gpu_budget_exceeded_is_typed(env):
    c = env.client
    pid = _project(env, "scene_sync", "budget")
    n0 = len(env.stub.calls)
    _done(_arrange(env, pid, {"gpu_budget": {"max_calls": 0}}).json()["job_id"])
    assert len(env.stub.calls) == n0                       # no engine call beyond the budget
    rep = c.get(f"{B}/projects/{pid}/arrangement").json()["arrangement"]["report"]
    assert rep["gpu"]["exceeded"] is True and rep["gpu"]["code"] == "GPU_BUDGET_EXCEEDED"
    assert rep["gpu"]["calls"] == 0
    assert rep["missing_takes"]                            # nothing generated -> cues reported, hits not dropped
    assert {h["reason_code"] for h in rep["hits"] if h["status"] == "UNRESOLVED"} <= {"NO_TAKE", "EXCLUDED_BY_MODE"}


def test_rights_gate_queues_nothing(env):
    c = env.client
    up = _upload(c)
    _done(up["job_id"])
    for jid in c.post(f"{B}/assets/{up['asset_id']}/analyze", json={}).json()["job_ids"]:
        _done(jid)
    p = c.post(f"{B}/projects", json={"asset_id": up["asset_id"], "name": "R", "mode": "precision"}).json()
    pid = p["project"]["id"]
    c.post(f"{B}/projects/{pid}/cuesheet/draft", json={})
    att = store.get_video_asset(up["asset_id"])["rights_attestation_id"]
    c.post(f"{B}/attestations/{att}/revoke")
    n = len(jobs.list_jobs())
    _err(c.post(f"{B}/projects/{pid}/arrange", json={}), "RIGHTS_REQUIRED", 403)
    assert len(jobs.list_jobs()) == n


def test_accent_stem_is_separate_and_labelled(env, precision):
    rep = precision.arr["arrangement"]["report"]
    r = precision.accent_audio
    if rep["accent_layer"]:
        assert r.status_code == 200 and r.content[:4] == b"RIFF"
        assert rep["accent_label"] in ("synthetic accent", "accent layer (mixed provenance)")
        for cu in rep["cues"]:
            for a in cu["accents"]:
                assert a["label"] in ("synthetic accent", "AI generated accent (sliced)") or "FIXTURE" in a["label"]
    else:
        assert r.status_code == 404


def test_report_has_frozen_classes_cluster_policy_and_separate_metrics(env, precision):
    """WP-26: classes frozen before generation and unchanged after; cluster policy recorded; Priority-4 metrics are
    separate fields; disagreements are None in-backend (not measured), never a fake 0."""
    rep = precision.arr["arrangement"]["report"]
    fz = rep["class_freeze"]
    assert fz["taken"] == "before_generation" and fz["post_check"]["ok"] is True
    assert fz["post_check"]["sha256_pre"] == fz["post_check"]["sha256_post"] == fz["sha256"]
    sheet = {h["id"]: h["hit_class"] for h in revisions.current(precision.pid)["cuesheet"]["hit_points"]}
    assert all(sheet[r["hit_id"]] == r["hit_class"] for r in rep["hits"])   # (later tests may add hits)
    assert all("class_source" in r for r in rep["hits"])
    assert rep["cluster_policy"]["rules"]["version"] and len(rep["cluster_policy"]["treatment_plan_sha256"]) == 64
    assert isinstance(rep["clusters"], list)
    agg = rep["aggregates"]
    for k in ("mandatory_coverage", "eligible_coverage", "median_abs_error_verified_ms",
              "max_mandatory_abs_error_verified_ms", "missing_event_count", "backend_verifier_disagreements",
              "acceptance", "mandatory_coverage_pct", "median_abs_error_ms"):
        assert k in agg, k
    assert agg["backend_verifier_disagreements"] is None
    assert agg["missing_event_count"] == agg["eligible_total"] - agg["eligible_honoured"]
