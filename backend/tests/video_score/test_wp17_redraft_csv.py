"""WP-17 tests: hit classes survive a redraft and a CSV round trip (WP-16 follow-up).

(1) Redraft: a hit the user marked mandatory keeps its class and user ownership through POST cuesheet/draft (precision
mode, real TestClient and the real router), and no hit id is duplicated.
(2) CSV: the hit_class / origin / accent_ok / recipe / class_source columns round-trip; a CSV written before WP-16 (no
such columns) still loads, the hits take the per-mode default and class_source stays 'default'.

FIXTURE NOTICE: the redraft test uses the synthetic clip qa/fixtures/vid/clip_015s.mp4 and the labelled StubAdapter
("FIXTURE-STUB (not AI)"). The CSV tests are pure functions on synthetic sheets. No audio quality is measured here.
"""
from __future__ import annotations

import csv
import io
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
from app.video_score import export as X, jobs, media, register_video_score, store  # noqa: E402
from app.video_score.cuesheet import fill_legacy_hit_classes  # noqa: E402
from app.video_score.generate import StubAdapter  # noqa: E402
from app.video_score.models import CueSheet  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
CLIP = FIX / "clip_015s.mp4"
B = "/api/video-score"
UI_ATT = {"schema_version": 1, "owns_or_licensed": True, "third_party_music_present": False,
          "allow_reference_audio": False, "third_party_music_licensed": False}


def _ffmpeg_ok() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


needs_clip = pytest.mark.skipif(not CLIP.exists() or not _ffmpeg_ok(),
                                reason="fixture clip or ffmpeg missing")


def multipart(parts):
    bd = "----vswp17boundary"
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
    tmp = tempfile.mkdtemp(prefix="vswp17_")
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
    e.client = TestClient(app, base_url="http://127.0.0.1:9000")
    yield e
    jobs.shutdown()
    media.set_approved_roots(None)
    jobs.config.adapter = None
    jobs.config.vlm_stub = False
    if db._db is not None:
        db._db.close()
    db.DB_PATH, db.DATA_DIR, db._db, l23_store._ready_for, store._ready_for, jobs._ready_for = saved


def _done(job_id: str, timeout=120):
    j = jobs.wait(job_id, timeout)
    assert j["status"] == "done", (j["error"], j["type"])


@pytest.fixture(scope="module")
def precision_project(env):
    c = env.client
    body, ctype = multipart([("attestation", json.dumps(UI_ATT).encode(), None),
                             ("file", CLIP.read_bytes(), "movie.mp4")])
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ctype, "Idempotency-Key": "vs-wp17-1"})
    assert r.status_code == 201, r.text
    asset_id = r.json()["asset_id"]
    _done(r.json()["job_id"])
    a = c.post(f"{B}/assets/{asset_id}/analyze", json={"vlm": False, "vlm_frames_per_scene": 1})
    assert a.status_code == 202, a.text
    for jid in a.json()["job_ids"]:
        _done(jid)
    pj = c.post(f"{B}/projects", json={"asset_id": asset_id, "name": "WP17", "mode": "precision",
                                       "settings": {}}).json()["project"]["id"]
    d = c.post(f"{B}/projects/{pj}/cuesheet/draft", json={"prompt": "", "use_llm": False})
    assert d.status_code == 200, d.text
    return pj


@needs_clip
def test_user_mandatory_class_survives_redraft_without_id_collision(env, precision_project):
    c, pj = env.client, precision_project
    g = c.get(f"{B}/projects/{pj}").json()["project"]
    rev = g["revision_id"]
    hits = g["cuesheet"]["hit_points"]
    assert hits, "the precision draft produced no hit points"
    target = next(h for h in hits if h["hit_class"] != "mandatory")
    r = c.put(f"{B}/projects/{pj}/cuesheet", json={"base_revision_id": rev, "ops": [
        {"op": "hit.update", "hit_id": target["id"], "fields": {"hit_class": "mandatory"}}]})
    assert r.status_code == 200, r.text
    d = c.post(f"{B}/projects/{pj}/cuesheet/draft", json={"prompt": "again", "use_llm": False})
    assert d.status_code == 200, d.text
    new_hits = d.json()["cuesheet"]["hit_points"]
    ids = [h["id"] for h in new_hits]
    assert len(ids) == len(set(ids)), f"hit ids collide after redraft: {ids}"
    kept = [h for h in new_hits if h["target_us"] == target["target_us"] and h["kind"] == target["kind"]]
    assert kept, "the user's hit disappeared from the redraft"
    assert kept[0]["hit_class"] == "mandatory" and kept[0]["class_source"] == "user"
    assert sum(1 for h in new_hits if h["class_source"] == "user") >= 1


def _sheet() -> CueSheet:
    cues = [{"id": "c0", "idx": 0, "start_us": 0, "end_us": 30_000_000},
            {"id": "c1", "idx": 1, "start_us": 30_000_000, "end_us": 60_000_000}]
    hits = [
        {"id": "h1", "cue_id": "c0", "target_us": 4_000_000, "kind": "cut", "weight": 0.5, "tolerance_ms": 40,
         "snap": "beat", "hit_class": "mandatory", "origin": "user", "accent_ok": False, "recipe": "cut_hit",
         "class_source": "user"},
        {"id": "h2", "cue_id": "c0", "target_us": 12_000_000, "kind": "climax", "weight": 0.9, "tolerance_ms": 30,
         "snap": "onset", "hit_class": "preferred", "origin": "scene", "accent_ok": True, "recipe": "cut_change",
         "class_source": "default"},
        {"id": "h3", "cue_id": "c1", "target_us": 40_000_000, "kind": "accent", "weight": 0.2, "tolerance_ms": 40,
         "snap": "beat", "hit_class": "optional", "origin": "system", "accent_ok": True, "recipe": None,
         "class_source": "user"},
    ]
    return CueSheet.model_validate({"video_id": "vid", "duration_us": 60_000_000, "fps": "25/1", "cues": cues,
                                    "hit_points": hits})


def test_csv_round_trip_keeps_hit_classes():
    cs = _sheet()
    text = X.cuesheet_to_csv(cs)
    back = X.cuesheet_from_csv(text)
    assert back == cs
    assert [h.hit_class for h in back.hit_points] == ["mandatory", "preferred", "optional"]
    assert [h.class_source for h in back.hit_points] == ["user", "default", "user"]
    assert back.hit_points[0].accent_ok is False and back.hit_points[2].recipe is None


def test_csv_old_format_without_hit_columns_loads_with_defaults():
    cs = _sheet()
    rows = list(csv.DictReader(io.StringIO(X.cuesheet_to_csv(cs), newline="")))
    old_cols = [c for c in X.CSV_COLUMNS if c not in ("hit_class", "origin", "accent_ok", "recipe", "class_source")]
    buf = io.StringIO()
    w = csv.DictWriter(buf, old_cols, lineterminator="\r\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    old = X.cuesheet_from_csv(buf.getvalue())
    assert all("hit_class" not in h.model_fields_set and h.class_source == "default" for h in old.hit_points)
    assert len(old.hit_points) == 3
    precision = fill_legacy_hit_classes(X.cuesheet_from_csv(buf.getvalue()), "precision")
    assert [h.hit_class for h in precision.hit_points] == ["preferred", "mandatory", "preferred"]
    assert all(h.class_source == "default" for h in precision.hit_points)
    via_param = X.cuesheet_from_csv(buf.getvalue(), mode="emotional")
    assert [h.hit_class for h in via_param.hit_points] == ["optional", "preferred", "optional"]
