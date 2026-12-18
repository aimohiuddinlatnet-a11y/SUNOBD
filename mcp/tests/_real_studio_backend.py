"""Launcher for the REAL FastAPI routers (projects, collections, tracks, l23) on a loopback port, backend venv python.

Usage: python _real_studio_backend.py <backend_dir> <tmp_dir> <port>
No model, GPU or engine is touched. Seeds two voice profiles (valid and expired consent) through the backend's own store.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

backend, tmp, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend)
import os  # noqa: E402
os.environ['REMIQORA_DATA_DIR'] = tmp  # before app.config is imported: tracks/jobs go to the test's own tmp dir, never the real data dir
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import db  # noqa: E402
from app.api import routes_collections, routes_library_ext, routes_projects, routes_tracks  # noqa: E402
from app.track_store import store_track  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402

db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
l23_store._ready_for = None
app = FastAPI()
register_l23(app)
for r in (routes_projects.router, routes_collections.router, routes_tracks.router, routes_library_ext.router):
    app.include_router(r)


@app.get("/api/jobs")
def _jobs():
    return {"jobs": []}


ok = l23_store.create_consent("Self", "self", ["render"], ["*"], False, "2099-01-01T00:00:00Z")
l23_store.review_consent(ok["id"], "approve", "tester")
l23_store.create_voice_profile("Valid voice", "Self", ok["id"])
old = l23_store.create_consent("Self", "self", ["render"], ["*"], False, "2020-01-02T00:00:00Z")
l23_store.review_consent(old["id"], "approve", "tester", now=datetime(2020, 1, 1, tzinfo=timezone.utc))
l23_store.create_voice_profile("Expired voice", "Self", old["id"])
for n in (1, 2, 3):  # three library tracks (silent WAV fixtures, not AI audio) for the playlist-order test
    store_track(model="upload", title=f"Fixture {n}", lyrics="", seed=None, duration_ms=100.0, wall_ms=None, params={}, ext="wav",
                audio=b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00@\x1f\x00\x00@\x1f\x00\x00\x01\x00\x08\x00data\x00\x00\x00\x00")
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
