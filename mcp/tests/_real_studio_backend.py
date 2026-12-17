"""Launcher for the REAL FastAPI routers (projects, collections, tracks, l23) on a loopback port, backend venv python.

Usage: python _real_studio_backend.py <backend_dir> <tmp_dir> <port>
No model, GPU or engine is touched. Seeds two voice profiles (valid and expired consent) through the backend's own store.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

backend, tmp, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend)
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import db  # noqa: E402
from app.api import routes_collections, routes_projects, routes_tracks  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402

db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
l23_store._ready_for = None
app = FastAPI()
register_l23(app)
for r in (routes_projects.router, routes_collections.router, routes_tracks.router):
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
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
