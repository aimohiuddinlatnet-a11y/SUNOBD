"""Launcher for the REAL FastAPI app (video_score router) on a loopback port, run by the backend venv python.

Usage: python _real_backend.py <backend_dir> <fixture_dir> <tmp_dir> <port>
Generation uses the backend's labelled StubAdapter ("FIXTURE-STUB (not AI)") and the VLM stub: no GPU, no AI claim.
"""
import sys
from pathlib import Path

backend, fixtures, tmp, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, backend)
import os  # noqa: E402
os.environ['REMIQORA_DATA_DIR'] = tmp  # isolate before app.config import
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import db  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402
from app.video_score import jobs, media, register_video_score, store  # noqa: E402
from app.video_score.generate import StubAdapter  # noqa: E402

db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
l23_store._ready_for = store._ready_for = jobs._ready_for = None
media.set_approved_roots([Path(fixtures)])
jobs.config.adapter = StubAdapter()
jobs.config.vlm_stub = True
jobs.config.ingest_proxy = True
app = FastAPI()
register_l23(app)
assert register_video_score(app) is True
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
