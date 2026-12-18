"""Launcher for the REAL FastAPI jobs/tracks/L23 routers on a loopback port, run by the backend venv python (WP-03).

Usage: python _real_rights_backend.py <backend_dir> <tmp_dir> <port>. No engine, no GPU: jobs are only queued.
"""
import sys
from pathlib import Path

backend, tmp, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend)
import os  # noqa: E402
os.environ['REMIQORA_DATA_DIR'] = tmp  # isolate before app.config import
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app import db  # noqa: E402
from app.api.routes_engines import router as engines_router  # noqa: E402
from app.api.routes_jobs import router as jobs_router  # noqa: E402
from app.api.routes_stems import router as stems_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store as l23_store, trust  # noqa: E402

db.DB_PATH, db.DATA_DIR, db.FILES_DIR, db._db = Path(tmp) / "t.db", Path(tmp), Path(tmp) / "files", None
l23_store._ready_for = None
source_rights._tbl_for = None
trust.reset_for_tests("mcp-test-session-secret")
app = FastAPI()
for r in (jobs_router, tracks_router, stems_router, engines_router):
    app.include_router(r)
register_l23(app)
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
