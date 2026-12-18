"""Launcher for the REAL editor-assistant inbox router (+ l23 audit) on a loopback port, backend venv python.

Usage: python _real_inbox_backend.py <backend_dir> <tmp_dir> <port>
No model, GPU or engine is touched; the inbox keeps plans in memory only.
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
from app.api import routes_assistant_inbox  # noqa: E402
from app.l23 import register_l23, store as l23_store  # noqa: E402

db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
l23_store._ready_for = None
app = FastAPI()
register_l23(app)
app.include_router(routes_assistant_inbox.router)
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
