"""Launcher for the REAL full backend app (app.main:app) on a loopback port, backend venv python, throwaway data dir.

Usage: python _real_full_backend.py <backend_dir> <tmp_dir> <port>
The generation queue is never started (no engine, no GPU, no model). Seeds one library track whose title/lyrics carry
secret-looking text (a Windows path and a token) so a resource test can prove the MCP server redacts it.
"""
import sys
from pathlib import Path

backend, tmp, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend)
import os  # noqa: E402
os.environ["REMIQORA_DATA_DIR"] = tmp
import uvicorn  # noqa: E402

from app import db, gen_queue  # noqa: E402
from app.track_store import store_track  # noqa: E402

gen_queue.queue.start = lambda: None
db.DB_PATH, db.DATA_DIR, db._db = Path(tmp) / "t.db", Path(tmp), None
WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00@\x1f\x00\x00@\x1f\x00\x00\x01\x00\x08\x00data\x00\x00\x00\x00"
store_track(model="ace_step", title=r"Take from C:\Users\someone\private\voices\sample.wav", lyrics="line one\nline two\nline three with Bearer abcdefghijklmnop1234",
            seed=7, duration_ms=100.0, wall_ms=None, params={"ref_audio": r"C:\Users\someone\private\ref.wav", "api_token": "tok_super_secret_value_123"},
            ext="wav", audio=WAV)
store_track(model="upload", title="Imported fixture", lyrics="", seed=None, duration_ms=100.0, wall_ms=None, params={}, ext="wav", audio=WAV)
uvicorn.run("app.main:app", host="127.0.0.1", port=port, log_level="warning")
