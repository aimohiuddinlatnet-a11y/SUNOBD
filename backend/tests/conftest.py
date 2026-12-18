"""Test-suite wide settings. The resource admission (app/preflight.py, GPU-009) reads the REAL free VRAM/RAM/disk of the
machine; unit tests of the queue and routes must not depend on what else is using the GPU, so it is off here. The preflight
tests (tests/test_library_ext.py) inject their own probes / turn it on explicitly."""
import os

os.environ.setdefault("REMIQORA_PREFLIGHT", "off")

# Test isolation: every test process gets its own throw-away data dir BEFORE any app module is imported (app.config reads
# REMIQORA_DATA_DIR at import). Without this, suites that import `app` first wrote fixture WAVs / job files into the real
# source/backend/data. Test modules that set their own temp dir afterwards still work. tests/test_zz_real_data_untouched.py
# fails when the real data dir changed during the session.
import tempfile
from pathlib import Path

REAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SESSION_DATA_DIR = Path(tempfile.mkdtemp(prefix="l23_backend_tests_"))
os.environ["REMIQORA_DATA_DIR"] = str(SESSION_DATA_DIR)


def snapshot_real_data() -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) of every file under the real data/files, data/jobs and the real DB."""
    out: dict[str, tuple[int, int]] = {}
    for sub in ("files", "jobs"):
        for f in (REAL_DATA_DIR / sub).rglob("*"):
            if f.is_file():
                st = f.stat()
                out[str(f.relative_to(REAL_DATA_DIR))] = (st.st_size, st.st_mtime_ns)
    db = REAL_DATA_DIR / "aicollector.db"
    if db.is_file():
        st = db.stat()
        out[db.name] = (st.st_size, st.st_mtime_ns)
    return out


REAL_DATA_BEFORE = snapshot_real_data()
