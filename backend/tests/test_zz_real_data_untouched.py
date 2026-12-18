"""Guard: the test session must not create, change or remove anything in the real source/backend/data (uploads, jobs, DB).
Runs last (zz). Covers in-process tests only; the MCP suite has its own guard (source/mcp/tests/test_zz_real_data_untouched.py)."""
import os
from pathlib import Path

import conftest


def test_session_uses_isolated_data_dir():
    assert Path(os.environ["REMIQORA_DATA_DIR"]).resolve() != conftest.REAL_DATA_DIR.resolve()


def test_real_data_dir_unchanged():
    assert conftest.snapshot_real_data() == conftest.REAL_DATA_BEFORE
