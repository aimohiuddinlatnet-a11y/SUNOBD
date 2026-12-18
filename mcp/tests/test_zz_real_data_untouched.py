"""Guard (runs last): the MCP suite's real-backend launchers must not write into the real source/backend/data."""
import conftest


def test_real_backend_data_dir_unchanged():
    assert conftest.snapshot_real_data() == conftest.REAL_DATA_BEFORE
