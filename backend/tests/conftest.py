"""Test-suite wide settings. The resource admission (app/preflight.py, GPU-009) reads the REAL free VRAM/RAM/disk of the
machine; unit tests of the queue and routes must not depend on what else is using the GPU, so it is off here. The preflight
tests (tests/test_library_ext.py) inject their own probes / turn it on explicitly."""
import os

os.environ.setdefault("REMIQORA_PREFLIGHT", "off")
