"""SYS-002 / GPU-010: verified model manager against a LOCAL fake HTTP server. The files are tiny random fixtures
labelled NOT AI EVIDENCE: they prove download, resume (Range), hash verification, atomic move, quota, rollback."""
from __future__ import annotations

import hashlib
import http.server
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from app import egress, model_manager as mm  # noqa: E402
from app.l23.errors import L23Error  # noqa: E402

BLOB_A = os.urandom(300_000)  # NOT AI EVIDENCE - random bytes
BLOB_B = b"{\"fake\": true}"
STATE = {"corrupt": False, "ranges": [], "ignore_range": False, "slow": 0.0}


def _git_sha1(b: bytes) -> str:
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        data = {"w.bin": BLOB_A, "c.json": BLOB_B}.get(self.path.rsplit("/", 1)[-1])
        if data is None:
            self.send_error(404); return
        if STATE["corrupt"] and self.path.endswith("w.bin"):
            data = bytes(len(data))
        rng = self.headers.get("Range")
        STATE["ranges"].append(rng)
        start = int(rng.split("=")[1].split("-")[0]) if rng and not STATE["ignore_range"] else 0
        if rng and start >= len(data):
            self.send_response(416); self.end_headers(); return
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        body = data[start:]
        for i in range(0, len(body), 20_000):
            try:
                self.wfile.write(body[i:i + 20_000]); self.wfile.flush()
            except OSError:
                return
            if STATE["slow"]:
                time.sleep(STATE["slow"])


@pytest.fixture()
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    STATE.update(corrupt=False, ranges=[], ignore_range=False, slow=0.0)
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def make(tmp_path, origin, quota=None, blob=BLOB_A):
    packs = {"fake": {"title": "fake", "repo": "x/y", "revision": "r1", "licence": "MIT", "subdir": "fake",
                      "files": [{"path": "sub/w.bin", "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "kind": "w"},
                                {"path": "c.json", "size": len(BLOB_B), "git_sha1": _git_sha1(BLOB_B), "kind": "config"}]}}
    return mm.ModelManager(lambda i: tmp_path / "models" / "fake", tmp_path / "tmp", packs, allowed_origins=(origin,), quota_bytes=quota)


def test_install_verify_and_versions(tmp_path, server):
    m = make(tmp_path, server)
    with pytest.raises(L23Error):
        m.start_install("fake", "")  # no owner approval
    m.start_install("fake", "owner")
    assert m.wait("fake")["status"] == "installed"
    assert m.verify("fake") == {}
    d = m.describe("fake", verify_hash=True)
    assert d["installed"] and all(f["verified"] and f["actual_bytes"] == f["download_bytes"] for f in d["files"])
    assert m.versions("fake")["versions"][-1]["approved_by"] == "owner"
    assert not (tmp_path / "tmp" / "fake").exists()


def test_corrupt_download_never_reaches_model_folder(tmp_path, server):
    STATE["corrupt"] = True
    m = make(tmp_path, server)
    m.start_install("fake", "owner")
    r = m.wait("fake")
    assert r["status"] == "failed" and "verification failed" in r["error"]
    assert not (tmp_path / "models" / "fake" / "sub" / "w.bin").exists()


def test_pause_and_resume_uses_range_and_verifies(tmp_path, server):
    STATE["slow"] = 0.03
    m = make(tmp_path, server)
    m.start_install("fake", "owner")
    time.sleep(0.25)
    m.pause("fake")
    assert m.wait("fake")["status"] == "paused"
    part = m._part("fake", m.packs["fake"]["files"][0])
    got = part.stat().st_size
    assert 0 < got < len(BLOB_A)
    STATE["slow"] = 0.0
    m.start_install("fake", "owner")
    assert m.wait("fake")["status"] == "installed"
    assert any(r == f"bytes={got}-" for r in STATE["ranges"])  # resumed, not restarted
    assert m.verify("fake") == {}


def test_server_ignoring_range_restarts_cleanly(tmp_path, server):
    STATE["slow"] = 0.03
    m = make(tmp_path, server)
    m.start_install("fake", "owner"); time.sleep(0.25); m.pause("fake"); m.wait("fake")
    STATE["slow"] = 0.0; STATE["ignore_range"] = True
    m.start_install("fake", "owner")
    assert m.wait("fake")["status"] == "installed" and m.verify("fake") == {}


def test_quota_and_host_policy(tmp_path, server):
    with pytest.raises(L23Error) as e:
        make(tmp_path, server, quota=1000).start_install("fake", "owner")
    assert e.value.code.value == "DISK_FULL"
    m = make(tmp_path, "https://huggingface.co")
    m.packs["fake"]["repo"] = "x/y"
    egress.set_offline(True, persist=False)
    try:
        with pytest.raises(L23Error) as e2:
            m.start_install("fake", "owner")
        assert e2.value.code.value == "OFFLINE_MODE"
    finally:
        egress.reset_for_tests()
    m2 = make(tmp_path, server)
    m2.allowed_origins = ("https://huggingface.co",)
    with pytest.raises(L23Error) as e3:
        m2._check_url(server + "/x")
    assert e3.value.code.value == "POLICY_VIOLATION"


def test_update_rollback_restores_previous_version(tmp_path, server):
    m = make(tmp_path, server)
    m.start_install("fake", "owner"); m.wait("fake")
    w = tmp_path / "models" / "fake" / "sub" / "w.bin"
    good = w.read_bytes()
    w.write_bytes(b"stale old version")  # a wrong/older file is replaced by the pinned one
    m.start_install("fake", "owner"); assert m.wait("fake")["status"] == "installed"
    assert w.read_bytes() == good
    r = m.rollback("fake")
    assert w.read_bytes() == b"stale old version" and "sub/w.bin" in r["restored"]
    m.rollback("fake")  # second rollback undoes the first
    assert w.read_bytes() == good


def test_real_manifests_are_pinned_and_licensed():
    for pid, p in mm.PACKS.items():
        assert len(p["revision"]) == 40 and (p["licence"] in ("MIT", "Apache-2.0") or (pid.startswith("demucs") and p["licence"].startswith("Code: MIT") and p["licence_note"]))  # permissive, commercial-use licences only
        assert all(("sha256" in e and len(e["sha256"]) == 64) or "git_sha1" in e for e in p["files"])
