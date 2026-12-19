"""WP8 (SYS-002 / GPU-010 / SYS-003 / SYS-010): pack lifecycle against a LOCAL loopback fake server and the real routes,
plus a real blocked outbound connection. Fixtures are random bytes, NOT AI evidence."""
from __future__ import annotations

import hashlib
import os
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import egress, model_manager as mm  # noqa: E402
from app.api import routes_models  # noqa: E402
from app.l23 import register_l23, trust  # noqa: E402
import test_sys002_model_manager as base  # noqa: E402
from test_sys002_model_manager import BLOB_A, BLOB_B, STATE, server, make  # noqa: E402,F401

egress.install()
W = Path("sub") / "w.bin"


def _installed(m, tmp_path):
    m.start_install("fake", "owner")
    assert m.wait("fake")["status"] == "installed"


def test_repair_redownloads_only_the_damaged_file(tmp_path, server):
    m = make(tmp_path, server)
    _installed(m, tmp_path)
    tgt = tmp_path / "models" / "fake"
    (tgt / W).write_bytes(BLOB_A[:-1] + b"\x00")  # same size, wrong hash: silent bit damage
    assert m.verify("fake") == {"sub/w.bin": "sha256 mismatch"}
    assert not m.describe("fake", verify_hash=True)["files"][0]["verified"]
    STATE["ranges"].clear()
    served_before = len(STATE["ranges"])
    m.start_install("fake", "owner")  # repair = the same pinned install
    assert m.wait("fake")["status"] == "installed" and m.verify("fake") == {}
    assert (tgt / W).read_bytes() == BLOB_A
    assert len(STATE["ranges"]) - served_before == 1  # only w.bin was fetched, c.json was already good
    (tgt / "c.json").unlink()
    m.start_install("fake", "owner"); assert m.wait("fake")["status"] == "installed"
    assert (tgt / "c.json").read_bytes() == BLOB_B


def test_resume_survives_a_manager_restart(tmp_path, server):
    STATE["slow"] = 0.03
    m = make(tmp_path, server)
    m.start_install("fake", "owner"); time.sleep(0.25); m.pause("fake"); assert m.wait("fake")["status"] == "paused"
    got = m._part("fake", m.packs["fake"]["files"][0]).stat().st_size
    assert 0 < got < len(BLOB_A)
    STATE["slow"] = 0.0
    m2 = make(tmp_path, server)  # a new process: only the .part on disk remains
    assert m2.progress("fake") == {}
    assert m2._remaining_bytes("fake", False) == len(BLOB_A) - got + len(BLOB_B)  # byte accounting counts the part
    m2.start_install("fake", "owner"); assert m2.wait("fake")["status"] == "installed"
    assert f"bytes={got}-" in STATE["ranges"] and m2.verify("fake") == {}


def test_byte_accounting_actual_equals_served_equals_expanded(tmp_path, server):
    m = make(tmp_path, server)
    d0 = m.describe("fake")
    assert not d0["installed"] and d0["required_bytes"] == len(BLOB_A) + len(BLOB_B) and all(f["actual_bytes"] == 0 for f in d0["files"])
    _installed(m, tmp_path)
    pr = m.progress("fake")
    assert pr["bytes_total"] == pr["bytes_done"] == len(BLOB_A) + len(BLOB_B)
    d = m.describe("fake", verify_hash=True)
    assert sum(f["actual_bytes"] for f in d["files"]) == d["required_bytes"] and d["installed"]


def test_relocation_to_another_folder_reinstalls_and_old_stays_intact(tmp_path, server):
    where = {"p": tmp_path / "locA" / "fake"}
    packs = make(tmp_path, server).packs
    m = mm.ModelManager(lambda i: where["p"], tmp_path / "tmp", packs, allowed_origins=(server,))
    _installed(m, tmp_path)
    assert m.describe("fake")["target"] == str(tmp_path / "locA" / "fake")
    where["p"] = tmp_path / "locB" / "fake"  # the user chose another storage location
    assert not m.describe("fake")["installed"] and m.verify("fake")  # new place: reported missing, never silently "ok"
    _installed(m, tmp_path)
    assert m.verify("fake") == {} and (tmp_path / "locA" / "fake" / W).read_bytes() == BLOB_A  # old copy untouched
    # moving the installed folder by hand (what the Storage "move" does) keeps the manifest verifying
    moved = tmp_path / "locC" / "fake"; moved.parent.mkdir(); os.replace(where["p"], moved); where["p"] = moved
    assert m.verify("fake") == {}


def test_real_routes_install_pause_cancel_with_trust_and_approval(tmp_path, server, monkeypatch):
    monkeypatch.setenv("REMIQORA_DATA_DIR", str(tmp_path / "data"))
    m = make(tmp_path, server)
    routes_models.set_manager_for_tests(m)
    try:
        app = FastAPI(); register_l23(app); app.include_router(routes_models.router)
        cl = TestClient(app, client=("127.0.0.1", 5000))
        ui = {trust.UI_SESSION_HEADER: trust.session_secret()}
        assert cl.post("/api/model-packs/fake/install", json={"approved_by": "owner"}).status_code == 403  # untrusted caller
        assert cl.post("/api/model-packs/fake/install", json={"approved_by": " "}, headers=ui).status_code == 403  # no approval
        assert cl.post("/api/model-packs/fake/install", json={"approved_by": "owner"}, headers=ui).status_code == 200
        assert m.wait("fake")["status"] == "installed"
        g = cl.get("/api/model-packs/fake?verify=true").json()
        assert g["installed"] and all(f["verified"] for f in g["files"]) and g["licence"] == "MIT"
        assert cl.get("/api/model-packs/fake/versions").json()["versions"][-1]["approved_by"] == "owner"
    finally:
        routes_models.set_manager_for_tests(None)


def _lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # UDP connect sends nothing; it only selects the local interface
        ip = s.getsockname()[0]
    except OSError:
        ip = None
    finally:
        s.close()
    return ip


@pytest.mark.skipif(_lan_ip() in (None, "0.0.0.0") or (_lan_ip() or "").startswith("127."), reason="no non-loopback interface address")
def test_real_blocked_outbound_connection_is_counted_and_never_arrives():
    ip = _lan_ip()
    srv = socket.socket(); srv.bind(("0.0.0.0", 0)); srv.listen(5); srv.settimeout(1.0)
    port = srv.getsockname()[1]
    accepted = []

    def serve():
        for _ in range(3):
            try:
                c, _a = srv.accept(); accepted.append(c); c.close()
            except OSError:
                pass
    t = threading.Thread(target=serve, daemon=True); t.start()
    try:
        egress.reset_for_tests()
        egress.set_offline(False, persist=False)
        socket.create_connection((ip, port), timeout=2).close()  # online: a real connect to a non-loopback address works
        time.sleep(0.3); assert len(accepted) == 1
        egress.set_offline(True, persist=False)
        before = egress.status()["blocked_count"]
        with pytest.raises(egress.OfflineBlocked):
            socket.create_connection((ip, port), timeout=2)
        time.sleep(1.5)
        st = egress.status()
        assert st["blocked_count"] == before + 1 and st["recent_blocked"][-1]["target"] == ip
        assert len(accepted) == 1, "the offline attempt reached the real listener"
    finally:
        egress.reset_for_tests(); srv.close()
