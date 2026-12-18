"""SYS-003 / GPU-006: Offline mode blocks every non-loopback socket operation in the backend process (socket-level)."""
from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import egress  # noqa: E402
from app.api.routes_system import router as system_router  # noqa: E402
from app.l23 import register_l23, trust  # noqa: E402

egress.install()
REMOTE = ("93.184.216.34", 80)  # a public address; with the guard working it is never contacted


@pytest.fixture(autouse=True)
def _clean():
    egress.reset_for_tests()
    yield
    egress.reset_for_tests()


def test_no_remote_connection_reaches_the_real_socket_when_offline(monkeypatch):
    reached = []
    real = egress._orig["connect"]
    monkeypatch.setitem(egress._orig, "connect", lambda self, addr: reached.append(addr) or None)
    monkeypatch.setitem(egress._orig, "connect_ex", lambda self, addr: reached.append(addr) or 0)
    monkeypatch.setitem(egress._orig, "sendto", lambda self, data, *a: reached.append(a[-1]) or len(data))
    egress.set_offline(True, persist=False)
    s = socket.socket()
    with pytest.raises(egress.OfflineBlocked):
        s.connect(REMOTE)
    with pytest.raises(egress.OfflineBlocked):
        s.connect_ex(REMOTE)
    with pytest.raises(egress.OfflineBlocked):
        socket.create_connection(REMOTE, timeout=1)
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    with pytest.raises(egress.OfflineBlocked):
        u.sendto(b"x", ("8.8.8.8", 53))
    with pytest.raises(egress.OfflineBlocked):
        socket.getaddrinfo("example.com", 443)
    import urllib.error
    import urllib.request
    with pytest.raises(urllib.error.URLError, match="Offline mode"):
        urllib.request.urlopen("http://example.com/", timeout=2)
    assert reached == [], f"remote destinations reached the real socket: {reached}"
    assert egress.status()["blocked_count"] >= 6
    s.close(); u.close()
    assert real is not None


def test_loopback_still_works_when_offline():
    egress.set_offline(True, persist=False)
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    t = threading.Thread(target=lambda: srv.accept()[0].close(), daemon=True); t.start()
    c = socket.create_connection(("127.0.0.1", port), timeout=2)
    c.close(); srv.close()
    socket.getaddrinfo("localhost", port)


def test_online_does_not_block():
    assert not egress.is_offline()
    egress._check("connect", "93.184.216.34")  # no raise


def test_switch_endpoint_needs_trusted_ui_and_exports_env(monkeypatch, tmp_path):
    monkeypatch.setenv("REMIQORA_DATA_DIR", str(tmp_path))
    app = FastAPI(); register_l23(app); app.include_router(system_router)
    cl = TestClient(app, client=("127.0.0.1", 5000))
    assert cl.put("/api/system/offline", json={"offline": True}).status_code == 403
    r = cl.put("/api/system/offline", json={"offline": True}, headers={trust.UI_SESSION_HEADER: trust.session_secret()})
    assert r.status_code == 200 and r.json()["offline"] is True and r.json()["subprocess_env"]["HF_HUB_OFFLINE"] == "1"
    assert (tmp_path / "offline_mode.json").exists()
    assert cl.get("/api/system/offline").json()["offline"] is True


def test_gpu_compat_verdicts():
    from app import gpu_compat
    g5090 = {"name": "NVIDIA GeForce RTX 5090", "compute_cap": "12.0", "vram_mib": 32607}
    assert gpu_compat.assess(g5090, {"status": "ok", "arch": "sm_120"})["supported"]
    assert gpu_compat.assess(g5090, None)["supported"]
    old = gpu_compat.assess({"name": "NVIDIA GeForce GTX 1080", "compute_cap": "6.1", "vram_mib": 8192}, None)
    assert not old["supported"] and old["refusal"] == "GPU_INCOMPATIBLE" and old["cpu_fallback"] is False
    bad = gpu_compat.assess(g5090, {"status": "failed", "message": "no kernel image"})
    assert not bad["supported"] and "sm_120" in bad["message"]
    assert gpu_compat.parse("0, NVIDIA GeForce RTX 5090, GPU-abc, 12.0, 32607 MiB, 621.47")[0]["compute_cap"] == "12.0"


def test_gpu_device_picker_rejects_bogus(monkeypatch, tmp_path):
    from app import gpu_compat
    monkeypatch.setenv("REMIQORA_DATA_DIR", str(tmp_path))
    listing = [("0", "GPU-aaaa")]
    assert gpu_compat.set_preference("7", listing)["ok"] is False
    assert gpu_compat.set_preference("GPU-nope", listing)["ok"] is False
    assert gpu_compat.set_preference("GPU-aaaa", listing)["ok"] is True and gpu_compat.preference() == "GPU-aaaa"
    assert gpu_compat.set_preference("", listing)["ok"] is True


def test_blocked_probe_refuses_engine_start(tmp_path):
    from app import gpu_compat
    from app.l23.errors import L23Error
    assert gpu_compat.probe_refusal(tmp_path) is None  # never probed: dev run unaffected
    (tmp_path / "cuda-probe.json").write_text('{"status":"blocked","code":"arch-missing","message":"torch lacks sm_120"}')
    why = gpu_compat.probe_refusal(tmp_path)
    assert why and "sm_120" in why and "No CPU fallback" in why
    (tmp_path / "cuda-probe.json").write_text('{"status":"ok","code":"ok"}')
    assert gpu_compat.probe_refusal(tmp_path) is None
