import json

from app.api.routes_system import read_gpu_probe


def test_not_probed_when_no_file(tmp_path):
    assert read_gpu_probe(tmp_path)["status"] == "not_probed"


def test_reports_recorded_verdict(tmp_path):
    (tmp_path / "cuda-probe.json").write_text(json.dumps({
        "status": "ok", "code": "ok", "arch": "sm_120", "message": "m",
        "raw": {"device": "NVIDIA GeForce RTX 5090", "capability": [12, 0], "vram_mib": 32579,
                "torch": "2.7.1+cu128", "torch_cuda": "12.8", "kernel_ran": True}}), encoding="utf-8")
    r = read_gpu_probe(tmp_path)
    assert (r["status"], r["arch"], r["capability"], r["vram_mib"], r["torch"]) == ("ok", "sm_120", "12.0", 32579, "2.7.1+cu128")


def test_garbage_file_is_not_probed(tmp_path):
    (tmp_path / "cuda-probe.json").write_text("{nope", encoding="utf-8")
    assert read_gpu_probe(tmp_path)["status"] == "not_probed"
