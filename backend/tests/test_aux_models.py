"""Auxiliary speech/separation models (STEM-003, LIB-013): manifest pins, HF-cache layout for htdemucs_6s, WER helper,
and refusal when a pack is not installed. No model is loaded here (real-model results: qa/evidence/5090/audit/batchV_models)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from app import aux_models, model_manager as mm  # noqa: E402
from app.api import routes_models  # noqa: E402

AUX = ("demucs_6s", "asr_whisper_base", "align_wav2vec2_en")
TOTAL_LIMIT = 3 * 1024 ** 3


def test_aux_packs_pinned_permissive_and_small():
    total = 0
    for pid in AUX:
        p = mm.PACKS[pid]
        assert len(p["revision"]) == 40 and (p["licence"] in ("MIT", "Apache-2.0") or (pid.startswith("demucs") and p["licence"].startswith("Code: MIT") and p["licence_note"]))
        assert p["repo"] in ("adefossez/HTDemucs-6s", "openai/whisper-base", "facebook/wav2vec2-base-960h")
        for e in p["files"]:
            assert len(e["sha256"]) == 64 and e["size"] > 0 and not e["path"].endswith((".bin", ".pt", ".pth", ".ckpt", ".pkl"))
            total += e["size"]
    assert total < TOTAL_LIMIT


def test_demucs_6s_pack_dir_is_hf_cache_snapshot(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    d = routes_models._pack_dir("demucs_6s")
    assert d == tmp_path / "models--adefossez--HTDemucs-6s" / "snapshots" / mm.PACKS["demucs_6s"]["revision"]


def test_hf_refs_written_after_install(tmp_path):
    blobs = {"a.safetensors": b"x" * 10, "b.yaml": b"models: ['x']\n"}
    packs = {"hfp": {"title": "t", "repo": "o/r", "revision": "1" * 40, "licence": "MIT", "subdir": "s", "hf_cache": True,
                     "files": [{"path": k, "size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in blobs.items()]}}
    root = tmp_path / "hub" / "models--o--r" / "snapshots" / ("1" * 40)
    m = mm.ModelManager(lambda i: root, tmp_path / "tmp", packs, allowed_origins=("http://127.0.0.1:1",))
    m._download = lambda pid, pack, e: _stage(tmp_path, e, blobs[e["path"]])  # type: ignore[method-assign]
    m._run("hfp", False)
    assert (tmp_path / "hub" / "models--o--r" / "refs" / "main").read_text() == "1" * 40
    assert m.verify("hfp") == {}


def _stage(tmp_path, e, data):
    p = tmp_path / "stage" / e["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_not_installed_pack_is_refused_not_guessed(tmp_path):
    packs = {k: v for k, v in mm.PACKS.items()}
    m = mm.ModelManager(lambda i: tmp_path / i, tmp_path / "tmp", packs)
    routes_models.set_manager_for_tests(m)
    aux_models._verified.clear()
    try:
        with pytest.raises(aux_models.AuxModelError, match="not installed"):
            aux_models.transcribe(tmp_path / "x.wav")
        with pytest.raises(aux_models.AuxModelError, match="not installed"):
            aux_models.align(tmp_path / "x.wav", ["hello"])
        assert aux_models.status()["asr_whisper_base"]["installed"] is False
    finally:
        routes_models.set_manager_for_tests(None)


def test_wer():
    assert aux_models.wer("the quick brown fox", "the quick brown fox") == 0.0
    assert aux_models.wer("the quick brown fox", "the quick red fox") == pytest.approx(0.25)
    assert aux_models.wer("a b", "") == 1.0


# ---- routes (aux model calls are faked: this checks the wiring, not model quality) ----
from test_library_ext import client, mk  # noqa: E402,F401


def test_align_route_stores_confidence_and_marks_unaligned(client, monkeypatch):
    tid = mk()
    from app import db
    db.get_db().execute("UPDATE tracks SET lyrics = ? WHERE id = ?", ("[verse]\nhello world\nবাংলা গান\nlast line", tid))
    db.get_db().commit()

    def fake_align(audio, lines, device="auto", timeout=900):
        assert lines == ["hello world", "বাংলা গান", "last line"]
        return {"lines": [{"i": 0, "t": 0.1, "end": 0.5, "confidence": 0.6, "aligned": True},
                          {"i": 1, "t": None, "end": None, "confidence": None, "aligned": False, "reason": "non-Latin"},
                          {"i": 2, "t": 0.9, "end": 1.0, "confidence": 0.3, "aligned": True}],
                "device": "cpu", "model": {"pack": "align_wav2vec2_en"}}

    monkeypatch.setattr(aux_models, "align", fake_align)
    r = client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"use_vocals": False})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["source"] == "aligned_wav2vec2_en"
    assert [ln["confidence"] for ln in d["lines"]] == [0.6, 0, 0.3]
    assert d["lines"][1]["t"] == 0.1  # unaligned line keeps the previous time, confidence 0
    assert d["unaligned"] == [{"line": 2, "reason": "non-Latin"}]
    assert "[00:00.10]hello world" in client.get(f"/api/tracks/{tid}/lyrics-timing.lrc").text


def test_align_and_transcribe_refuse_when_models_missing(client, monkeypatch):
    tid = mk()

    def boom(*a, **k):
        raise aux_models.AuxModelError("asr_whisper_base is not installed or failed verification")

    monkeypatch.setattr(aux_models, "transcribe", boom)
    monkeypatch.setattr(aux_models, "align", boom)
    assert client.post(f"/api/tracks/{tid}/transcribe", json={}).status_code == 409
    assert client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={}).status_code == 409
    assert client.post(f"/api/tracks/{tid}/transcribe", json={"language": "en;rm -rf"}).status_code == 422


def test_transcribe_route_reports_wer_and_flags_loops(client, monkeypatch):
    tid = mk()
    monkeypatch.setattr(aux_models, "transcribe", lambda *a, **k: {"text": "la la", "words": [], "degenerate": False})
    assert client.post(f"/api/tracks/{tid}/transcribe", json={}).json()["wer_vs_lyrics"] == 0.0
    monkeypatch.setattr(aux_models, "transcribe", lambda *a, **k: {"text": "x x x x x x x x", "words": [], "degenerate": True})
    d = client.post(f"/api/tracks/{tid}/transcribe", json={}).json()
    assert d["wer_vs_lyrics"] is None and "repetition loop" in d["note"]


def test_demucs_argv_falls_back_to_venv_exe_when_uv_lock_is_damaged(tmp_path, monkeypatch):
    from app import stems
    (tmp_path / "Scripts").mkdir()
    (tmp_path / "Scripts" / "demucs.exe").write_bytes(b"x")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "demucs").write_bytes(b"x")
    monkeypatch.setattr(stems, "DEMUCS_DIR", tmp_path)
    monkeypatch.setattr(stems, "DEMUCS_VENV", str(tmp_path))
    out = tmp_path / "o"
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    assert stems.demucs_argv("htdemucs_6s", out, tmp_path / "a.wav")[:2] == ["uv", "run"]
    (tmp_path / "uv.lock").write_bytes(b"\x24\x1a\x9c\x92\x6d\x85\xce\x6d")  # the B042 damage signature
    argv = stems.demucs_argv("htdemucs_6s", out, tmp_path / "a.wav")
    assert argv[0].endswith(("demucs.exe", "demucs")) and argv[1:3] == ["-n", "htdemucs_6s"]
