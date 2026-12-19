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

    def fake_align(audio, lines, device="auto", timeout=900, language="en"):
        assert language == "en"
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
    assert d["unaligned"][0]["line"] == 2 and d["unaligned"][0]["reason"].startswith("Bengali script")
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


# ---- LIB-013: Bengali is refused / named, anchoring helpers, anchored result is labelled ----
def _worker():
    import importlib.util
    spec = importlib.util.spec_from_file_location("aux_worker_under_test", Path(aux_models.__file__).with_name("aux_worker.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_script_detection_names_bengali_and_latin_is_none():
    from app import lyric_timing as lt
    assert lt.script_of("সকাল হলো, চায়ের কাপে") == "Bengali"
    assert lt.script_of("hello world") is None and lt.script_of("") is None and lt.script_of("123 ...") is None
    assert lt.script_of("Привет") == "Cyrillic"
    assert "Bengali script" in lt.unsupported_reason("বাংলা") and "never guesses" in lt.unsupported_reason("বাংলা")


def test_all_bengali_lyrics_are_refused_with_a_message_and_nothing_is_saved(client, monkeypatch):
    tid = mk()
    from app import db
    db.get_db().execute("UPDATE tracks SET lyrics = ? WHERE id = ?", ("সকাল হলো\nনতুন দিনের গান", tid))
    db.get_db().commit()
    monkeypatch.setattr(aux_models, "align", lambda audio, lines, device="auto", timeout=900, language="en": {
        "lines": [{"i": i, "t": None, "end": None, "confidence": None, "aligned": False, "reason": "x"} for i in range(len(lines))], "device": "cpu"})
    r = client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"use_vocals": False})
    assert r.status_code == 422
    assert "Bengali" in r.json()["detail"] and "nothing was saved" in r.json()["detail"] and "Estimate" in r.json()["detail"]
    assert client.get(f"/api/tracks/{tid}/lyrics-timing").json()["lines"] == []  # an earlier / typed timing is never overwritten by a refusal


def test_refusal_does_not_overwrite_existing_timing(client, monkeypatch):
    tid = mk()
    from app import db
    db.get_db().execute("UPDATE tracks SET lyrics = ? WHERE id = ?", ("বাংলা গান", tid))
    db.get_db().commit()
    assert client.put(f"/api/tracks/{tid}/lyrics-timing", json={"lines": [{"t": 1.0, "text": "বাংলা গান"}]}).status_code == 200
    monkeypatch.setattr(aux_models, "align", lambda audio, lines, device="auto", timeout=900, language="en": {
        "lines": [{"i": 0, "t": None, "end": None, "confidence": None, "aligned": False}], "device": "cpu"})
    assert client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"use_vocals": False}).status_code == 422
    got = client.get(f"/api/tracks/{tid}/lyrics-timing").json()
    assert got["source"] == "manual" and got["lines"][0]["t"] == 1.0


def test_anchored_alignment_is_labelled_and_low_confidence_lines_listed(client, monkeypatch):
    tid = mk()
    from app import db
    db.get_db().execute("UPDATE tracks SET lyrics = ? WHERE id = ?", ("one\ntwo\nthree", tid))
    db.get_db().commit()
    monkeypatch.setattr(aux_models, "align", lambda audio, lines, device="auto", timeout=900, language="en": {
        "lines": [{"i": 0, "t": 0.1, "end": 0.4, "confidence": 0.5, "aligned": True}, {"i": 1, "t": 0.5, "end": 0.7, "confidence": 0.03, "aligned": True},
                  {"i": 2, "t": 0.8, "end": 0.9, "confidence": 0.4, "aligned": True}],
        "device": "cpu", "method": "segment_anchored", "segments": [[0.1, 0.9]], "gap_crossings_global": 1, "gap_crossings_anchored": 0})
    d = client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"use_vocals": False}).json()
    assert d["source"] == "aligned_wav2vec2_en_anchored" and d["alignment"]["method"] == "segment_anchored"
    assert d["low_confidence_lines"] == [2]


def test_activity_segments_and_partition_helpers():
    import numpy as np
    w = _worker()
    sr = 16000
    x = np.zeros(sr * 10, dtype=np.float32)
    x[int(1.0 * sr):int(3.0 * sr)] = 0.5      # 1.0-3.0 s
    x[int(3.2 * sr):int(3.4 * sr)] = 0.5      # gap 0.2 s: merged
    x[int(6.0 * sr):int(6.1 * sr)] = 0.5      # 0.1 s blip: dropped (under 0.3 s)
    x[int(7.0 * sr):int(9.0 * sr)] = 0.5      # 7.0-9.0 s
    segs = w.activity_segments(x, sr)
    assert [(round(a, 1), round(b, 1)) for a, b in segs] == [(1.0, 3.4), (7.0, 9.0)]
    assert w.activity_segments(np.zeros(sr, dtype=np.float32), sr) == []
    # 4 lines of equal size over segments of 2:2 -> 2 lines each, in order; an empty segment list gives nothing
    assert w.partition_lines([10, 10, 10, 10], [2.0, 2.0]) == [[0, 1], [2, 3]]
    assert w.partition_lines([30, 10], [1.0, 3.0]) == [[0], [1]] or w.partition_lines([30, 10], [3.0, 1.0]) == [[0], [1]]
    assert w.partition_lines([10, 10, 10], [1.0, 100.0, 1.0])[0] in ([], [0])
    flat = [i for part in w.partition_lines([5, 7, 3, 9, 1], [1.0, 2.0, 0.5, 4.0]) for i in part]
    assert flat == [0, 1, 2, 3, 4]                       # contiguous, in order, nothing dropped or repeated


def test_gap_crossings_counts_lines_held_across_a_breath():
    w = _worker()
    segs = [(4.75, 8.65), (9.7, 12.95), (14.15, 24.4)]
    assert w.gap_crossings({0: {"t": 12.348, "end": 16.031}}, segs) == 1      # runs across the 12.95-14.15 silence
    assert w.gap_crossings({0: {"t": 14.27, "end": 16.99}, 1: {"t": 4.8, "end": 8.5}}, segs) == 0


# ---- owner-approved 2026-12-19: Whisper large-v3 + Bengali CTC aligner (docs/OWNER_DECISIONS_2026-12-19.md) ----
def test_large_v3_and_bengali_packs_are_pinned_permissive_and_never_mms():
    for pid, repo in (("asr_whisper_large_v3", "openai/whisper-large-v3"), ("align_wav2vec2_bn", "arijitx/wav2vec2-xls-r-300m-bengali")):
        p = mm.PACKS[pid]
        assert p["repo"] == repo and p["licence"] == "Apache-2.0" and len(p["revision"]) == 40
        assert "mms" not in p["repo"].lower()  # torchaudio MMS_FA / facebook/mms-* are CC-BY-NC-4.0: refused
        for e in p["files"]:
            assert e["size"] > 0 and (len(e.get("sha256", "")) == 64 or len(e.get("git_sha1", "")) == 40)
    assert [e for e in mm.PACKS["asr_whisper_large_v3"]["files"] if e["path"] == "model.safetensors"][0]["size"] == 3087130976
    bn_weights = [e for e in mm.PACKS["align_wav2vec2_bn"]["files"] if e["path"] == "pytorch_model.bin"][0]
    assert bn_weights["kind"] == "pickle-hash-only" and len(bn_weights["sha256"]) == 64   # upstream has no safetensors: hash-pinned


def test_only_fixed_pack_ids_are_selectable(tmp_path):
    with pytest.raises(aux_models.AuxModelError, match="model must be one of"):
        aux_models.transcribe(tmp_path / "x.wav", model="../../etc/whatever")
    with pytest.raises(aux_models.AuxModelError, match="language must be one of"):
        aux_models.align(tmp_path / "x.wav", ["x"], language="mms")
    assert set(aux_models.ASR_MODELS) == {"base", "large-v3"} and set(aux_models.ALIGN_LANGS) == {"en", "bn"}


def test_missing_bengali_pack_is_an_error_not_a_fallback_to_english(tmp_path):
    m = mm.ModelManager(lambda i: tmp_path / i, tmp_path / "tmp", dict(mm.PACKS))
    routes_models.set_manager_for_tests(m)
    aux_models._verified.clear()
    try:
        with pytest.raises(aux_models.AuxModelError, match="align_wav2vec2_bn"):
            aux_models.align(tmp_path / "x.wav", ["বাংলা গান"], language="bn")
        with pytest.raises(aux_models.AuxModelError, match="asr_whisper_large_v3"):
            aux_models.transcribe(tmp_path / "x.wav", model="large-v3")
    finally:
        routes_models.set_manager_for_tests(None)


def test_lyric_language_and_bengali_normalisation():
    assert aux_models.lyric_language(["বাংলা গান", "hello"]) == "bn"
    assert aux_models.lyric_language(["hello world", "বাংলা"]) == "en"
    from app import aux_worker  # stdlib-only at import time

    assert aux_worker._norm_bn("আমার সোনার বাংলা, আমি তোমায় ভালবাসি। La la!") == "আমার সোনার বাংলা আমি তোমায় ভালবাসি"


def test_align_route_picks_the_bengali_pack_for_bengali_lyrics(client, monkeypatch):
    tid = mk()
    from app import db
    db.get_db().execute("UPDATE tracks SET lyrics = ? WHERE id = ?", ("[verse]\nআমার সোনার বাংলা\nআমি তোমায় ভালবাসি", tid))
    db.get_db().commit()
    seen = {}

    def fake_align(audio, lines, device="auto", timeout=900, language="en"):
        seen["language"] = language
        return {"lines": [{"i": 0, "t": 0.2, "end": 0.6, "confidence": 0.5, "aligned": True},
                          {"i": 1, "t": 0.8, "end": 1.0, "confidence": 0.05, "aligned": True}], "device": "cpu",
                "model": {"pack": "align_wav2vec2_bn"}, "method": "global"}

    monkeypatch.setattr(aux_models, "align", fake_align)
    r = client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"use_vocals": False})
    assert r.status_code == 200, r.text
    assert seen["language"] == "bn" and r.json()["source"] == "aligned_wav2vec2_bn" and r.json()["low_confidence_lines"] == [2]
    assert client.post(f"/api/tracks/{tid}/lyrics-timing/align", json={"language": "xx"}).status_code == 422


def test_transcribe_route_passes_the_model_choice(client, monkeypatch):
    tid = mk()
    seen = []
    monkeypatch.setattr(aux_models, "transcribe", lambda a, lang=None, device="auto", timeout=900, model="base": seen.append(model) or {"text": "la", "words": [], "degenerate": False})
    client.post(f"/api/tracks/{tid}/transcribe", json={"model": "large-v3"})
    client.post(f"/api/tracks/{tid}/transcribe", json={})
    assert seen == ["large-v3", "base"]


def test_assistant_llm_pack_is_the_apps_own_model_pinned_in_the_hf_cache_layout(monkeypatch, tmp_path):
    from app import assistant
    p = mm.PACKS["assistant_qwen35_2b"]
    assert p["repo"] in assistant.MODELS and p["licence"] == "Apache-2.0" and len(p["revision"]) == 40 and p.get("hf_cache") is True
    w = [e for e in p["files"] if e["path"].endswith(".safetensors")]
    assert len(w) == 1 and len(w[0]["sha256"]) == 64 and w[0]["size"] > 4_000_000_000
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    d = routes_models._pack_dir("assistant_qwen35_2b")
    assert d == tmp_path / "models--Qwen--Qwen3.5-2B" / "snapshots" / p["revision"]   # where assistant.repo_dir()/installed() looks
    assert assistant.repo_dir("Qwen/Qwen3.5-2B") == tmp_path / "models--Qwen--Qwen3.5-2B"
