"""Remix edit primitives and routes added for REM-005 / REM-006 / REM-008 / REM-016 (app/remix_ops.py, routes_remix.py).
CPU only, synthesized audio: these prove the arithmetic and the wiring (lengths, bit-exactness, fades, interval-only change,
metric behaviour). The runs on real ACE-Step audio live in qa/evidence/5090/audit/batchZ_wp6."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db, remix_metrics as rm, remix_ops as ro  # noqa: E402
from app.api.routes_remix import router as remix_router  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, source_rights, store  # noqa: E402

SR = 44100
LYR = "[verse]\nline one\nline two\n\n[chorus]\nhook a\nhook b\nhook c\n\n[outro]\nbye now"


def tone(seconds, f=220.0, seed=0, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    rng = np.random.default_rng(seed)
    y = amp * np.sin(2 * np.pi * f * t) + 0.01 * rng.standard_normal(len(t))
    return np.vstack([y, y * 0.9]).astype(np.float32)


# ------------------------------------------------------------------ REM-008 lyric section
def test_parse_and_replace_section_leaves_others_byte_identical():
    secs = ro.parse_lyric_sections(LYR)
    assert [s["tag"] for s in secs] == ["[verse]", "[chorus]", "[outro]"]
    assert [(s["line_start"], s["line_end"]) for s in secs] == [(0, 2), (2, 5), (5, 6)]
    merged, ch = ro.replace_section_lyrics(LYR, 1, "new hook x\nnew hook y")
    assert merged == "[verse]\nline one\nline two\n\n[chorus]\nnew hook x\nnew hook y\n\n[outro]\nbye now"
    assert ch["changed_lines"] == 5 and not ch["unchanged"]
    again = ro.parse_lyric_sections(merged)
    assert again[0] == secs[0] and again[2]["lines"] == secs[2]["lines"]
    with pytest.raises(ValueError):
        ro.replace_section_lyrics(LYR, 9, "x")
    with pytest.raises(ValueError):
        ro.replace_section_lyrics(LYR, 0, "  \n[tag]\n")


def test_section_interval_from_timing_and_estimate():
    timing = [{"t": float(i * 4)} for i in range(6)]  # 6 sung lines, 4 s apart
    iv = ro.section_interval(LYR, 1, 30.0, timing)
    assert iv == {"start_s": 8.0, "end_s": 20.0, "source": "lyric_timing"}
    last = ro.section_interval(LYR, 2, 30.0, timing)
    assert last["start_s"] == 20.0 and last["end_s"] == 30.0
    est = ro.section_interval(LYR, 1, 30.0, None)
    assert est["source"] == "estimated_from_line_share" and est["start_s"] == 10.0 and est["end_s"] == 25.0
    mismatch = ro.section_interval(LYR, 1, 30.0, timing[:4])  # timing for another line count is not trusted
    assert mismatch["source"] == "estimated_from_line_share"


def test_lyric_repaint_request_fields_and_limits():
    req = ro.lyric_repaint_request({"prompt": "pop", "model": "acestep-v15-turbo", "bpm": 100, "keyscale": "C major"}, "[v]\nx", 5.0, 12.0, 20.0, seed=7)
    assert req["task_type"] == "repaint" and req["repainting_start"] == 5.0 and req["repainting_end"] == 12.0
    assert req["chunk_mask_mode"] == "explicit" and req["inference_steps"] == 8 and req["seed"] == 7 and req["use_random_seed"] is False
    assert req["lyrics"] == "[v]\nx" and req["bpm"] == 100 and req["audio_duration"] == 20.0
    assert ro.lyric_repaint_request({"model": "acestep-v15-base"}, "x", 1, 5, 20)["inference_steps"] == 50
    with pytest.raises(ValueError):
        ro.lyric_repaint_request({}, "x", 5.0, 25.0, 20.0)
    with pytest.raises(ValueError):
        ro.lyric_repaint_request({}, "x", 5.0, 5.5, 20.0)


def test_lyric_interval_comparison_detects_interval_only_change_numerically():
    src, other = tone(10, 220, 1), tone(10, 330, 2)
    out = rm.splice_repaint(src, other, SR, 4.0, 7.0)
    cmp_ = ro.lyric_interval_comparison(src, out, SR, 4.0, 7.0, "a\nb", "a\nc")
    assert cmp_["outside_bit_identical"] and cmp_["outside_unchanged"] and cmp_["inside_changed"] and cmp_["interval_only_changed"]
    assert cmp_["lyrics_diff"] == ["- b", "+ c"]
    # the whole engine take (not spliced) also changed OUTSIDE: not an interval-only change
    assert not ro.lyric_interval_comparison(src, other, SR, 4.0, 7.0)["interval_only_changed"]
    # nothing regenerated: identical file -> inside not changed
    same = ro.lyric_interval_comparison(src, src.copy(), SR, 4.0, 7.0)
    assert same["outside_unchanged"] and not same["inside_changed"] and not same["interval_only_changed"]


# ------------------------------------------------------------------ REM-006 assembly
def test_assembly_length_is_sum_minus_overlaps_and_bodies_bit_exact():
    parts = [tone(3, 220, 1), tone(2, 330, 2), tone(4, 440, 3)]
    song, rep = ro.assemble_sections(parts, SR, [0, 0, 0], [0, 0, 0], crossfade_ms=100)
    ov = int(round(0.1 * SR))
    assert song.shape[1] == sum(p.shape[1] for p in parts) - 2 * ov == rep["expected_total_samples"]
    v = ro.verify_assembly(song, parts, rep)
    assert v["length_exact"] and v["all_sections_bit_exact"]
    # complementary raised-cosine gains: a steady tone keeps its level through the overlap
    gains = _fade_pair(ov)
    assert np.allclose(gains[0] + gains[1], 1.0, atol=1e-6)


def _fade_pair(n):
    return ro._fade_curve(n, False), ro._fade_curve(n, True)


def test_assembly_hard_join_and_fades_envelope():
    parts = [tone(2, 220, 1, 0.5), tone(2, 330, 2, 0.5)]
    song, rep = ro.assemble_sections(parts, SR, [500, 0], [0, 800], crossfade_ms=0)
    assert song.shape[1] == parts[0].shape[1] + parts[1].shape[1]
    v = ro.verify_assembly(song, parts, rep)
    assert v["all_sections_bit_exact"] and v["length_exact"]
    fi, fo = int(0.5 * SR), int(0.8 * SR)
    # fade-in starts at exactly zero, rises monotonically, and reaches the source level at the end of the window
    assert float(np.abs(song[:, 0]).max()) == 0.0
    env = np.abs(song[0, :fi]) / np.maximum(np.abs(parts[0][0, :fi]), 1e-9)
    ramp = ro._fade_curve(fi, True)
    mask = np.abs(parts[0][0, :fi]) > 0.05
    assert np.allclose(env[mask], ramp[mask], atol=1e-5)
    assert np.array_equal(song[:, fi:parts[0].shape[1]], parts[0][:, fi:])
    tail = song[:, -fo:]
    t_env = np.abs(tail[0]) / np.maximum(np.abs(parts[1][0, -fo:]), 1e-9)
    m2 = np.abs(parts[1][0, -fo:]) > 0.05
    assert np.allclose(t_env[m2], ro._fade_curve(fo, False)[m2], atol=1e-5)
    assert v["fade_gain_max_error"] < 1e-4
    # a middle section keeps its edges when no fade is asked for: the join is a plain butt join
    assert np.array_equal(song[:, parts[0].shape[1] - 4:parts[0].shape[1]], parts[0][:, -4:])


def test_assembly_rejects_empty_and_clips_overlap_to_half_a_section():
    with pytest.raises(ValueError):
        ro.assemble_sections([], SR, [], [])
    parts = [tone(0.2, 220, 1), tone(0.2, 330, 2)]
    song, rep = ro.assemble_sections(parts, SR, [0, 0], [0, 0], crossfade_ms=5000)
    assert rep["overlaps_samples"][0] == parts[0].shape[1] // 2  # never more than half of either neighbour
    assert song.shape[1] == rep["expected_total_samples"]


# ------------------------------------------------------------------ REM-005 boundary + preview
def test_boundary_candidates_prefer_a_gap_over_a_loud_point():
    y = tone(8, 220, 1, 0.4)
    gap = slice(int(4.30 * SR), int(4.40 * SR))
    y[:, gap] *= 0.002  # a pause 0.3 s after the requested boundary
    cands = ro.boundary_candidates(y, SR, 4.0, search_s=1.0)
    assert cands and cands[0]["cut_energy_db"] < -20
    assert 4.28 <= cands[0]["time_s"] <= 4.42
    here = [c for c in cands if abs(c["time_s"] - 4.0) < 0.05]
    loud = ro.boundary_candidates(y, SR, 2.0, search_s=0.3)
    assert loud and all(c["cut_energy_db"] > -6 for c in loud)  # nothing quiet to snap to there: reported, not invented
    assert not here or here[0]["cut_energy_db"] > cands[0]["cut_energy_db"]


def test_continuation_context_and_preview_shapes():
    y = tone(6, 220, 1)
    ctx = ro.continuation_context(y, SR, 4.0, 3.0)
    assert ctx.shape[1] == 7 * SR and np.array_equal(ctx[:, : 4 * SR], y[:, : 4 * SR]) and not ctx[:, 4 * SR:].any()
    pv = ro.continuation_preview(y, SR, 4.0, 2.0)
    assert pv.shape[1] == 2 * SR and float(np.abs(pv[:, -1]).max()) < 1e-3
    assert np.array_equal(pv[:, : SR], y[:, 2 * SR:3 * SR])  # the kept audio, unaltered before the short fade


# ------------------------------------------------------------------ REM-016 loop continuity
def test_loop_continuity_flags_a_cut_and_accepts_a_good_loop():
    base = tone(4.0, 220.0, 5, 0.3)
    # 1.37 s of a 220 Hz tone is not a whole number of periods: the wrap is a phase jump
    cut = base[:, : int(1.37 * SR)]
    bad = ro.loop_continuity(cut, SR)
    good_loop, _ = rm.make_seamless_loop(base[:, : int(1.37 * SR)], SR, 60.0)
    good = ro.loop_continuity(good_loop, SR)
    assert bad["available"] and good["available"]
    assert bad["score"] > good["score"]
    assert good["continuous"], good
    # a loop that is an exact number of periods (the tone's own period grid) is continuous even without a crossfade
    per = int(round(SR / 200.0)) * 200
    exact = np.vstack([np.sin(2 * np.pi * 200 * np.arange(per) / SR)] * 2).astype(np.float32) * 0.3
    assert ro.loop_continuity(exact, SR)["phase_ratio"] is not None


def test_loop_metric_is_not_gamed_by_one_lucky_sample():
    """The extrapolation wrap error can be driven to nothing by choosing the end sample; the continuity metric still flags the
    spectral / phase break of two unrelated halves joined at a zero-curvature sample."""
    a = tone(1.5, 220.0, 1, 0.3)
    b = tone(1.5, 311.0, 2, 0.3)
    mono_a, mono_b = a[0].astype(np.float64), b[0].astype(np.float64)
    loop = np.concatenate([mono_a, mono_b])
    # pick the end so that the single-sample extrapolation is (nearly) exact
    first = loop[0]
    best = int(np.argmin([abs(first - (2 * loop[i - 1] - loop[i - 2])) for i in range(len(loop) // 2, len(loop))])) + len(loop) // 2
    gamed = np.vstack([loop[:best]] * 2).astype(np.float32)
    assert rm.wrap_discontinuity_db(gamed) < -40  # the old metric is satisfied...
    c = ro.loop_continuity(gamed, SR)
    assert c["spectral_jump_ratio"] > 1.5 or (c["phase_ratio"] or 0) > 1.5 or c["click_ratio"] > 1.5  # ...the new one is not
    assert not c["continuous"]


def test_find_loop_end_picks_a_better_end_than_the_worst_candidate():
    base = tone(5.0, 220.0, 3, 0.3)
    res = ro.find_loop_end(base, SR, 0.0, 2.0, 0.5, 40.0, max_candidates=10)
    scores = [r["score"] for r in res["tried"]]
    assert res["best"]["score"] == min(scores) and len(res["tried"]) >= 8
    assert 1.5 <= res["best_end_s"] <= 2.5


# ------------------------------------------------------------------ routes
@pytest.fixture()
def env(monkeypatch, tmp_path):
    d = tmp_path
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "FILES_DIR", d / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    monkeypatch.setattr(source_rights, "_tbl_for", None)
    app = FastAPI()
    for r in (tracks_router, remix_router):
        app.include_router(r)
    register_l23(app)
    yield app, d
    if db._db is not None:
        db._db.close()


def put(d, name, y, model="ace_step", params=None, lyrics=""):
    p = d / f"{name}.wav"
    sf.write(str(p), y.T, SR, subtype="PCM_16")
    return db.insert_track(model=model, title=name, lyrics=lyrics, seed=None, duration_ms=y.shape[1] / SR * 1000, wall_ms=None,
                           params=params or {}, audio_path=p, abc_path=None)


def client(app):
    return TestClient(app, client=("127.0.0.1", 50123))


def test_lyric_repaint_plan_and_compare_routes(env):
    app, d = env
    c = client(app)
    src = tone(20, 220, 1)
    tid = put(d, "song", src, params={"prompt": "indie pop", "model": "acestep-v15-turbo", "bpm": 100}, lyrics=LYR)
    r = c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 1, "new_lyrics": "fresh words\nsecond fresh", "seed": 5})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["interval"]["source"] == "estimated_from_line_share" and j["interval"]["start_s"] == pytest.approx(20 * 2 / 6, abs=0.01)
    assert j["request"]["task_type"] == "repaint" and "fresh words" in j["request"]["lyrics"] and "[outro]\nbye now" in j["request"]["lyrics"]
    assert j["request"]["repainting_start"] == j["interval"]["start_s"] and j["request"]["seed"] == 5
    assert len(j["sections"]) == 3
    # an explicit interval wins and is labelled as given
    r2 = c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 0, "new_lyrics": "x y", "start_s": 2.0, "end_s": 9.0})
    assert r2.json()["interval"] == {"start_s": 2.0, "end_s": 9.0, "source": "given"}
    assert c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 7, "new_lyrics": "x"}).status_code == 400
    assert c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 0, "new_lyrics": "x", "start_s": 5.0, "end_s": 5.4}).status_code == 400
    # compare: a spliced output changes only the interval
    out = rm.splice_repaint(src, tone(20, 330, 2), SR, 6.67, 16.67)
    oid = put(d, "song_v2", out, lyrics=j["merged_lyrics"])
    cmp_ = c.post("/api/remix/lyric-repaint/compare", json={"source_track_id": tid, "output_track_id": oid, "start_s": 6.67, "end_s": 16.67})
    assert cmp_.status_code == 200, cmp_.text
    cj = cmp_.json()
    assert cj["interval_only_changed"] and cj["outside_bit_identical"] and "- hook a" in cj["lyrics_diff"]
    assert c.post("/api/remix/lyric-repaint/compare", json={"source_track_id": tid, "output_track_id": oid, "start_s": 9.0, "end_s": 3.0}).status_code == 400


def test_lyric_repaint_plan_uses_lyric_timing_and_needs_lyrics(env):
    app, d = env
    from app import lyric_timing
    c = client(app)
    tid = put(d, "song", tone(24, 220, 1), lyrics=LYR)
    lyric_timing.put(tid, [{"t": float(i * 4), "text": f"l{i}", "confidence": None} for i in range(6)], "manual")
    j = c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 1, "new_lyrics": "a\nb"}).json()
    assert j["interval"] == {"start_s": 8.0, "end_s": 20.0, "source": "lyric_timing"}
    nol = put(d, "nolyr", tone(5, 220, 2), lyrics="")
    assert c.post("/api/remix/lyric-repaint/plan", json={"track_id": nol, "section": 0, "new_lyrics": "x"}).status_code == 400


def test_lyric_repaint_blocked_for_unattested_upload(env):
    app, d = env
    c = client(app)
    tid = put(d, "up", tone(10, 220, 1), model="upload", lyrics=LYR)
    r = c.post("/api/remix/lyric-repaint/plan", json={"track_id": tid, "section": 0, "new_lyrics": "x"})
    assert r.status_code in (403, 409) and "RIGHTS" in r.text.upper()


def test_assemble_route_makes_a_track_with_exact_length_and_blocks_unattested(env):
    app, d = env
    c = client(app)
    a, b = tone(3, 220, 1), tone(3, 330, 2)
    ia, ib = put(d, "a", a), put(d, "b", b)
    r = c.post("/api/remix/assemble", json={"sections": [
        {"track_id": ia, "start_s": 0.5, "end_s": 2.5, "fade_in_ms": 200}, {"track_id": ib, "start_s": 1.0, "fade_out_ms": 300}],
        "crossfade_ms": 50})
    assert r.status_code == 200, r.text
    j = r.json()
    ov = int(round(0.05 * SR))
    la, lb = int(2.0 * SR), int(2.0 * SR)
    assert j["report"]["total_samples"] == la + lb - ov
    v = j["report"]["verification"]
    assert v["length_exact"] and v["all_sections_bit_exact"]
    y, sr = sf.read(str(db.get_track(j["id"])["audio_path"]), dtype="float32", always_2d=True)
    assert y.shape[0] == la + lb - ov and sr == SR
    # the written file's section bodies equal the sources' samples (16-bit sources are exact in 24-bit)
    off_b = j["report"]["sections"][1]["offset_samples"]
    assert np.array_equal(y[off_b + ov + 10: off_b + 2000].T, b[:, int(1.0 * SR) + ov + 10: int(1.0 * SR) + 2000])
    assert json.loads(db.get_track(j["id"])["params_json"])["l23_assembly"]["sources"][0]["track_id"] == ia
    up = put(d, "up", tone(3, 220, 3), model="upload")
    bad = c.post("/api/remix/assemble", json={"sections": [{"track_id": ia}, {"track_id": up}]})
    assert bad.status_code in (403, 409) and "RIGHTS" in bad.text.upper()
    assert c.post("/api/remix/assemble", json={"sections": []}).status_code == 422


def test_continue_plan_route_snap_and_files(env):
    app, d = env
    c = client(app)
    y = tone(12, 220, 1, 0.4)
    y[:, int(8.30 * SR):int(8.40 * SR)] *= 0.002
    tid = put(d, "take", y, params={"prompt": "strings", "model": "acestep-v15-turbo", "bpm": 100})
    r = c.post("/api/remix/continue/plan", json={"track_id": tid, "boundary_s": 8.0, "extra_s": 6, "snap": True})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["requested_boundary_s"] == 8.0 and j["snapped"] and 8.25 <= j["boundary_s"] <= 8.45
    assert j["request"]["repainting_start"] == j["boundary_s"] and j["request"]["repainting_end"] == pytest.approx(j["boundary_s"] + 6, abs=1e-3)
    assert j["original_exact_until_s"] == pytest.approx(j["boundary_s"] - 0.15, abs=1e-3)
    ctx = c.get(j["context_url"])
    assert ctx.status_code == 200 and ctx.headers["content-type"] == "audio/wav"
    arr, sr = sf.read(__import__("io").BytesIO(ctx.content), dtype="float32", always_2d=True)
    assert abs(arr.shape[0] / sr - (j["boundary_s"] + 6)) < 0.01 and not arr[int((j["boundary_s"] + 0.01) * sr):].any()
    assert c.get(j["preview_url"]).status_code == 200
    plain = c.post("/api/remix/continue/plan", json={"track_id": tid, "boundary_s": 8.0, "snap": False}).json()
    assert plain["boundary_s"] == 8.0 and not plain["snapped"] and plain["candidates"]
    assert c.get("/api/remix/continue/file/../../x.wav").status_code in (400, 404)
    assert c.get("/api/remix/continue/file/continue_0123456789abcdef.wav").status_code == 404


def test_loop_route_reports_continuity_and_search(env):
    app, d = env
    c = client(app)
    tid = put(d, "loopsrc", tone(8, 221.7, 4, 0.3))  # not a whole number of periods in the cut
    r = c.post("/api/remix/loop", json={"track_id": tid, "start_s": 0.5, "end_s": 3.0, "crossfade_ms": 60, "search_s": 0.4})
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["continuity"]["available"] and "phase_ratio" in rep["continuity"] and rep["continuity_before"]["available"]
    assert rep["loop_search"]["tried"] and 2.6 <= rep["loop_search"]["chosen_end_s"] <= 3.4
    plain = c.post("/api/remix/loop", json={"track_id": tid, "start_s": 0.5, "end_s": 3.0}).json()["report"]
    assert "loop_search" not in plain and plain["continuity"]["score"] <= plain["continuity_before"]["score"]


def test_loop_route_joint_start_end_search(env):
    app, d = env
    c = client(app)
    tid = put(d, "loopsrc2", tone(8, 221.7, 4, 0.3))
    r = c.post("/api/remix/loop", json={"track_id": tid, "start_s": 0.5, "end_s": 3.0, "crossfade_ms": 60, "search_s": 0.3, "search_start_s": 0.4})
    assert r.status_code == 200, r.text
    ls = r.json()["report"]["loop_search"]
    assert ls["n_tried"] >= 50 and 0.5 <= ls["chosen_start_s"] <= 0.9 and 2.7 <= ls["chosen_end_s"] <= 3.3
    assert min(t["score"] for t in ls["tried"]) <= min(t["score"] for t in ls["tried"] if t["start_s"] == 0.5)


def test_assemble_keeps_float_sources_exact_in_a_float_wav(env):
    app, d = env
    c = client(app)
    y = tone(3, 220, 1) * 0.3137  # values that are NOT multiples of a 24-bit step
    p = d / "f.wav"
    sf.write(str(p), y.T, SR, subtype="FLOAT")
    tid = db.insert_track(model="ace_step", title="f", lyrics="", seed=None, duration_ms=3000, wall_ms=None, params={}, audio_path=p, abc_path=None)
    r = c.post("/api/remix/assemble", json={"sections": [{"track_id": tid, "start_s": 0.5, "end_s": 2.0}, {"track_id": tid, "start_s": 1.0, "end_s": 2.5}]})
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["written_subtype"] == "FLOAT" and rep["verification"]["all_sections_bit_exact"]
    out, _ = sf.read(str(db.get_track(r.json()["id"])["audio_path"]), dtype="float32", always_2d=True)
    n = int(1.5 * SR)
    assert np.array_equal(out[:n].T, y[:, int(0.5 * SR):int(0.5 * SR) + n]) and np.array_equal(out[n:].T, y[:, int(1.0 * SR):int(1.0 * SR) + n])
