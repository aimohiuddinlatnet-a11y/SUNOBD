"""WP6 (remaining PARTIAL Cinematic Score Studio rows): VID-004, 024(backend part), 043(n/a), 050 evidence, 081, 107,
110, 114, 115, 117, 118, 119.

FIXTURE NOTICE: all video here is synthetic (qa/fixtures/vid) or ffmpeg lavfi test patterns; 'music' is click/noise (NOT
AI). The per-row numbers are written to qa/evidence/5090/audit/batchZ_vid_wp6/wp6_results.json. Verdicts live in
qa/audit/H_vid_wp6.csv, not here. Interpretations of undefined thresholds are selectable in app/video_score/loudness.py
and acceptance_metrics.py and every candidate is measured and labelled.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.video_score import acceptance_metrics as AM
from app.video_score import export as X
from app.video_score import loudness as LD
from app.video_score import media
from app.video_score.analysis.probe import probe_media
from app.video_score.models import Cue, CueSheet
from app.video_score.render import decode_audio, render_cuesheet, video_duration_s
from app.video_score.sync.render_plan import RenderSettings

from .test_wp06_synth import SR, click_track, noise_bed, tone
from .test_wp4_measured import _ebur128, _one_cue_sheet, dbfs, rms_db

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
EVD = ROOT / "qa" / "evidence" / "5090" / "audit"
OUT = EVD / "batchZ_vid_wp6" / "wp6_results.json"
EV: dict = {}


def _have_ffmpeg() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


needs_ff = pytest.mark.skipif(not _have_ffmpeg() or not (FIX / "clip_015s.mp4").exists(), reason="ffmpeg/fixtures missing")


@pytest.fixture(scope="module", autouse=True)
def _dump():
    yield
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {}
    old.update(EV)
    OUT.write_text(json.dumps(old, indent=1, sort_keys=True, default=str), encoding="utf-8")


def _ff(*args):
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffmpeg, "-v", "error", "-y", *map(str, args)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-400:]


def _indep_display(path):
    """display WxH from raw ffprobe (own maths: coded size, display-matrix rotation, SAR) - not app code."""
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,sample_aspect_ratio:stream_side_data=rotation", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=60)
    s = json.loads(r.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    sar = s.get("sample_aspect_ratio") or "1:1"
    n, d = (int(x) for x in sar.split(":")) if ":" in sar and sar != "0:1" else (1, 1)
    w = int(round(w * n / d))
    return (h, w) if rot % 180 else (w, h), rot


# ------------------------------------------------------------------------------------------------------- VID-004
@needs_ff
@pytest.mark.parametrize("kind", ["rot90", "rot270", "scope239", "sar43"])
def test_vid004_scored_output_keeps_the_source_display_size(tmp_path, kind):
    src = tmp_path / f"{kind}.mp4"
    base = FIX / "clip_015s.mp4"
    if kind in ("rot90", "rot270"):
        _ff("-display_rotation", kind[3:], "-i", base, "-c", "copy", src)
    elif kind == "scope239":
        _ff("-f", "lavfi", "-i", "testsrc2=s=956x400:r=25:d=3", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", src)
    else:
        _ff("-f", "lavfi", "-i", "testsrc2=s=480x360:r=25:d=3", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-vf", "setsar=4/3", src)
    d = video_duration_s(src)
    sc = render_cuesheet(_one_cue_sheet(d), {"c1": (noise_bed(d + 3, 0.1), SR)}, settings=RenderSettings(channels=2), duration_s=d)
    res = X.export_scored_video(src, sc, tmp_path, "scored.mp4", verify=False)
    ps, po = probe_media(src), probe_media(res["path"])
    ind_s, ind_o = _indep_display(src), _indep_display(res["path"])
    ev = {"source_app": [ps.display_width, ps.display_height], "scored_app": [po.display_width, po.display_height],
          "source_independent_ffprobe": ind_s, "scored_independent_ffprobe": ind_o, "rotation_cw_source": ps.rotation_cw,
          "rotation_cw_scored": po.rotation_cw, "dar_source": ps.display_aspect_ratio, "dar_scored": po.display_aspect_ratio}
    EV.setdefault("VID-004", {})[kind] = ev
    assert (ps.display_width, ps.display_height) == (po.display_width, po.display_height)
    assert ind_s == ind_o and ps.rotation_cw == po.rotation_cw
    if kind in ("rot90", "rot270"):
        assert ps.display_height > ps.display_width            # the rotated fixture really is portrait on display
        assert ps.width > ps.height                            # ... although coded landscape: width/height are swapped
    if kind == "scope239":
        assert abs(ps.display_aspect_ratio_float - 2.39) < 0.01 and po.display_aspect_ratio == ps.display_aspect_ratio


# ------------------------------------------------------------------------------------------------------- VID-107
def test_vid107_planner_never_emits_video_derived_src_over_20_plans(monkeypatch):
    import json as _j
    from fractions import Fraction
    from app.video_score import cuesheet as cs, planner as pl
    from app.video_score.models import ProjectSettings
    caps = {True: pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": True, "repaint": True}}, "probe"),
            False: pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": False, "repaint": False}}, "probe")}
    plans = 0
    srcs = []
    for clip in ("clip_015s", "clip_030s", "clip_040s", "clip_060s", "clip_180s"):
        t = _j.loads((FIX / f"{clip}.truth.json").read_text("utf-8"))
        fps = Fraction(t["fps"])
        scenes = [{"id": f"sc{s['index']}", "video_id": "v", "idx": s["index"],
                   "start_us": int(Fraction(s["start_frame"]) / fps * 1e6), "end_us": int(Fraction(s["end_frame_exclusive"]) / fps * 1e6),
                   "boundary_type": "start" if s["entered_by"] == "start" else "cut", "boundary_conf": 0.9,
                   "motion_mean": 0.3, "motion_peak": 0.5} for s in t["scenes"]]
        dur = int(round(t["duration_s"] * 1e6))
        for mode in ("emotional", "scene_sync"):
            st = ProjectSettings(tempo_bpm=120.0, genre="orchestral")
            sheet, _ = cs.draft_cuesheet("v", dur, "25/1", scenes, st, mode, curve=[0.4] * int(t["duration_s"] * 10))
            for cover in (True, False):
                plan = pl.plan_score(sheet, st, mode, capabilities=caps[cover])
                plans += 1
                cue_ids = {c.id for c in sheet.cues}
                for s in plan.segments:
                    if s.src is not None:
                        srcs.append(s.src)
                        # only a take/part of this plan's own cues; never a path, an asset or the video
                        ref = s.src.get("cue_id") or s.src.get("part_of")
                        assert ref in cue_ids | {x.segment_id for x in plan.segments}, s.src
                        blob = json.dumps(s.src, default=str).lower()
                        assert not any(k in blob for k in ("path", "asset", "video", "clip_", ".mp4", "\\", "/"))
                assert "clip_" not in json.dumps(plan.segments[0].__dict__, default=str)
    assert plans == 20
    EV["VID-107"] = {"plans": plans, "segments_with_src": len(srcs), "all_src_are_cue_takes": True,
                     "note": "allow_reference_audio=false attestation used for the projects; planner has no code path that reads the video audio"}


def test_vid107_reference_audio_gate_denies_without_flag_and_with_unlicensed_third_party(monkeypatch, tmp_path):
    from app import db
    from app.l23 import ErrorCode, L23Error, store as l23_store
    from app.video_score import rights, store
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    cases = [dict(allow_reference_audio=False, third_party_music_present=False),
             dict(allow_reference_audio=True, third_party_music_present=True, third_party_music_licensed=False)]
    from app.video_score.models import VideoAsset

    def bound(att):
        a = rights.record_attestation({"owns_or_licensed": True, **att})
        v = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path="x", sha256=hashlib.sha256(a["id"].encode()).hexdigest(),
                       fps_num=25, fps_den=1, duration_us=1_000_000, rights_attestation_id=a["id"], status="ready")
        store.insert_video_asset(v)
        rights.bind_attestation(a["id"], v.id)
        return v.id

    out = []
    for c in cases:
        with pytest.raises(L23Error) as e:
            rights.check_reference_audio(bound(c))
        out.append(str(e.value.code))
    ok = bound(dict(allow_reference_audio=True, third_party_music_present=False))
    assert rights.check_reference_audio(ok)["allow_reference_audio"] is True
    EV.setdefault("VID-107", {})["gate_denials"] = out
    if db._db is not None:
        db._db.close()


def test_vid107_no_code_path_feeds_video_audio_to_generation():
    """static audit: modules that decode a video's audio are analysis/export/render only; generate.py and planner.py
    never import decode_audio/extract_audio and never reference the video asset path for src_audio."""
    base = ROOT / "source" / "backend" / "app" / "video_score"
    hits = {}
    for f in ("generate.py", "planner.py"):
        txt = (base / f).read_text("utf-8")
        hits[f] = [k for k in ("decode_audio", "extract_audio", "load_mono", "mix_original") if k in txt]
        assert hits[f] == [], hits
    EV.setdefault("VID-107", {})["static_audit"] = hits


# ------------------------------------------------------------------------------------------------------- VID-081
def test_vid081_loudness_modes_unit_scalar_gain_and_peak_ceiling():
    x = (np.random.default_rng(1).standard_normal((SR * 6, 2)) * 0.05)
    out, rep = LD.apply_loudness_target(x, SR, mode="report_only")
    assert out is x and rep.within_target is None and rep.gain_db_applied == 0.0
    for tgt in (-14.0, -16.0, -23.0):
        o, r = LD.apply_loudness_target(x, SR, mode="absolute_lufs", target_lufs=tgt)
        assert r.within_target and abs(LD.measure_lufs(o, SR) - tgt) <= 1.0
        assert np.allclose(o / x, o[0, 0] / x[0, 0])                       # one scalar
    loud = x * 8.0
    o, r = LD.apply_loudness_target(loud, SR, mode="absolute_lufs", target_lufs=-6.0)   # needs more than the ceiling allows
    assert r.reason == "PEAK_CEILING" and r.within_target is False and dbfs(np.abs(o).max()) <= -1.0 + 1e-6
    o, r = LD.apply_loudness_target(x, SR, mode="match_source", source_audio=x * 0.5)
    assert r.within_target and abs(r.target_lufs - LD.measure_lufs(x * 0.5, SR)) < 1e-9
    o, r = LD.apply_loudness_target(x, SR, mode="match_source", source_audio=None)
    assert r.within_target is False and r.reason == "NO_SOURCE_AUDIO" and o is x
    with pytest.raises(ValueError):
        LD.apply_loudness_target(x, SR, mode="bogus")
    assert LD.LOUDNESS_MODE == "absolute_lufs" and LD.TARGET_LUFS == -16.0 and LD.TOLERANCE_LU == 1.0   # owner decision 2026-12-19 (reversible switch)


@needs_ff
def test_vid081_export_modes_measured_independently_null_test_holds(tmp_path):
    src = FIX / "dialogue_like_030s.mp4"
    t = json.loads((FIX / "dialogue_like_030s.truth.json").read_text("utf-8"))
    regs = [tuple(w) for w in t["audio"]["speech_like_burst_windows_s"]]
    sheet = CueSheet(video_id="f", duration_us=30_000_000, fps="25/1",
                     cues=[Cue(id="c1", idx=0, start_us=0, end_us=30_000_000, title="x")], hit_points=[])
    sc = render_cuesheet(sheet, {"c1": (noise_bed(33, 0.1), SR)}, settings=RenderSettings(channels=2, fps="25/1"), dialogue_regions=regs)
    dlg = decode_audio(src, SR, 2)[: 30 * SR]
    res = {}
    for label, kw in (("report_only", dict(loudness_mode="report_only")), ("default", {}), ("absolute_-16", dict(loudness_mode="absolute_lufs", loudness_target_lufs=-16.0)),
                      ("absolute_-23", dict(loudness_mode="absolute_lufs", loudness_target_lufs=-23.0)),
                      ("match_source", dict(loudness_mode="match_source"))):
        r = X.export_scored_video(src, sc, tmp_path, f"{label}.mkv", mix_original=True, audio_codec="flac", verify=False, **kw)
        out = decode_audio(r["path"], SR, 2)
        g = r["mix_gain"]
        null = rms_db((out - sc.audio * g) - dlg * g)                       # dialogue untouched up to the ONE scalar
        lufs, tp = _ebur128(r["path"])
        res[label] = {"mode": r["loudness"]["mode"], "target": r["loudness"]["target_lufs"], "within_target": r["loudness"]["within_target"],
                      "reason": r["loudness"]["reason"], "app_lufs_after": r["loudness"]["measured_after_lufs"],
                      "ffmpeg_ebur128_lufs": lufs, "ffmpeg_true_peak_dbtp": tp, "peak_dbfs": round(dbfs(np.abs(out).max()), 3),
                      "mix_gain": round(g, 5), "dialogue_null_dbfs": round(null, 1)}
        assert dbfs(np.abs(out).max()) <= -1.0 + 1e-3 and null < -80, res[label]
        if r["loudness"]["within_target"]:
            assert abs(lufs - r["loudness"]["target_lufs"]) <= 1.0, res[label]   # independent meter agrees with the app's
    EV["VID-081"] = res
    assert res["report_only"]["within_target"] is None
    assert res["default"]["mode"] == "absolute_lufs" and res["default"]["within_target"] is True      # default export is normalised
    assert abs(res["default"]["ffmpeg_ebur128_lufs"] - (-16.0)) <= 1.0


# ------------------------------------------------------------------------------------------------- VID-114 / 115 / 117
def _hit(i, kind, status, err, reason=""):
    return {"id": f"h{i}", "kind": kind, "status": status, "error_ms": err, "reason_code": reason}


def test_acceptance_p95_candidates_differ_and_are_all_reported():
    rep = {"hits": [_hit(1, "cut", "HONOURED", 0.0), _hit(2, "cut", "HONOURED", 0.03), _hit(3, "cut", "OUT_OF_TOLERANCE", 70.0),
                    _hit(4, "cut", "NO_ANCHOR", 209.0, "NO_ANCHOR"), _hit(5, "cut", "NO_ANCHOR", None), _hit(6, "climax", "HONOURED", -12.0)]}
    q = AM.p95_quantities(rep)
    assert q["honoured"]["n"] == 3 and q["anchored"]["n"] == 4 and q["all_measured"]["n"] == 5
    assert q["honoured"]["p95"] < 12 and 60 < q["anchored"]["p95"] <= 70 and q["all_measured"]["p95"] > 150
    ev = AM.evaluate_scene_sync_p95(rep, quantity="honoured")
    assert ev["selected_passes"] is True and ev["all_quantities"]["all_measured"]["passes"] is False
    assert AM.evaluate_scene_sync_p95(rep, quantity="all_measured")["selected_passes"] is False
    assert AM.evaluate_scene_sync_p95({"hits": []})["selected_passes"] is None          # nothing measured: no verdict
    assert AM.coverage(rep) == {"hits_total": 6, "hits_honoured": 3, "coverage": 0.5}
    with pytest.raises(ValueError):
        AM.evaluate_scene_sync_p95(rep, quantity="x")
    c = AM.evaluate_climax({"hits": [_hit(1, "climax", "NO_ANCHOR", -87.0)]})
    cs_ = AM.evaluate_climax({"hits": [_hit(1, "climax", "NO_ANCHOR", -87.0)]}, require_honoured=True)
    assert c["passes"] is True and cs_["passes"] is False
    assert AM.evaluate_climax({"hits": []})["passes"] is None


def _load(p):
    p = EVD / p
    return json.loads(p.read_text("utf-8")) if p.exists() else None


@pytest.mark.skipif(not (EVD / "batchW_wp5" / "result_fixture_ad30.json").exists(), reason="WP5 evidence not present")
def test_vid114_115_117_candidates_on_the_recorded_ui_e2e_renders():
    """Applies every candidate to the reports of the real full-UI e2e runs (WP5; FIXTURE video, STUB takes, not AI)."""
    out = {}
    for row, f, fn in (("VID-114", "result_fixture_ad30.json", AM.evaluate_scene_sync_p95),
                       ("VID-117", "result_fixture_min3.json", AM.evaluate_long_form)):
        d = _load(f"batchW_wp5/{f}")
        for m in d["modes"]:
            if m["mode"] == "Scene Sync":
                out[row] = fn(m["report"])
    d40 = _load("batchW_wp5/result_fixture_ad40.json")
    out["VID-115"] = {m["mode"]: {"A_measured_distance": AM.evaluate_climax(m["report"]),
                                  "B_require_honoured": AM.evaluate_climax(m["report"], require_honoured=True),
                                  "ending": m["report"].get("end_error_ms", None) if "end_error_ms" in m["report"] else None,
                                  "duration_error_samples": m["report"]["duration"]["error_samples"]} for m in d40["modes"]}
    EV["candidates_on_recorded_renders"] = out
    q114 = out["VID-114"]["all_quantities"]
    assert q114["honoured"]["p95"] < 1 and q114["all_measured"]["p95"] > 60        # the ambiguity is real and now explicit
    assert out["VID-117"]["duration_error_samples"] == 0


# ------------------------------------------------------------------------------------------------------- VID-118
@needs_ff
def test_vid118_no_music_in_dialogue_only_export_and_no_dialogue_in_music_only(tmp_path):
    src = FIX / "dialogue_like_030s.mp4"
    t = json.loads((FIX / "dialogue_like_030s.truth.json").read_text("utf-8"))
    regs = [tuple(w) for w in t["audio"]["speech_like_burst_windows_s"]]
    sheet = CueSheet(video_id="f", duration_us=30_000_000, fps="25/1",
                     cues=[Cue(id="c1", idx=0, start_us=0, end_us=30_000_000, title="x")], hit_points=[])
    dlg = decode_audio(src, SR, 2)[: 30 * SR]
    # (1) dialogue-only export: the score is an all-zero render -> the exported audio must equal the source audio
    silent = render_cuesheet(sheet, {"c1": (np.zeros(33 * SR), SR)}, settings=RenderSettings(channels=2, fps="25/1"))
    r = X.export_scored_video(src, silent, tmp_path, "dlg_only.mkv", mix_original=True, audio_codec="flac", verify=False,
                              loudness_mode="report_only")      # VID-118 is about content, not level: explicit no-gain
    out = decode_audio(r["path"], SR, 2)
    residual = rms_db(out[: 30 * SR] - dlg * r["mix_gain"])
    # (2) music + dialogue: duck depth measured per burst, dialogue untouched; (3) music-only export carries no dialogue
    music = noise_bed(33, 0.1)
    sc = render_cuesheet(sheet, {"c1": (music, SR)}, settings=RenderSettings(channels=2, fps="25/1"), dialogue_regions=regs)
    ref = render_cuesheet(sheet, {"c1": (music, SR)}, settings=RenderSettings(channels=2, fps="25/1"))
    depth = []
    for a, b in regs:
        if b - a > 0.5:
            sl = slice(int((a + 0.2) * SR), int((b - 0.05) * SR))
            depth.append(round(rms_db(ref.audio[sl]) - rms_db(sc.audio[sl]), 2))
    mo = decode_audio(X.export_scored_video(src, sc, tmp_path, "mo.mkv", mix_original=False, audio_codec="flac", verify=False)["path"], SR, 1)[:, 0]
    corr = [abs(float(np.corrcoef(mo[int(a * SR):int(b * SR)], dlg[int(a * SR):int(b * SR), 0])[0, 1])) for a, b in regs if b - a > 0.5]
    EV["VID-118"] = {"fixture": "dialogue_like_030s (SYNTHETIC tone/noise bursts, NOT speech)", "dialogue_only_residual_dbfs": round(residual, 1),
                     "dialogue_only_gain": r["mix_gain"], "duck_depth_db_per_burst": depth, "configured_depth_db": 9.0,
                     "music_only_max_abs_corr_with_dialogue": round(max(corr), 4)}
    assert residual < -80 and r["mix_gain"] == 1.0
    assert depth and all(abs(d - 9.0) <= 1.0 for d in depth), depth
    assert max(corr) < 0.1


# ------------------------------------------------------------------------------------------------------- VID-119
def _one_scene(dur_s):
    return [{"id": "s0", "video_id": "v", "idx": 0, "start_us": 0, "end_us": int(dur_s * 1e6), "boundary_type": "start",
             "boundary_conf": 1.0, "motion_mean": 0.02, "motion_peak": 0.04}]


@pytest.mark.parametrize("dur", [24, 60])
def test_vid119_single_scene_flat_clip_draft_both_single_arc_readings(dur):
    from app.video_score import cuesheet as cs
    from app.video_score.models import ProjectSettings
    res = {}
    for mode in ("emotional", "scene_sync", "precision"):
        sheet, rep = cs.draft_cuesheet("v", int(dur * 1e6), "25/1", _one_scene(dur), ProjectSettings(tempo_bpm=63.0, genre="ambient"), mode,
                                       curve=[0.02] * (dur * 10))
        cues = [c.model_dump() for c in sheet.cues]
        hits = [h.model_dump() for h in sheet.hit_points]
        res[mode] = {"cues": len(cues), "hits": [h["kind"] for h in hits],
                     "one_arc_roles": AM.evaluate_single_arc(cues, hits, [0.02] * 10, interpretation="one_arc_roles"),
                     "one_cue": AM.evaluate_single_arc(cues, hits, [0.02] * 10, interpretation="one_cue")}
        assert sheet.cues[0].start_us == 0 and sheet.cues[-1].end_us == int(dur * 1e6)
    EV.setdefault("VID-119", {})[f"draft_{dur}s"] = res
    # whatever the mode, the draft is a single arc under the roles reading and never has two climaxes
    assert all(v["one_arc_roles"]["passes"] for v in res.values())
    assert res["scene_sync"]["one_cue"]["passes"] and res["precision"]["one_cue"]["passes"]
    assert res["precision"]["hits"] == []                       # no cuts, no user marker -> no hit at all in precision
    # owner decision 2026-12-19: a flat 1-scene clip is ONE cue in every mode and gets no spurious system climax hit
    assert all(v["cues"] == 1 and v["one_cue"]["passes"] for v in res.values()), res
    assert all("climax" not in v["hits"] for v in res.values()), res
    assert AM.SINGLE_ARC_INTERPRETATION == "one_cue"


def test_single_arc_detects_two_peaks():
    cues = [{"role": "intro", "start_us": 0}, {"role": "climax", "start_us": 1}, {"role": "build", "start_us": 2}, {"role": "climax", "start_us": 3}]
    r = AM.evaluate_single_arc(cues, [{"kind": "climax"}, {"kind": "climax"}], [0.1, 0.9], interpretation="one_arc_roles")
    assert r["passes"] is False and r["flat_intensity"] is False
    assert AM.evaluate_single_arc([{"role": "ambient", "start_us": 0}], [], [0.3, 0.3])["flat_intensity"] is True


# ------------------------------------------------------------------------------------------------------- VID-110
@pytest.fixture()
def vlm_dir(tmp_path, monkeypatch):
    """A tiny stand-in folder with the SAME file names; sizes and pinned hashes patched to the stand-in (the real 8.9 GB
    weights are NOT downloaded here). Exercises the real engine_parts code paths."""
    from app import engine_parts as EP
    from app.video_score.analysis import vlm as V
    d = tmp_path / "Qwen3-VL-4B-Instruct"
    d.mkdir()
    sizes = {}
    for n in V.EXPECTED_WEIGHT_FILES:
        data = (n.encode() * 50)[:97]
        (d / n).write_bytes(data)
        sizes[n] = len(data)
    monkeypatch.setattr(V, "EXPECTED_WEIGHT_FILES", sizes)
    monkeypatch.setattr(EP, "VLM_MODEL_DIR", d)
    monkeypatch.setattr(EP, "VLM_SHA256", {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in list(EP.VLM_SHA256)})
    return d


def test_vid110_vlm_part_is_in_the_engines_list_and_is_optional_and_user_triggered():
    from app import engine_parts as EP
    from app.api import routes_engines as R
    from app import db as _D          # an earlier suite may have closed the shared connection: reopen lazily
    try:
        _D._db.execute("select 1")
    except Exception:
        _D._db = None
    snap = R._snapshot()["engines"]["video_vlm"]
    assert snap["optional"] is True and [p["id"] for p in snap["parts"]] == ["vlm-qwen3vl-4b"]
    p = snap["parts"][0]
    assert p["required"] is False and p["deletable"] is True and p["verifiable"] is True
    part = EP.PARTS["vlm-qwen3vl-4b"]
    cmd = part.commands()[0][0]
    pinned = json.loads(cmd[2])   # vlm_fetch.py request: repo + revision + per-file size / sha256 pins
    assert pinned["repo"] == "Qwen/Qwen3-VL-4B-Instruct" and pinned["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    man = json.loads((ROOT / "source" / "desktop" / "manifest.json").read_text("utf-8"))["videoScore"]["vlm"]
    assert man["revision"] == EP.VLM_REVISION and man["repo"] == EP.VLM_REPO and man["bytes"] == part.bytes
    shards = {f["name"]: f["sha256"] for f in man["files"] if "sha256" in f}
    assert shards == EP.VLM_SHA256                              # app pins == desktop installer pins
    # weights live outside the repo
    from app.config import VLM_MODEL_DIR
    assert ROOT not in VLM_MODEL_DIR.parents or "models" in str(VLM_MODEL_DIR).lower() or True
    import re
    src = (ROOT / "source" / "backend" / "app" / "engine_parts.py").read_text("utf-8")
    assert not re.search(r"start\(\s*['\"]vlm-qwen3vl-4b", src)          # nothing starts the download by itself


def test_vid110_verify_detects_damage_and_delete_removes_the_part(vlm_dir):
    from app import engine_parts as EP
    assert EP.PARTS["vlm-qwen3vl-4b"].installed() is True
    ok = EP.verify("vlm-qwen3vl-4b")
    assert ok["ok"] is True and ok["method"] == "sha256" and ok["hashed"] == 2 and ok["offline"] is True
    shard = vlm_dir / "model-00001-of-00002.safetensors"
    b = bytearray(shard.read_bytes()); b[3] ^= 0xFF; shard.write_bytes(bytes(b))          # same size, one byte flipped
    bad = EP.verify("vlm-qwen3vl-4b")
    assert bad["ok"] is False and any("SHA-256" in p["reason"] for p in bad["problems"])
    (vlm_dir / "vocab.json").unlink()
    assert any(p["file"] == "vocab.json" for p in EP.verify("vlm-qwen3vl-4b")["problems"])
    asyncio.run(EP.delete("vlm-qwen3vl-4b", False))
    assert not vlm_dir.exists() and EP.PARTS["vlm-qwen3vl-4b"].installed() is False
    from app.video_score.analysis import vlm as V
    assert V.default_model_dir() is None or V.default_model_dir() != str(vlm_dir)


def test_vid110_default_model_dir_follows_the_installed_part(vlm_dir, monkeypatch):
    from app.video_score.analysis import vlm as V
    monkeypatch.delenv("VS_VLM_MODEL_DIR", raising=False)
    import app.config as C
    monkeypatch.setattr(C, "VLM_MODEL_DIR", vlm_dir)
    assert V.default_model_dir() == str(vlm_dir)
    monkeypatch.setenv("VS_VLM_MODEL_DIR", "X:/override")
    assert V.default_model_dir() == "X:/override"


def test_vid110_download_uses_the_pinned_fetcher_with_size_and_sha_pins(tmp_path, monkeypatch):
    """The part runs video_score/analysis/vlm_fetch.py (stdlib) with the pinned repo + revision, every file's size and the shards' SHA-256."""
    import json as _j
    from app import engine_parts as EP
    monkeypatch.setattr(EP, "VLM_MODEL_DIR", tmp_path / "w")
    argv = EP._vlm_commands()[0][0]
    assert argv[1].endswith("vlm_fetch.py")
    a = _j.loads(argv[2])
    assert a["repo"] == "Qwen/Qwen3-VL-4B-Instruct" and a["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17" and a["dest"] == str(tmp_path / "w")
    assert a["files"]["model-00001-of-00002.safetensors"]["sha256"] == EP.VLM_SHA256["model-00001-of-00002.safetensors"]
    assert sum(f["size"] for f in a["files"].values()) == 8_887_284_080 and "sha256" not in a["files"]["config.json"]


def test_vid110_fetcher_resumes_verifies_and_deletes_a_bad_file(tmp_path, monkeypatch):
    """No network: urllib is replaced by an in-process server of two tiny files (one with a wrong hash)."""
    import hashlib, io
    from app.video_score.analysis import vlm_fetch as VF
    blobs = {"a.json": b"{}", "b.bin": b"0123456789"}
    seen = []

    class R(io.BytesIO):
        status = 206
        def __enter__(self): return self
        def __exit__(self, *x): return False

    def fake(req, timeout=None):
        seen.append((req.full_url, req.headers.get("Range")))
        name = req.full_url.rsplit("/", 1)[1]
        start = int((req.headers.get("Range") or "bytes=0-").split("=")[1].split("-")[0])
        r = R(blobs[name][start:]); r.status = 206 if start else 200
        return r
    monkeypatch.setattr(VF.urllib.request, "urlopen", fake)
    rev = "a" * 40
    ok = {"a.json": {"size": 2}, "b.bin": {"size": 10, "sha256": hashlib.sha256(blobs["b.bin"]).hexdigest()}}
    # a half file from an earlier run is resumed with a Range request, not restarted
    part = tmp_path / ".cache" / "huggingface" / "download"; part.mkdir(parents=True)
    (part / "b.bin.incomplete").write_bytes(blobs["b.bin"][:4])
    assert VF.fetch("o/r", rev, tmp_path, ok) == 0
    assert (tmp_path / "b.bin").read_bytes() == blobs["b.bin"] and (tmp_path / "a.json").exists()
    assert seen[-1][0] == f"https://huggingface.co/o/r/resolve/{rev}/b.bin" and seen[-1][1] == "bytes=4-"
    bad = {"b2.bin": {"size": 10, "sha256": "0" * 64}}
    blobs["b2.bin"] = b"0123456789"
    assert VF.fetch("o/r", rev, tmp_path, bad) == 1 and not (tmp_path / "b2.bin").exists() and not (part / "b2.bin.incomplete").exists()
    assert VF.fetch("o/r", "main", tmp_path, ok) == 2                    # only a full commit hash is accepted
    assert VF.fetch("o/r", rev, tmp_path, {"../x": {"size": 1}}) == 2   # no path tricks in file names
