"""WP-03 tests: scene detection, motion/thumbnails, audio profile (speech-like activity), intensity curve.

Measured against the ground-truth sidecars of the synthetic FIXTURES in qa/fixtures/vid (not real footage, not AI
output). Heuristic results are asserted against documented quality gates; the table is printed with ``-s``.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from app.video_score import media
from app.video_score.analysis import probe as P
from app.video_score.analysis import scenes as S
from app.video_score.analysis import motion as M
from app.video_score.analysis import audio_profile as A
from app.video_score.analysis import intensity as I

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
QUALITY = ["clip_015s", "clip_030s", "clip_040s", "clip_060s", "clip_180s", "mixed_cut_fade_030s", "vfr_020s",
           "rotated90_015s", "dialogue_like_030s", "noaudio_015s"]
_cache: dict = {}


@pytest.fixture(scope="session", autouse=True)
def _fixtures():
    if not (FIX / "clip_015s.truth.json").exists():
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "make_vid_fixtures.py")], check=True, timeout=900)
    yield


def truth(name):
    return json.loads((FIX / f"{name}.truth.json").read_text(encoding="utf-8"))


def scenes_for(name, cfg=None):
    key = (name, cfg)
    if key not in _cache:
        t0 = time.time()
        r = S.detect_scenes(FIX / f"{name}.mp4", config=cfg)
        _cache[key] = (r, time.time() - t0)
    return _cache[key][0]


def match(det, tru, tol):
    """One-to-one nearest matching; returns (tp, n_det, n_truth)."""
    det = sorted(det)
    used, tp = set(), 0
    for t in tru:
        best = None
        for j, d in enumerate(det):
            if j not in used and abs(d - t) <= tol and (best is None or abs(d - t) < abs(det[best] - t)):
                best = j
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(det), len(tru)


def pr(tp, nd, nt):
    return (tp / nd if nd else 1.0), (tp / nt if nt else 1.0)


def quality(name):
    t = truth(name)
    r = scenes_for(name)
    fr = 1.0 / t["fps"] + 0.002  # +/-1 frame
    cuts = [b.time_s for b in r.boundaries if b.type == "cut"]
    fades = [b.time_s for b in r.boundaries if b.type == "fade"]
    diss = [b.time_s for b in r.boundaries if b.type == "dissolve"]
    tf = [x["black_frame"] / t["fps"] for x in t["transitions"] if x["type"] == "fade_through_black"]
    td = [(x["start_s"] + x["end_s"]) / 2 for x in t["transitions"] if x["type"] == "dissolve"]
    return {"cut": match(cuts, t["hard_cut_times_s"], fr), "fade": match(fades, tf, 0.25),
            "dissolve": match(diss, td, 0.25)}


# ----------------------------------------------------------------------------- scene detection

def test_detection_quality_table_all_fixtures(capsys):
    rows = []
    agg = {"cut": [0, 0, 0], "fade": [0, 0, 0], "dissolve": [0, 0, 0]}
    for name in QUALITY:
        q = quality(name)
        cells = []
        for k in ("cut", "fade", "dissolve"):
            tp, nd, nt = q[k]
            p, rc = pr(tp, nd, nt)
            cells.append(f"{k}: P={p:.2f} R={rc:.2f} ({tp}/{nd}/{nt})")
            for i in range(3):
                agg[k][i] += q[k][i]
            if k == "cut":
                assert p >= 0.95 and rc >= 0.95, (name, k, q[k])
            elif k == "fade":
                assert p >= 0.95 and rc >= 0.95, (name, k, q[k])
            else:  # dissolves are harder: documented known miss on near-identical shots
                assert p >= 0.9 and rc >= 0.75, (name, k, q[k])
        rows.append(f"{name:22s} " + " | ".join(cells))
    with capsys.disabled():
        print("\nWP-03 detection vs FIXTURE ground truth (tp/detected/truth; cut +/-1 frame, fade/dissolve +/-0.25 s)")
        print("\n".join(rows))
    cp, cr = pr(*agg["cut"])
    dp, dr = pr(*agg["dissolve"])
    assert cp >= 0.98 and cr >= 0.98
    assert dp >= 0.95 and dr >= 0.85


def test_boundary_fields_and_scene_ranges():
    r = scenes_for("mixed_cut_fade_030s")
    kinds = {b.type for b in r.boundaries}
    assert kinds <= {"cut", "fade", "dissolve"} and {"cut", "fade"} <= kinds
    for b in r.boundaries:
        assert isinstance(b.frame, int) and 0 < b.frame < r.frame_count
        assert 0.0 <= b.confidence <= 1.0 and b.heuristic is True
        assert b.time_s == pytest.approx(r.pts_s[b.frame])
    rg = r.scene_ranges()
    assert rg[0]["start_frame"] == 0 and rg[0]["boundary_type"] == "start"
    assert rg[-1]["end_frame"] == r.frame_count
    assert all(a["end_frame"] == b["start_frame"] for a, b in zip(rg, rg[1:]))
    assert r.frame_count == truth("mixed_cut_fade_030s")["duration_frames"]
    from app.video_score.models import SceneSegment
    SceneSegment(id="s0", video_id="v", idx=0, start_frame=rg[1]["start_frame"], end_frame=rg[1]["end_frame"],
                 start_us=int(rg[1]["start_s"] * 1e6), end_us=int(rg[1]["end_s"] * 1e6),
                 boundary_type=rg[1]["boundary_type"], boundary_conf=rg[1]["boundary_conf"])


def test_vfr_uses_presentation_timestamps():
    t = truth("vfr_020s")
    r = scenes_for("vfr_020s")
    assert t["is_vfr"] is True
    d = np.diff(r.pts_s)
    assert d.min() > 0 and d.max() / np.median(d) > 1.5  # genuinely irregular pts were used, not frame/fps
    assert r.frame_count == t["duration_frames"]
    tp, nd, nt = quality("vfr_020s")["cut"]
    assert tp == nt == nd
    # a constant-fps assumption would put at least one cut off by more than one frame
    naive = [b.frame / 25.0 for b in r.boundaries]
    assert any(abs(n - b.time_s) > 0.04 for n, b in zip(naive, r.boundaries))


def test_rotation_applied_and_detection_unchanged():
    tp, nd, nt = quality("rotated90_015s")["cut"]
    assert tp == nd == nt == 3


def test_deterministic():
    a = S.detect_scenes(FIX / "clip_015s.mp4")
    b = S.detect_scenes(FIX / "clip_015s.mp4")
    assert [x.to_dict() for x in a.boundaries] == [x.to_dict() for x in b.boundaries]
    assert a.step_scores == b.step_scores and a.pts_s == b.pts_s


def test_thresholds_are_configurable_and_documented():
    d = S.SceneConfig()
    assert d.cut_threshold == 27.0 and d.fade_threshold == 12.0 and d.dissolve_threshold == 35.0
    assert d.min_scene_len_frames == 3 and d.analysis_width == 320
    assert "ContentDetector" in S.__doc__ and "dissolve" in S.__doc__
    strict = S.detect_scenes(FIX / "clip_015s.mp4", config=S.SceneConfig(cut_threshold=1000.0, cut_peak_ratio=0,
                                                                         cut_local_ratio=0))
    assert [b for b in strict.boundaries if b.type == "cut"] == []
    long_min = S.detect_scenes(FIX / "clip_015s.mp4", config=S.SceneConfig(min_scene_len_frames=100))
    base = scenes_for("clip_015s")
    assert len(long_min.boundaries) < len(base.boundaries)
    no_diss = S.detect_scenes(FIX / "dialogue_like_030s.mp4", config=S.SceneConfig(detect_dissolves=False))
    assert not [b for b in no_diss.boundaries if b.type == "dissolve"]
    ada = S.detect_scenes(FIX / "clip_015s.mp4", config=S.SceneConfig(cut_detector="adaptive"))
    assert len(ada.boundaries) >= 1


def test_fast_cut_runs_are_split():
    t = truth("clip_030s")
    r = scenes_for("clip_030s")
    a, b = t["fast_cut_runs_frames"][0]
    inside = [x for x in r.boundaries if a <= x.frame <= b and x.type == "cut"]
    truth_inside = [c for c in t["hard_cut_frames"] if a <= c <= b]
    assert len(inside) == len(truth_inside) >= 6


def test_no_video_and_bad_paths_rejected(tmp_path):
    with pytest.raises(media.MediaError):
        S.detect_scenes(FIX / "corrupt_empty.mp4")
    with pytest.raises(media.MediaError):
        S.detect_scenes("http://example.com/x.mp4")
    with pytest.raises(media.MediaError):
        S.detect_scenes(FIX / "clip_015s.mp4", roots=[tmp_path])


# ----------------------------------------------------------------------------- motion + thumbnails

def motion_for(name, tmp):
    r = scenes_for(name)
    return M.analyze_motion(FIX / f"{name}.mp4", r, tmp)


def test_motion_stats_and_thumbnails(tmp_path):
    import cv2
    r = scenes_for("clip_030s")
    out = tmp_path / "thumbs"
    m = motion_for("clip_030s", out)
    assert len(m.scenes) == len(r.scene_ranges())
    files = sorted(p.name for p in out.iterdir())
    assert files == [f"scene_{s.idx:04d}.jpg" for s in m.scenes]  # deterministic names, nothing else written
    for s in m.scenes:
        img = cv2.imread(s.thumb_path)
        assert img is not None and img.shape[1] <= 320 and img.shape[0] <= 180
        assert Path(s.thumb_path).parent == out.resolve()
        assert 0.0 <= s.motion_mean <= 1.0 and 0.0 <= s.motion_peak <= 1.0 and 0.0 <= s.brightness_mean <= 1.0
        assert s.camera_motion in {"static", "pan", "zoom", "shake", "other"} and s.camera_motion_heuristic
    # idempotent: same bytes on a second run
    h1 = {p.name: p.read_bytes() for p in out.iterdir()}
    M.analyze_motion(FIX / "clip_030s.mp4", r, out)
    assert h1 == {p.name: p.read_bytes() for p in out.iterdir()}
    # the fast-cut runs are busier than the quiet scenes only through cuts, but motion values must differ per scene
    assert len({s.motion_mean for s in m.scenes}) > 3


def test_thumbnails_stay_inside_output_dir(tmp_path):
    out = tmp_path / "t"
    before = {p for p in tmp_path.rglob("*")}
    motion_for("clip_015s", out)
    created = {p for p in tmp_path.rglob("*")} - before
    assert all(out == p or out in p.parents for p in created)
    # names derive from an integer scene index only, so a hostile value cannot add path parts
    p = Path(M._write_thumb(np.zeros((10, 10, 3), np.uint8), out, 7))
    assert p.name == "scene_0007.jpg" and p.parent == out.resolve()


def test_slow_motion_flag_vs_truth(tmp_path, capsys):
    tp = fp = fn = 0
    for name in ("clip_030s", "clip_040s", "clip_060s"):
        t = truth(name)
        m = motion_for(name, None)
        segs = t["slow_motion_segments_frames"]
        for s in m.scenes:
            n = max(1, s.end_frame - s.start_frame)
            cover = sum(max(0, min(s.end_frame, b) - max(s.start_frame, a)) for a, b in segs) / n
            truth_slow = cover >= 0.7
            tp += truth_slow and s.slow_motion_like
            fp += (cover < 0.3) and s.slow_motion_like
            fn += truth_slow and not s.slow_motion_like
    p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    with capsys.disabled():
        print(f"\nWP-03 slow-motion-like scenes vs FIXTURE truth: tp={tp} fp={fp} fn={fn} P={p:.2f} R={rc:.2f}")
    assert tp >= 3 and p >= 0.8 and rc >= 0.6


def _write_clip(path: Path, kind: str, n=100, w=320, h=180):
    import cv2
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.integers(0, 255, (h * 3, w * 3, 3), dtype=np.uint8), (0, 0), 1.2)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for i in range(n):
        if kind == "static":
            x, y, z = 480, 270, 1.0
        elif kind == "pan":
            x, y, z = 200 + 4 * i, 270, 1.0
        elif kind == "zoom":
            x, y, z = 480, 270, 1.0 + 0.02 * i
        else:  # shake
            x, y, z = 480 + int(rng.integers(-14, 15)), 270 + int(rng.integers(-14, 15)), 1.0
        cw, ch = int(w / z), int(h / z)
        crop = base[y - ch // 2 + 0:y - ch // 2 + ch, x - cw // 2:x - cw // 2 + cw]
        vw.write(cv2.resize(crop, (w, h)))
    vw.release()


@pytest.mark.parametrize("kind", ["static", "pan", "zoom", "shake"])
def test_camera_motion_heuristic_synthetic(tmp_path, kind):
    p = tmp_path / f"{kind}.mp4"
    _write_clip(p, kind)
    r = S.detect_scenes(p, roots=[tmp_path])
    m = M.analyze_motion(p, r, None, roots=[tmp_path])
    labels = [s.camera_motion for s in m.scenes]
    assert labels[0] == kind or (kind == "shake" and labels[0] in ("shake", "other")), (kind, labels)
    if kind == "static":
        assert m.scenes[0].motion_mean < 0.1  # codec noise only
    else:
        assert m.scenes[0].motion_mean > 0.15


# ----------------------------------------------------------------------------- audio profile

def wav_for(name, tmp):
    pr = P.probe_media(FIX / f"{name}.mp4")
    return P.extract_audio(FIX / f"{name}.mp4", tmp / f"{name}.wav", probe=pr, roots=[tmp, FIX])


def test_dialogue_regions_vs_truth(tmp_path, capsys):
    t = truth("dialogue_like_030s")
    w = wav_for("dialogue_like_030s", tmp_path)
    a = A.analyze_audio(w, roots=[tmp_path])
    reg = [(r.start_us / 1e6, r.end_us / 1e6) for r in a.dialogue_regions]
    truth_w = [tuple(x) for x in t["audio"]["speech_like_burst_windows_s"]]
    ok = 0
    for ts, te in truth_w:
        best = max((max(0.0, min(te, e) - max(ts, s)) / (max(te, e) - min(ts, s)) for s, e in reg), default=0.0)
        ok += best >= 0.8
    with capsys.disabled():
        print(f"\nWP-03 speech-like regions vs FIXTURE bursts: matched {ok}/{len(truth_w)} (IoU>=0.8), "
              f"detected {len(reg)}, speech_ratio={a.speech_ratio}, LUFS={a.loudness_lufs}")
    assert ok >= len(truth_w) - 1 and len(reg) <= len(truth_w) + 1
    assert a.loudness_lufs is not None and -40 < a.loudness_lufs < -5
    assert a.music_presence_heuristic and a.music_presence_likely is False
    assert "not transcription" in a.speech_label
    # nothing resembling content leaves the module
    d = a.to_dict()
    assert not any(k in d for k in ("text", "transcript", "words", "samples", "audio"))
    assert a.silence_regions and all(r.end_us > r.start_us for r in a.silence_regions)


def test_click_track_is_not_dialogue(tmp_path):
    a = A.analyze_audio(wav_for("clip_030s", tmp_path), roots=[tmp_path])
    assert a.dialogue_regions == [] and a.speech_ratio == 0.0
    assert a.music_presence_likely is True  # steady pulse; heuristic flag only
    assert a.loudness_lufs is not None


def test_silence_and_noise_synthetic(tmp_path):
    import soundfile as sf
    sr = 48000
    rng = np.random.default_rng(1)
    z = np.zeros(sr * 2, np.float32)
    sf.write(tmp_path / "s.wav", z, sr, subtype="FLOAT")
    a = A.analyze_audio(tmp_path / "s.wav", roots=[tmp_path])
    assert a.loudness_lufs is None and a.dialogue_regions == []
    noise = (rng.standard_normal(sr * 3) * 0.1).astype(np.float32)
    sf.write(tmp_path / "n.wav", noise, sr, subtype="FLOAT")
    a = A.analyze_audio(tmp_path / "n.wav", roots=[tmp_path])
    assert a.dialogue_regions == []  # broadband noise is not voiced-like
    tiny = np.zeros(100, np.float32)
    sf.write(tmp_path / "t.wav", tiny, sr, subtype="FLOAT")
    assert A.analyze_audio(tmp_path / "t.wav", roots=[tmp_path]).dialogue_regions == []


def test_audio_errors(tmp_path):
    with pytest.raises(media.MediaError):
        A.analyze_audio(tmp_path / "missing.wav", roots=[tmp_path])
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(media.MediaError):
        A.analyze_audio(tmp_path / "bad.wav", roots=[tmp_path])
    with pytest.raises(media.MediaError):
        A.analyze_audio("file:///x.wav")


def test_no_audio_fixture_has_no_stream():
    assert P.probe_media(FIX / "noaudio_015s.mp4").has_audio is False


# ----------------------------------------------------------------------------- intensity curve

def test_intensity_curve_follows_activity():
    name = "clip_030s"
    t = truth(name)
    r = scenes_for(name)
    m = M.analyze_motion(FIX / f"{name}.mp4", r, None)
    c = I.visual_intensity(r, m)
    assert c.sample_hz == 10 and len(c.values) == pytest.approx(30 * 10, abs=2)
    v = np.asarray(c.values)
    assert v.min() >= 0.0 and v.max() <= 1.0 and v.max() > 0.3
    a, b = t["fast_cut_runs_frames"][0]
    run = v[int(a / 25 * 10):int(b / 25 * 10)].mean()
    calm = v[int(21 * 10):int(25 * 10)].mean()
    assert run > calm  # dense cuts raise the curve vs a calm stretch
    assert set(c.components) == {"motion", "cuts", "brightness"}
    assert I.DEFAULT_WEIGHTS == {"motion": 0.5, "cuts": 0.3, "brightness": 0.2}
    # deterministic
    c2 = I.visual_intensity(r, m)
    assert c.values == c2.values


def test_intensity_weights_and_model():
    name = "clip_015s"
    r = scenes_for(name)
    m = M.analyze_motion(FIX / f"{name}.mp4", r, None)
    only_cuts = I.visual_intensity(r, m, weights={"motion": 0, "cuts": 1, "brightness": 0})
    assert max(only_cuts.values) > 0
    model = only_cuts.to_model("c1", "v1")
    assert model.kind == "visual" and model.sample_hz == 10 and model.video_id == "v1"
    st = I.visual_intensity(r, m, stretch=True)
    assert max(st.values) <= 1.0 and min(st.values) >= 0.0


def test_editable_points_roundtrip():
    x = np.linspace(0, 6 * np.pi, 300)
    vals = list(np.clip(0.5 + 0.4 * np.sin(x / 3), 0, 1))
    pts = I.simplify_points(vals, 10, tolerance=0.02)
    assert 2 <= len(pts) < len(vals) and pts[0]["t_us"] == 0
    assert pts[-1]["t_us"] == int(round(299 * 1e6 / 10))
    back = I.points_to_values(pts, 10, len(vals))
    assert max(abs(a - b) for a, b in zip(vals, back)) <= 0.021
    assert all(0.0 <= v <= 1.0 for v in back)
    edited = [dict(p) for p in pts]
    edited[len(edited) // 2]["value"] = 1.0
    assert max(I.points_to_values(edited, 10, len(vals))) == pytest.approx(1.0, abs=1e-3)
    assert I.simplify_points([], 10) == [] and I.points_to_values([], 10, 3) == [0.0, 0.0, 0.0]
    assert len(I.simplify_points(vals, 10, tolerance=0.0, max_points=20)) <= 20


# ----------------------------------------------------------------------------- performance (180 s clip)

def test_180s_pipeline_time_and_quality(tmp_path, capsys):
    name = "clip_180s"
    f = FIX / f"{name}.mp4"
    t0 = time.time()
    pr_ = P.probe_media(f)
    r = S.detect_scenes(f, probe=pr_)
    t_scene = time.time() - t0
    t1 = time.time()
    m = M.analyze_motion(f, r, tmp_path / "th")
    t_motion = time.time() - t1
    t2 = time.time()
    w = P.extract_audio(f, tmp_path / "a.wav", probe=pr_, roots=[tmp_path, FIX])
    a = A.analyze_audio(w, roots=[tmp_path])
    t_audio = time.time() - t2
    c = I.visual_intensity(r, m)
    total = time.time() - t0
    with capsys.disabled():
        print(f"\nWP-03 180 s clip: scenes {t_scene:.1f}s, motion+thumbs {t_motion:.1f}s, audio {t_audio:.1f}s, "
              f"total {total:.1f}s; scenes={len(m.scenes)}, curve={len(c.values)} samples, LUFS={a.loudness_lufs}")
    assert total < 120.0
    assert len(m.scenes) == len(truth(name)["scenes"]) or abs(len(m.scenes) - len(truth(name)["scenes"])) <= 3
    assert len(list((tmp_path / "th").iterdir())) == len(m.scenes)
    q = quality(name)
    assert q["cut"][0] == q["cut"][2]
