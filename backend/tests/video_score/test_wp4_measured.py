"""WP4 measured acceptance (VID-060..065, 078..086): independent checkers, labelled FIXTURE.

FIXTURE NOTICE: video = synthetic clips in qa/fixtures/vid; 'music' = synthetic noise/tone/click beds (NOT AI output).
Each test records its measurements into qa/evidence/5090/audit/batchW_wp4/measured_render_export.json. Independent
checkers: own numpy RMS/peak maths, ffprobe/ffmpeg run directly via subprocess (not via app.video_score helpers),
opentimelineio and a hand-written EDL parser. No row is judged here; qa/audit/H_vid_wp4.csv holds the verdicts.
"""
from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.video_score import export as X
from app.video_score import media
from app.video_score.models import Cue, CueSheet, HitPoint
from app.video_score.render import ScoreRender, decode_audio, render_cuesheet, video_duration_s
from app.video_score.sync.render_plan import MusicSegment, RenderSettings, render_plan

from .test_wp06_synth import SR, click_track, noise_bed, tone

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"
OUT = ROOT / "qa" / "evidence" / "5090" / "audit" / "batchW_wp4" / "measured_render_export.json"
EV: dict = {}


def _have_ffmpeg() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


pytestmark = pytest.mark.skipif(not _have_ffmpeg() or not (FIX / "clip_015s.mp4").exists(), reason="ffmpeg/fixtures missing")


@pytest.fixture(scope="module", autouse=True)
def _dump():
    yield
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(EV, indent=1, sort_keys=True, default=str), encoding="utf-8")


def dbfs(x) -> float:
    return float(20 * np.log10(max(float(x), 1e-12)))


def rms_db(x) -> float:
    return dbfs(np.sqrt(np.mean(np.square(x))))


def seg(a, b):
    return slice(int(a * SR), int(b * SR))


def render(dur, music, *, dialogue=(), hits=(), **kw):
    return render_plan([MusicSegment(music, SR)], list(hits), list(dialogue), dur, RenderSettings(**kw))


# ------------------------------------------------------------------------------------------- VID-060 / 062 ducking
def test_vid060_ducking_depth_inside_vs_outside_after_150ms():
    dur, reg = 24.0, (8.0, 14.0)
    bed = noise_bed(dur + 2.0, 0.2)
    ref = render(dur, bed, ending="ring_out", end_marker_s=21.0)
    out = render(dur, bed, dialogue=[reg], ending="ring_out", end_marker_s=21.0)
    inside = slice(int((reg[0] + 0.15) * SR), int((reg[1] - 0.0) * SR))
    outside = seg(2.0, 7.0)
    drop_in = rms_db(ref.audio[inside]) - rms_db(out.audio[inside])
    drop_out = rms_db(ref.audio[outside]) - rms_db(out.audio[outside])
    # attack: attenuation per 50 ms window around the region start; release after the region end
    def att(a):
        return round(rms_db(ref.audio[seg(a, a + 0.05)]) - rms_db(out.audio[seg(a, a + 0.05)]), 2)
    attack = {f"{t:+.2f}s": att(reg[0] + t) for t in (-0.2, -0.1, 0.0, 0.05, 0.1, 0.15, 0.25)}
    release = {f"{t:+.2f}s": att(reg[1] + t) for t in (0.0, 0.1, 0.2, 0.4, 0.6, 1.0)}
    EV["VID-060"] = {"configured_depth_db": 9.0, "attenuation_inside_after_150ms_db": round(drop_in, 3),
                     "attenuation_outside_db": round(drop_out, 3), "attack_ms_set": 80, "release_ms_set": 400,
                     "attenuation_by_50ms_window_from_region_start": attack,
                     "attenuation_by_50ms_window_from_region_end": release}
    assert abs(drop_in - 9.0) <= 1.0, drop_in
    assert abs(drop_out) <= 0.1, drop_out
    # attack as set: gain has not reached the depth at the region start, has by start+150 ms; release back to 0 by +1 s
    assert attack["+0.00s"] < 9.0 - 1.0 or attack["-0.10s"] > 0.5      # ramp begins before/at the region (lookahead)
    assert abs(release["+1.00s"]) < 0.5, release


@pytest.mark.parametrize("fixture_name", ["dialogue_like_030s"])
def test_vid060_on_fixture_dialogue_regions(fixture_name):
    t = json.loads((FIX / f"{fixture_name}.truth.json").read_text(encoding="utf-8"))
    regs = [tuple(w) for w in t["audio"]["speech_like_burst_windows_s"]]
    dur = 30.0
    bed = noise_bed(dur + 2.0, 0.2)
    ref = render(dur, bed, ending="ring_out", end_marker_s=27.0)
    out = render(dur, bed, dialogue=regs, ending="ring_out", end_marker_s=27.0)
    drops = []
    for a, b in regs:
        if b - a < 0.8:
            continue
        sl = slice(int((a + 0.15 + 0.1) * SR), int((b - 0.05) * SR))
        drops.append(round(rms_db(ref.audio[sl]) - rms_db(out.audio[sl]), 2))
    EV["VID-060_fixture"] = {"fixture": fixture_name + " (SYNTHETIC speech-like bursts)", "windows_measured": len(drops),
                             "attenuation_db_per_window": drops}
    assert drops and all(abs(d - 9.0) <= 1.0 for d in drops), drops


def test_vid062_depth_change_3db_changes_attenuation_3db():
    dur, reg = 20.0, (6.0, 12.0)
    bed = noise_bed(dur + 2, 0.2)
    ref = render(dur, bed, ending="ring_out", end_marker_s=18.0)
    res = {}
    for depth in (6.0, 9.0, 12.0, 15.0):
        o = render(dur, bed, dialogue=[reg], duck_depth_db=depth, ending="ring_out", end_marker_s=18.0)
        sl = slice(int(6.3 * SR), int(12.0 * SR))
        res[depth] = rms_db(ref.audio[sl]) - rms_db(o.audio[sl])
    steps = [round(res[b] - res[a], 3) for a, b in ((6.0, 9.0), (9.0, 12.0), (12.0, 15.0))]
    EV["VID-062"] = {"measured_attenuation_db_by_depth": {str(k): round(v, 3) for k, v in res.items()}, "step_per_3db_depth": steps}
    assert all(abs(s - 3.0) <= 1.0 for s in steps), steps


# ------------------------------------------------------------------------------------------- VID-063 / 064 endings
def test_vid063_hard_stop_ending():
    dur, marker = 20.0, 14.0
    music = tone(220.0, dur + 2, 0.5)
    res = {}
    for fps, fr in (("24/1", 24), ("25/1", 25), ("30/1", 30)):
        r = render(dur, music, ending="hard_stop", end_marker_s=marker, fps=fps)
        y = r.audio[:, 0] if r.audio.ndim == 2 else r.audio
        last = int(np.max(np.nonzero(np.abs(y) > 1e-9)[0]))        # last audible sample
        end_err_ms = (marker * SR - (last + 1)) / SR * 1000
        nat = 2 * np.pi * 220 / SR * 0.5                           # the music's own largest sample step
        d = np.abs(np.diff(y[int((marker - 0.05) * SR):int((marker + 0.05) * SR)]))
        excess = max(float(d.max()) - nat, 0.0)
        res[fps] = {"last_audible_ms_before_marker": round(end_err_ms, 3), "frame_ms": round(1000 / fr, 3),
                    "max_step_dbfs": round(dbfs(d.max()), 2), "music_natural_step_dbfs": round(dbfs(nat), 2),
                    "excess_step_over_music_dbfs": round(dbfs(excess), 2),
                    "after_marker_max_abs": float(np.abs(y[int(marker * SR):]).max()), "samples": len(y),
                    "target_samples": round(dur * SR)}
        assert 0 <= end_err_ms <= 1000 / fr and len(y) == round(dur * SR)
        assert res[fps]["after_marker_max_abs"] == 0.0 and res[fps]["excess_step_over_music_dbfs"] < -50
    # default marker (no user end marker) = video end
    r2 = render(dur, music, ending="hard_stop")
    y2 = r2.audio[:, 0] if r2.audio.ndim == 2 else r2.audio
    last2 = int(np.max(np.nonzero(np.abs(y2) > 1e-9)[0]))
    res["default_marker_video_end_ms"] = round((dur * SR - (last2 + 1)) / SR * 1000, 3)
    assert res["default_marker_video_end_ms"] <= 40.0
    EV["VID-063"] = {"interpretation": "the final sound stops at the end marker (default video end) within 1 video frame; "
                     "click metric = largest sample step in +/-50 ms of the cut minus the music's own largest step",
                     "per_fps": res}


def test_vid064_fade_and_ring_out_endings():
    dur = 20.0
    music = tone(220.0, dur + 2, 0.5)
    cs = _one_cue_sheet(dur)
    f = render_cuesheet(cs, {"c1": (music, SR)}, settings=RenderSettings(channels=2, ending="fade", fade_s=2.0))
    fy = f.audio[:, 0]
    ro = render_cuesheet(cs, {"c1": (music, SR)}, settings=RenderSettings(channels=2, ending="ring_out", end_marker_s=17.0, ring_out_s=1.5))
    ry = ro.audio[:, 0]
    raw = render(dur, music, ending="fade", fade_s=2.0)          # the sync layer alone (before the tail guard)
    EV["VID-064_before_fix_last50_peak_dbfs"] = round(dbfs(np.abs((raw.audio[:, 0] if raw.audio.ndim == 2 else raw.audio)[-50:]).max()), 2)
    tail = np.nonzero(np.abs(ry) > 10 ** (-90 / 20))[0]
    ring_tail_s = (tail.max() + 1) / SR - 17.0
    EV["VID-064"] = {"fade": {"len": len(fy), "expected": round(dur * SR), "last50_peak_dbfs": round(dbfs(np.abs(fy[-50:]).max()), 2)},
                     "ring_out": {"len": len(ry), "last50_peak_dbfs": round(dbfs(np.abs(ry[-50:]).max()), 2),
                                  "tail_s_above_-90dBFS": round(float(ring_tail_s), 4), "limit_s": 1.5}}
    assert len(fy) == len(ry) == round(dur * SR)
    assert dbfs(np.abs(fy[-50:]).max()) < -90 and dbfs(np.abs(ry[-50:]).max()) < -90
    assert 0 < ring_tail_s <= 1.5 + 1e-9


# ------------------------------------------------------------------------------------------- VID-065 exact duration
FIXTURE_CLIPS = ["clip_015s", "clip_030s", "clip_040s", "clip_060s", "clip_180s", "dialogue_like_030s",
                 "mixed_cut_fade_030s", "noaudio_015s", "vfr_020s", "rotated90_015s"]


def _ffprobe_dur(p: Path, sel: str):
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffprobe, "-v", "error", "-select_streams", sel, "-show_entries", "stream=duration",
                        "-of", "default=nw=1:nk=1", str(p)], capture_output=True, text=True, timeout=60)
    v = r.stdout.strip().splitlines()
    return float(v[0]) if v and v[0] not in ("N/A", "") else None


def _one_cue_sheet(dur_s, fps="25/1"):
    return CueSheet(video_id="fixture", duration_us=int(round(dur_s * 1e6)), fps=fps,
                    cues=[Cue(id="c1", idx=0, start_us=0, end_us=int(round(dur_s * 1e6)), title="x")], hit_points=[])


def test_vid065_exact_samples_all_fixtures_and_mux_delta(tmp_path):
    rows = {}
    for name in FIXTURE_CLIPS:
        p = FIX / f"{name}.mp4"
        d = video_duration_s(p)
        d_ind = _ffprobe_dur(p, "v:0") or d
        for sr in (48000, 44100):
            r = render_cuesheet(_one_cue_sheet(d), {"c1": (noise_bed(d + 3, 0.1), SR)},
                                settings=RenderSettings(channels=2, sample_rate=sr, ending="fade"), duration_s=d)
            exp = round(d * sr)
            assert r.audio.shape[0] == exp, (name, sr, r.audio.shape[0], exp)
            rows[f"{name}@{sr}"] = {"video_duration_s": d, "ffprobe_video_duration_s": d_ind, "samples": int(r.audio.shape[0]),
                                    "expected": exp, "error_samples": int(r.audio.shape[0] - exp)}
    for d in (1.0, 7.5, 12.345, 33.3667, 59.97, 600 / 29.97):
        for sr in (48000, 44100):
            r = render(d, noise_bed(d + 2, 0.1), ending="fade", sample_rate=sr)
            assert len(r.audio) == round(d * sr)
            rows[f"synthetic_{d:.4f}s@{sr}"] = {"error_samples": int(len(r.audio) - round(d * sr))}
    mux = {}
    for name in ("clip_015s", "clip_030s", "clip_060s", "vfr_020s", "noaudio_015s"):
        src = FIX / f"{name}.mp4"
        d = video_duration_s(src)
        sc = render_cuesheet(_one_cue_sheet(d), {"c1": (noise_bed(d + 3, 0.1), SR)},
                             settings=RenderSettings(channels=2, ending="fade"), duration_s=d)
        r = X.export_scored_video(src, sc, tmp_path, f"{name}_scored.mp4", verify=False)
        va, au = _ffprobe_dur(Path(r["path"]), "v:0"), _ffprobe_dur(Path(r["path"]), "a:0")
        delta_ms = (au - va) * 1000
        mux[name] = {"video_s": va, "audio_s": au, "delta_ms": round(delta_ms, 3), "limit_ms_1_aac_frame": round(1024 / SR * 1000, 3)}
        assert abs(delta_ms) <= 1024 / SR * 1000 + 1e-6, mux[name]
    EV["VID-065"] = {"render_exactness": rows, "mux_duration_delta": mux,
                     "all_render_errors_zero": all(v["error_samples"] == 0 for v in rows.values())}
    assert EV["VID-065"]["all_render_errors_zero"]


# ------------------------------------------------------------------------------------------- exports
def sheet30(fps="25/1", dur=30.0):
    cues = [Cue(id="c1", idx=0, start_us=0, end_us=int(12e6), title="Opening", role="intro"),
            Cue(id="c2", idx=1, start_us=int(11e6), end_us=int(dur * 1e6), title="Chase", role="climax", key="Am", tempo_bpm=120.0, seed=7)]
    hits = [HitPoint(id="h1", cue_id="c1", target_us=int(3.8e6), kind="cut", weight=0.8),
            HitPoint(id="h2", cue_id="c2", target_us=int(16.72e6), kind="cut", weight=0.8),
            HitPoint(id="h3", cue_id="c2", target_us=int(20.92e6), kind="impact", weight=0.9)]
    return CueSheet(video_id="vid-fixture", duration_us=int(dur * 1e6), fps=fps, cues=cues, hit_points=hits)


@pytest.fixture(scope="module")
def score30() -> ScoreRender:
    t = json.loads((FIX / "dialogue_like_030s.truth.json").read_text(encoding="utf-8"))
    regs = [tuple(w) for w in t["audio"]["speech_like_burst_windows_s"]]
    takes = {"c1": (click_track(120, 32.0), SR), "c2": (click_track(120, 32.0), SR)}
    return render_cuesheet(sheet30(), takes, settings=RenderSettings(channels=2, fps="25/1", mode="scene_sync"), dialogue_regions=regs)


def _ff_pcm(path, ch=2, fmt="s32le"):
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", str(ch), "-ar", str(SR), "-f", fmt, "pipe:1"],
                       capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr[-300:]
    return np.frombuffer(r.stdout, dtype="<i4").reshape(-1, ch)


def test_vid078_wav_flac_identical_mp3_gated_exact_duration(score30, tmp_path):
    caps = X.export_capabilities()
    a = score30.audio
    w = X.export_audio(a, SR, tmp_path, "m.wav", "wav")
    f = X.export_audio(a, SR, tmp_path, "m.flac", "flac")
    pw, pf = _ff_pcm(w["path"]), _ff_pcm(f["path"])
    import soundfile as sf
    sw, _ = sf.read(w["path"], dtype="int32", always_2d=True)       # a second, independent decoder for the WAV
    sfl, _ = sf.read(f["path"], dtype="int32", always_2d=True)
    ev = {"wav_samples": int(pw.shape[0]), "flac_samples": int(pf.shape[0]), "expected": 30 * SR,
          "ffmpeg_wav_vs_flac_max_abs_diff_int32": int(np.abs(pw.astype(np.int64) - pf).max()),
          "soundfile_wav_vs_flac_max_abs_diff_int32": int(np.abs(sw.astype(np.int64) - sfl).max()),
          "mp3_available": caps["formats"]["mp3"]["available"], "mp3_reason": caps["formats"]["mp3"].get("reason", "")}
    assert pw.shape == pf.shape == (30 * SR, 2) and sw.shape == sfl.shape == (30 * SR, 2)
    assert ev["ffmpeg_wav_vs_flac_max_abs_diff_int32"] == 0 and ev["soundfile_wav_vs_flac_max_abs_diff_int32"] == 0
    if ev["mp3_available"]:
        m = X.export_audio(a, SR, tmp_path, "m.mp3", "mp3")
        info = media.find_ffmpeg()
        pr = subprocess.run([info.ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "default=nw=1:nk=1", m["path"]],
                            capture_output=True, text=True)
        ev["mp3_duration_s"] = float(pr.stdout.strip())
        ev["mp3_decoded_samples"] = int(_ff_pcm(m["path"]).shape[0])
        assert abs(ev["mp3_decoded_samples"] - 30 * SR) <= 1152
    else:
        with pytest.raises(media.MediaError) as e:
            X.export_audio(a, SR, tmp_path, "m.mp3", "mp3")
        ev["mp3_disabled_error"] = e.value.reason
        assert e.value.reason == "ENCODER_UNAVAILABLE"
    EV["VID-078"] = ev


def test_vid079_stems_sum_and_no_dialogue_stem(score30, tmp_path):
    r = X.export_stems(score30, tmp_path)
    parts = [_ff_pcm(s["path"]).astype(np.float64) / 2 ** 31 for s in r["stems"]]
    merged = _ff_pcm(r["merged"]["path"]).astype(np.float64) / 2 ** 31
    resid = rms_db(sum(parts) - merged)
    names = [Path(s["path"]).name for s in r["stems"]]
    EV["VID-079"] = {"stems": names, "residual_dbfs": round(resid, 2), "limit_dbfs": -60,
                     "dialogue_in_stems": any("dialog" in n.lower() or "speech" in n.lower() for n in names),
                     "stem_roles": [s.get("cue_id") for s in r["stems"]]}
    assert resid < -60 and not EV["VID-079"]["dialogue_in_stems"]


def _vsig(path):
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,time_base,start_time,nb_frames,"
                        "sample_aspect_ratio,display_aspect_ratio,color_range,color_space:stream_tags=rotate:"
                        "stream_side_data=rotation:packet=pts,dts,duration,size,flags",
                        "-of", "json", str(path)], capture_output=True, text=True, timeout=120)
    d = json.loads(r.stdout)
    st = dict(d["streams"][0])
    st.pop("nb_frames", None)          # container-dependent counter; frames are compared via packets below
    return st, d["packets"]


@pytest.mark.parametrize("name", ["clip_015s", "clip_030s", "vfr_020s", "noaudio_015s", "rotated90_015s"])
def test_vid080_scored_video_ffprobe_diff_empty(name, tmp_path):
    src = FIX / f"{name}.mp4"
    d = video_duration_s(src)
    sc = render_cuesheet(_one_cue_sheet(d), {"c1": (noise_bed(d + 3, 0.1), SR)}, settings=RenderSettings(channels=2), duration_s=d)
    r = X.export_scored_video(src, sc, tmp_path, "o.mp4", verify=False)
    (s1, p1), (s2, p2) = _vsig(src), _vsig(r["path"])
    pts1 = [(p["pts"], p["dts"], p["duration"], p["size"], "K" in p["flags"]) for p in p1]
    pts2 = [(p["pts"], p["dts"], p["duration"], p["size"], "K" in p["flags"]) for p in p2]
    diff = {k: [s1.get(k), s2.get(k)] for k in set(s1) | set(s2) if s1.get(k) != s2.get(k) and k not in ("start_time",)}
    mismatched_pkts = sum(1 for a, b in zip(pts1, pts2) if a != b) + abs(len(pts1) - len(pts2))
    # container timestamps may be re-based by the muxer (start_time); compare pts relative to the first packet too
    rel1 = [(a[0] - pts1[0][0]) / 1 for a in pts1]
    rel2 = [(a[0] - pts2[0][0]) / 1 for a in pts2]
    ev = {"frames_src": len(pts1), "frames_out": len(pts2), "stream_field_diff": diff, "packet_tuple_mismatches": mismatched_pkts,
          "relative_pts_equal": rel1 == rel2, "start_time": [s1.get("start_time"), s2.get("start_time")],
          "video_sha256_stream_copy_cmp_note": "packets compared as (pts,dts,duration,size,keyframe)"}
    # byte-level payload identity of the video stream (independent of container): ffmpeg -c copy -f md5
    info = media.find_ffmpeg()
    def md5(p):
        o = subprocess.run([info.ffmpeg, "-v", "error", "-i", str(p), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True)
        return o.stdout.strip()
    ev["video_payload_md5"] = [md5(src), md5(r["path"])]
    EV.setdefault("VID-080", {})[name] = ev
    assert diff == {} and mismatched_pkts == 0 and rel1 == rel2, ev
    assert ev["video_payload_md5"][0] == ev["video_payload_md5"][1] and ev["video_payload_md5"][0].startswith("MD5=")
    au, va = _ffprobe_dur(Path(r["path"]), "a:0"), _ffprobe_dur(Path(r["path"]), "v:0")
    ev["audio_minus_video_ms"] = round((au - va) * 1000, 3)
    assert abs(ev["audio_minus_video_ms"]) <= 1024 / SR * 1000 + 1e-6


def _ebur128(path):
    info = media.find_ffmpeg()
    r = subprocess.run([info.ffmpeg, "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=300)
    txt = r.stderr
    i = txt.rfind("Summary:")
    lufs = re.search(r"I:\s+(-?[\d.]+) LUFS", txt[i:])
    tp = re.search(r"Peak:\s+(-?[\d.]+) dBFS", txt[i:])
    return float(lufs.group(1)) if lufs else None, float(tp.group(1)) if tp else None


def test_vid081_dialogue_plus_music_mix(score30, tmp_path):
    src = FIX / "dialogue_like_030s.mp4"
    r = X.export_scored_video(src, score30, tmp_path, "mix.mkv", mix_original=True, audio_codec="flac", verify=False)
    out = decode_audio(r["path"], SR, 2)
    dlg = decode_audio(src, SR, 2)[: 30 * SR]
    peak = dbfs(np.abs(out).max())
    gain = r["mix_gain"]
    null = rms_db(out - (score30.audio + dlg) * gain)
    # dialogue untouched: (mix - music*gain) equals the source dialogue * gain
    dnull = rms_db((out - score30.audio * gain) - dlg * gain)
    mo_path = X.export_scored_video(src, score30, tmp_path, "mo61.mkv", mix_original=False, audio_codec="flac", verify=False)["path"]
    mo = decode_audio(mo_path, SR, 1)[:, 0]
    t = json.loads((FIX / "dialogue_like_030s.truth.json").read_text(encoding="utf-8"))
    corr = []
    for w0, w1 in t["audio"]["speech_like_burst_windows_s"]:
        if w1 - w0 > 0.5:
            sl = slice(int(w0 * SR), int(w1 * SR))
            corr.append(round(float(np.corrcoef(mo[sl], dlg[sl, 0])[0, 1]), 4))
    lufs, tp = _ebur128(r["path"])
    lufs_music, _ = _ebur128(X.export_scored_video(src, score30, tmp_path, "mo.mkv", mix_original=False, audio_codec="flac", verify=False)["path"])
    EV["VID-081"] = {"peak_dbfs": round(peak, 3), "ebur128_true_peak_dbfs": tp, "mix_gain": gain, "mix_vs_expected_null_dbfs": round(null, 1),
                     "dialogue_residual_after_removing_music_dbfs": round(dnull, 1),
                     "music_only_export_vs_dialogue_correlation_per_burst_window": corr, "max_abs_corr": max(abs(x) for x in corr), "integrated_lufs_mix": lufs,
                     "integrated_lufs_music_only": lufs_music, "loudness_target_defined": False,
                     "note": "no LUFS target is defined in the register/architecture; measured and reported only"}
    assert peak <= -1.0 + 1e-3 and null < -80 and dnull < -80 and max(abs(x) for x in corr) < 0.1


# ------------------------------------------------------------------------------------------- 082..086
def test_vid082_cuesheet_csv_json_roundtrip_schema(tmp_path):
    import csv
    import io
    cs = sheet30()
    out = X.export_cuesheet(cs, tmp_path)
    js = Path(out["json"]).read_text(encoding="utf-8")
    cv = Path(out["csv"]).read_text(encoding="utf-8")
    back_j, back_c = X.cuesheet_from_json(js), X.cuesheet_from_csv(cv)
    rows = list(csv.DictReader(io.StringIO(cv, newline="")))
    doc = json.loads(js)
    ev = {"csv_rows": len(rows), "cues": len(cs.cues), "hits": len(cs.hit_points),
          "rows_by_type": {t: [r["row_type"] for r in rows].count(t) for t in sorted({r["row_type"] for r in rows})},
          "json_top_keys": sorted(doc), "json_roundtrip_equal": back_j == cs, "csv_roundtrip_equal": back_c == cs}
    try:
        import jsonschema
        schema = {"type": "object", "required": ["format", "schema_version", "cuesheet"] if "cuesheet" in doc else list(doc)[:1]}
        jsonschema.validate(doc, schema)
        ev["jsonschema_minimal"] = "ok"
    except ImportError:
        ev["jsonschema_minimal"] = "jsonschema not installed; validation = pydantic strict CueSheet.model_validate"
    CueSheet.model_validate(doc.get("cuesheet", doc.get("cue_sheet", {})) if isinstance(doc, dict) and ("cuesheet" in doc or "cue_sheet" in doc) else back_j.model_dump(by_alias=True))
    EV["VID-082"] = ev
    assert ev["rows_by_type"]["cue"] == len(cs.cues) and ev["rows_by_type"]["hit"] == len(cs.hit_points)
    assert back_j == cs and back_c == cs


EDL_EVENT = re.compile(r"^(\d{3})\s+(\S+)\s+(\S+)\s+C\s+(\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d)$")


def _tc(s, nom):
    h, m, sec, f = map(int, s.split(":"))
    return ((h * 60 + m) * 60 + sec) * nom + f


@pytest.mark.parametrize("fps,nom", [("24/1", 24), ("25/1", 25), ("30/1", 30)])
def test_vid083_edl_parsed_independently(tmp_path, fps, nom):
    cs = sheet30(fps)
    r = X.export_edl(cs, tmp_path)
    lines = Path(r["path"]).read_text(encoding="utf-8").splitlines()
    ev, bad = [], []
    for ln in lines:
        m = EDL_EVENT.match(ln)
        if m:
            ev.append([_tc(m.group(i), nom) for i in (4, 5, 6, 7)])
        elif ln and not ln.startswith(("TITLE", "FCM", "*")):
            bad.append(ln)
    cues = sorted(cs.cues, key=lambda c: (c.start_us, c.idx))
    want = [[round(c.start_us * nom / 1e6), round(c.end_us * nom / 1e6)] for c in cues]
    got = [[e[2], e[3]] for e in ev]
    EV.setdefault("VID-083", {})[fps] = {"events": len(ev), "unparsed_lines": bad, "record_in_out_frames": got, "expected": want,
                                         "status": r["status"], "verified_in_nle": r["verified_in_nle"]}
    assert not bad and got == want and r["verified_in_nle"] is False


def test_vid084_fcpxml_structure_independent(tmp_path):
    cs = sheet30()
    r = X.export_fcpxml(cs, tmp_path)
    text = Path(r["path"]).read_text(encoding="utf-8")
    root = ET.fromstring(text.split("<!DOCTYPE fcpxml>", 1)[-1])      # independent re-parse (stdlib)
    fd = Fraction(root.find("./resources/format").get("frameDuration")[:-1])
    clips = root.findall(".//asset-clip")
    marks = root.findall(".//marker")
    got = [(Fraction(c.get("offset")[:-1]) / fd, Fraction(c.get("duration")[:-1]) / fd) for c in clips]
    want = [(Fraction(round(c.start_us * 25 / 1e6)), Fraction(round(c.end_us * 25 / 1e6) - round(c.start_us * 25 / 1e6))) for c in sorted(cs.cues, key=lambda c: c.start_us)]
    refs_ok = all(c.get("ref") in {e.get("id") for e in root.findall("./resources/*")} for c in clips)
    EV["VID-084"] = {"root": root.tag, "version": root.get("version"), "frame_duration": str(fd), "clips": len(clips), "markers": len(marks),
                     "clip_offsets_durations_frames": [[str(a), str(b)] for a, b in got], "refs_resolve": refs_ok,
                     "dtd_check": "no FCPXML DTD offline: structural validation (version, refs, whole-frame times, bounds)",
                     "structure_check": r["structure_check"], "verified_in_nle": r["verified_in_nle"]}
    assert root.tag == "fcpxml" and r["structure_check"]["ok"] and got == want and len(marks) == 3 and refs_ok


def test_vid085_otio_reads_and_reserialises_equal(tmp_path):
    import opentimelineio as otio
    cs = sheet30()
    r = X.export_otio(cs, tmp_path)
    tl = otio.adapters.read_from_file(r["path"])
    again = otio.adapters.read_from_file(r["path"]).to_json_string()
    clips = [c for t in tl.tracks for c in t if isinstance(c, otio.schema.Clip)]
    got = sorted((round(c.source_range.start_time.value), round(c.source_range.duration.value)) for c in clips)
    want = sorted((round(c.start_us * 25 / 1e6), round(c.end_us * 25 / 1e6) - round(c.start_us * 25 / 1e6)) for c in cs.cues)
    markers = sum(len(c.markers) for c in clips)
    EV["VID-085"] = {"otio_version": otio.__version__, "tracks": len(tl.tracks), "clips": len(clips), "markers": markers,
                     "reserialise_equal": tl.to_json_string() == again, "clip_start_dur_frames": got, "expected": want,
                     "round_trip_equal_reported": r["round_trip_equal"], "verified_in_nle": r["verified_in_nle"]}
    assert tl.to_json_string() == again and got == want and markers == 3 and r["round_trip_equal"]


def test_vid086_ai_metadata_ffprobe_and_toggle(score30, tmp_path):
    info = media.find_ffmpeg()
    def tags(p):
        o = subprocess.run([info.ffprobe, "-v", "error", "-show_entries", "format_tags", "-of", "json", str(p)], capture_output=True, text=True)
        return {k.lower(): v for k, v in json.loads(o.stdout).get("format", {}).get("tags", {}).items()}
    ev = {}
    for fmt in ("wav", "flac"):
        on = X.export_audio(score30.audio, SR, tmp_path, f"on.{fmt}", fmt, meta=X.ExportMeta("t", ai_tag=True))
        off = X.export_audio(score30.audio, SR, tmp_path, f"off.{fmt}", fmt, meta=X.ExportMeta("t", ai_tag=False))
        ev[fmt] = {"tags_on": tags(on["path"]), "tags_off": tags(off["path"])}
        assert "ai-generated" in json.dumps(ev[fmt]["tags_on"]).lower() and "ai-generated" not in json.dumps(ev[fmt]["tags_off"]).lower()
    src = FIX / "noaudio_015s.mp4"
    sc = render_cuesheet(_one_cue_sheet(15.0), {"c1": (noise_bed(18, 0.1), SR)}, settings=RenderSettings(channels=2), duration_s=15.0)
    on = X.export_scored_video(src, sc, tmp_path, "v_on.mp4", meta=X.ExportMeta("t", ai_tag=True), verify=False)
    off = X.export_scored_video(src, sc, tmp_path, "v_off.mp4", meta=X.ExportMeta("t", ai_tag=False), verify=False)
    ev["mp4"] = {"tags_on": tags(on["path"]), "tags_off": tags(off["path"])}
    assert "ai-generated" in json.dumps(ev["mp4"]["tags_on"]).lower() and "ai-generated" not in json.dumps(ev["mp4"]["tags_off"]).lower()
    EV["VID-086"] = ev
