"""WP-07 tests: offline render to exact video duration, audio/stem/video exports, cue sheets, EDL/FCPXML/OTIO.

FIXTURE NOTICE: video clips are synthetic (qa/fixtures/vid, labelled FIXTURE) and the 'music' is a synthetic click
track. These tests prove timing/format handling only; they are NOT evidence of AI music quality, they were NOT run in
any NLE, and no VID row is marked PASS by them. Tests marked ffmpeg need the project ffmpeg (media.find_ffmpeg).
"""
from __future__ import annotations

import json
import re
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from app.l23.errors import ErrorCode, L23Error
from app.video_score import export as X
from app.video_score import media
from app.video_score.models import Cue, CueSheet, HitPoint
from app.video_score.render import (ScoreRender, cue_stems, decode_audio, mix_dialogue_and_music, render_cuesheet,
                                    video_duration_s)
from app.video_score.sync.render_plan import RenderSettings

from .test_wp06_synth import SR, click_track

ROOT = Path(__file__).resolve().parents[4]
FIX = ROOT / "qa" / "fixtures" / "vid"


def _have_ffmpeg() -> bool:
    try:
        media.find_ffmpeg()
        return True
    except media.MediaError:
        return False


needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason="project ffmpeg not found (see media.find_ffmpeg)")
needs_fixture = pytest.mark.skipif(not (FIX / "dialogue_like_030s.mp4").exists(), reason="FIXTURE clips not generated")


def truth(name):
    return json.loads((FIX / f"{name}.truth.json").read_text(encoding="utf-8"))


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def sheet(dur_s=30.0, fps="25/1") -> CueSheet:
    cues = [Cue(id="c1", idx=0, start_us=0, end_us=int(12e6), title="Opening", role="intro"),
            Cue(id="c2", idx=1, start_us=int(11e6), end_us=int(dur_s * 1e6), title="Chase", role="climax", key="Am",
                tempo_bpm=120.0, seed=7)]
    hits = [HitPoint(id="h1", cue_id="c1", target_us=int(3.8e6), kind="cut", weight=0.8),
            HitPoint(id="h2", cue_id="c2", target_us=int(16.72e6), kind="cut", weight=0.8),
            HitPoint(id="h3", cue_id="c2", target_us=int(20.92e6), kind="impact", weight=0.9)]
    return CueSheet(video_id="vid-fixture", duration_us=int(dur_s * 1e6), fps=fps, cues=cues, hit_points=hits)


@pytest.fixture(scope="module")
def rendered() -> ScoreRender:
    cs = sheet()
    takes = {"c1": (click_track(120, 32.0), SR), "c2": (click_track(120, 32.0), SR)}
    return render_cuesheet(cs, takes, settings=RenderSettings(channels=2, fps="25/1", mode="scene_sync"))


@pytest.fixture(scope="module")
def ducked() -> ScoreRender:
    cs = sheet()
    regions = [tuple(w) for w in truth("dialogue_like_030s")["audio"]["speech_like_burst_windows_s"]]
    takes = {"c1": (click_track(120, 32.0), SR), "c2": (click_track(120, 32.0), SR)}
    return render_cuesheet(cs, takes, settings=RenderSettings(channels=2, fps="25/1", mode="scene_sync"),
                           dialogue_regions=regions)


# ----------------------------------------------------------------------------- pure (no ffmpeg) tests

def test_render_exact_duration_and_report(rendered):
    assert rendered.audio.shape == (30 * SR, 2)
    assert rendered.duration_s == 30.0 and rendered.report.duration["error_samples"] == 0
    assert np.isfinite(rendered.audio).all() and np.max(np.abs(rendered.audio)) <= 0.98 + 1e-9
    assert rendered.used_cues == ["c1", "c2"] and len(rendered.report.hits) == 3


def test_render_requires_duration_and_takes():
    cs = sheet()
    with pytest.raises(media.MediaError):
        render_cuesheet(cs, {})
    cs0 = cs.model_copy(update={"duration_us": 0})
    with pytest.raises(media.MediaError):
        render_cuesheet(cs0, {"c1": (click_track(120, 5.0), SR)})


def test_stems_sum_to_mix_and_hold_no_dialogue(ducked):
    stems = cue_stems(ducked)
    assert [s[0] for s in stems] == ["c1", "c2"]
    total = sum(s[1] for s in stems)
    resid = db(rms(total - ducked.audio))
    assert resid < -120, resid                       # telescoping weights: exact to float precision (>> -60 dBFS needed)
    # the stems are music only: ducked mix contains no dialogue, so mixing dialogue must not be reproduced by stems
    dlg = np.zeros_like(ducked.audio)
    dlg[SR:2 * SR, :] = 0.3
    mixed = mix_dialogue_and_music(ducked.audio, dlg).audio
    assert db(rms((total - mixed)[SR:2 * SR])) > -40  # the stems do not contain the dialogue


def test_mix_peak_protection_and_dialogue_untouched():
    m = np.full((SR, 2), 0.7)
    d = np.full((SR, 2), 0.6)
    r = mix_dialogue_and_music(m, d)
    assert r.peak_dbfs <= -1.0 + 1e-9 and 0 < r.gain < 1
    r2 = mix_dialogue_and_music(m * 0.1, d * 0.5)
    assert r2.gain == 1.0 and np.allclose(r2.audio - m * 0.1, d * 0.5, atol=1e-15)


def test_ducking_depth_in_mix_regions(rendered, ducked):
    w = truth("dialogue_like_030s")["audio"]["speech_like_burst_windows_s"][2]      # a burst window well inside
    a, b = int((w[0] + 0.3) * SR), int((w[1] - 0.05) * SR)
    drop = db(rms(ducked.audio[a:b])) - db(rms(rendered.audio[a:b]))
    assert -11.0 <= drop <= -7.0, drop                                                # 9 dB depth, within the WP-06 envelope


@pytest.mark.parametrize("bad", ["../x.wav", "..\\x.wav", "a/b.wav", "a\\b.wav", "C:\\x.wav", "/abs.wav", "x..wav", ".hidden",
                                 "", "x.wav ", "x.wav.", "bad:name.wav", "con\x00.wav"])
def test_path_traversal_rejected(tmp_path, bad):
    with pytest.raises(media.MediaError) as e:
        X.safe_out_path(tmp_path, bad)
    assert e.value.reason == "PATH_DENIED"
    with pytest.raises(media.MediaError):
        X.export_edl(sheet(), tmp_path, bad)
    assert not list(tmp_path.parent.glob("x.wav"))


def test_cuesheet_json_and_csv_round_trip(tmp_path):
    cs = sheet()
    cues = list(cs.cues)
    cues[0] = cues[0].model_copy(update={"title": '=HYPERLINK("http://x")', "key": "", "prompt": "line1\nline2, \"q\"",
                                         "lyrics": "'quoted", "instruments": ["strings", "brass"], "vocal": True})
    cs = cs.model_copy(update={"cues": cues, "global_": {"a": 1, "b": [1, 2]}, "target_curve_ref": "curve-1"})
    cs = CueSheet.model_validate(cs.model_dump(by_alias=True))
    csv_text, js = X.cuesheet_to_csv(cs), X.cuesheet_to_json(cs)
    assert X.cuesheet_from_csv(csv_text) == cs
    assert X.cuesheet_from_json(js) == cs
    import csv, io
    parsed = list(csv.DictReader(io.StringIO(csv_text, newline="")))
    assert [r["row_type"] for r in parsed].count("cue") == 2 and [r["row_type"] for r in parsed].count("hit") == 3
    assert parsed[1]["title"].startswith("'=")                       # formula neutralised for spreadsheet apps
    out = X.export_cuesheet(cs, tmp_path)
    assert Path(out["json"]).read_bytes().decode("utf-8") == js
    with pytest.raises(Exception):
        X.cuesheet_from_json(js.replace('"duration_us": 30000000', '"duration_us": "x"'))
    with pytest.raises(media.MediaError):
        X.cuesheet_from_json('{"format": "other"}')


EDL_EVENT = re.compile(r"^(\d{3})\s+(\S+)\s+(\S+)\s+C\s+(\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d) (\d\d:\d\d:\d\d:\d\d)$")


def _tc(s, nom):
    h, m, sec, f = map(int, s.split(":"))
    return ((h * 60 + m) * 60 + sec) * nom + f


@pytest.mark.parametrize("fps,nom", [("24/1", 24), ("25/1", 25), ("30/1", 30)])
def test_edl_independent_parse_matches_cue_times(tmp_path, fps, nom):
    cs = sheet(fps=fps)
    r = X.export_edl(cs, tmp_path)
    assert r["verified_in_nle"] is False and "unverified" in r["status"]
    lines = Path(r["path"]).read_bytes().decode("utf-8").split("\r\n")
    assert lines[0].startswith("TITLE:") and lines[1] == "FCM: NON-DROP FRAME"
    events = [EDL_EVENT.match(ln) for ln in lines if re.match(r"^\d{3} ", ln)]
    assert len(events) == 2 and all(events)
    for ev, c in zip(events, sorted(cs.cues, key=lambda c: c.start_us)):
        assert _tc(ev.group(6), nom) == round(c.start_us / 1e6 * nom) and _tc(ev.group(7), nom) == round(c.end_us / 1e6 * nom)
    locs = [ln for ln in lines if ln.startswith("* LOC:")]
    assert len(locs) == 3 and _tc(locs[0].split()[2], nom) == round(3.8 * nom)


def test_fcpxml_structure_and_times(tmp_path):
    cs = sheet()
    r = X.export_fcpxml(cs, tmp_path)
    assert r["structure_check"]["ok"] and r["structure_check"]["clips"] == 2 and r["structure_check"]["markers"] == 3
    assert r["verified_in_nle"] is False
    text = Path(r["path"]).read_text(encoding="utf-8")
    assert "<!DOCTYPE fcpxml>" in text and "/" not in re.findall(r'src="([^"]*)"', text)[0]      # relative media name only
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text.split("<!DOCTYPE fcpxml>", 1)[1])
    clips = root.findall(".//asset-clip")
    assert {c.get("lane") for c in clips} == {"-1", "-2"}                                       # the cues overlap by 1 s
    off = [Fraction(c.get("offset")[:-1]) for c in clips]
    assert off == [Fraction(0), Fraction(11)]
    bad = text.replace('duration="1/25s"', 'duration="1/50s"', 1)
    assert not X.validate_fcpxml(bad)["ok"]
    assert not X.validate_fcpxml(text.replace('ref="r2"', 'ref="r9"', 1))["ok"]


def test_otio_round_trip_and_times(tmp_path):
    import opentimelineio as otio
    cs = sheet()
    r = X.export_otio(cs, tmp_path)
    assert r["round_trip_equal"] is True and r["verified_in_nle"] is False
    tl = otio.adapters.read_from_file(r["path"])
    assert tl.to_json_string() == X.cuesheet_to_otio(cs).to_json_string()
    assert len(tl.tracks) == 2
    c2 = [c for t in tl.tracks for c in t.find_clips() if c.name == "Chase"][0]
    assert c2.source_range.start_time.to_seconds() == pytest.approx(11.0) and c2.source_range.duration.rate == 25
    assert [m.marked_range.start_time.to_seconds() for m in c2.markers] == [pytest.approx(16.72, abs=0.02), pytest.approx(20.92, abs=0.02)]


def test_rights_gate_blocks_before_write_and_audit_has_no_paths(tmp_path):
    def deny(action):
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "attestation required")
    cs = sheet()
    with pytest.raises(L23Error) as e:
        X.export_edl(cs, tmp_path, hooks=X.Hooks(gate=deny))
    assert e.value.code == ErrorCode.RIGHTS_REQUIRED and list(tmp_path.iterdir()) == []
    events = []
    X.export_edl(cs, tmp_path, hooks=X.Hooks(gate=lambda a: None, audit=events.append))
    assert events == [{"action": "export.edl", "events": 2}]
    assert str(tmp_path) not in json.dumps(events)


def _fake_info(real, drop):
    return media.FFmpegInfo(real.ffmpeg, real.ffprobe, real.source, real.version, real.license,
                            frozenset(real.encoders - {drop}), real.filters)


@needs_ffmpeg
def test_unavailable_encoder_reported_honestly_and_no_fallback(tmp_path, monkeypatch):
    real = media.find_ffmpeg()
    monkeypatch.setattr(media, "find_ffmpeg", lambda: _fake_info(real, "libmp3lame"))
    caps = X.export_capabilities()
    assert caps["formats"]["mp3"]["available"] is False and "libmp3lame" in caps["formats"]["mp3"]["reason"]
    assert caps["formats"]["wav"]["available"] and caps["formats"]["flac"]["available"]
    with pytest.raises(media.MediaError) as e:
        X.export_audio(np.zeros((SR, 1)), SR, tmp_path, "a.mp3", "mp3")
    assert e.value.reason == "ENCODER_UNAVAILABLE" and list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- ffmpeg tests (real ffmpeg, real files)

def _read_wav24(p: Path):
    with wave.open(str(p), "rb") as w:
        n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = np.frombuffer(w.readframes(n), dtype=np.uint8).reshape(-1, sw)
        ints = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16))
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        return ints.reshape(-1, ch).astype(np.float64) / 8388608.0, w.getframerate()


def _tags(p: Path) -> dict:
    d = media.ffprobe_json(p, ["-show_entries", "format_tags"])
    return {k.lower(): v for k, v in d.get("format", {}).get("tags", {}).items()}


@needs_ffmpeg
def test_wav_flac_identical_mp3_exact_duration_and_metadata(rendered, tmp_path):
    caps = X.export_capabilities()
    audio = rendered.audio
    w = X.export_audio(audio, SR, tmp_path, "m.wav", "wav", meta=X.ExportMeta("Fixture score"))
    f = X.export_audio(audio, SR, tmp_path, "m.flac", "flac", meta=X.ExportMeta("Fixture score"))
    assert w["samples"] == f["samples"] == 30 * SR
    wa, _ = _read_wav24(Path(w["path"]))
    fa = decode_audio(f["path"], SR, 2)
    q = np.rint(np.clip(audio, -1, 1) * 8388607.0) / 8388608.0
    assert wa.shape == (30 * SR, 2) and fa.shape == (30 * SR, 2)
    assert np.max(np.abs(wa - q)) < 1e-9
    assert np.max(np.abs(fa - wa)) < 2e-7                      # float32 pipe is the only difference: WAV and FLAC are bit-identical PCM
    for r in (w, f):
        t = _tags(Path(r["path"]))
        assert t["title"] == "Fixture score" and "AI-generated music" in t["comment"] and ("L23" in t.get("software", "") or r["format"] == "wav")   # WAV ISFT is written by ffmpeg itself (Lavf); the comment names L23
    if caps["formats"]["mp3"]["available"]:
        m = X.export_audio(audio, SR, tmp_path, "m.mp3", "mp3")
        dec = decode_audio(m["path"], SR, 2)
        assert abs(dec.shape[0] - 30 * SR) <= 1152, dec.shape            # within one MP3 frame (encoder padding)
        assert "AI-generated music" in _tags(Path(m["path"]))["comment"]
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(".") or p.suffix == ".part"]


@needs_ffmpeg
def test_ai_tag_toggle_removes_statement(tmp_path):
    a = np.zeros((SR, 1))
    r = X.export_audio(a, SR, tmp_path, "n.flac", "flac", meta=X.ExportMeta("t", ai_tag=False))
    t = _tags(Path(r["path"]))
    assert "comment" not in t and t["title"] == "t"
    bad = X.export_audio(a, SR, tmp_path, "p.flac", "flac", meta=X.ExportMeta("x\nforged=1"))
    assert "\n" not in _tags(Path(bad["path"]))["title"]
    with pytest.raises(media.MediaError):
        X.export_audio(a, SR, tmp_path, "p.wav", "flac")             # extension must match the format


@needs_ffmpeg
def test_stem_export_files_sum_to_merged(ducked, tmp_path):
    r = X.export_stems(ducked, tmp_path)
    assert len(r["stems"]) == 2 and r["merged"]["samples"] == 30 * SR
    parts = [_read_wav24(Path(s["path"]))[0] for s in r["stems"]]
    merged = _read_wav24(Path(r["merged"]["path"]))[0]
    assert db(rms(sum(parts) - merged)) < -60                              # VID-079 threshold, 24-bit quantisation only
    assert all(p.shape == merged.shape for p in parts)
    assert all("stem" in _tags(Path(s["path"]))["title"] for s in r["stems"])


@needs_ffmpeg
@needs_fixture
def test_scored_video_stream_copy_and_durations(rendered, tmp_path):
    src = FIX / "noaudio_015s.mp4"
    cs = sheet(15.0)
    sc = render_cuesheet(cs.model_copy(update={"cues": [cs.cues[0].model_copy(update={"end_us": int(15e6)})], "hit_points": []}),
                         {"c1": (click_track(120, 17.0), SR)}, settings=RenderSettings(channels=2, fps="25/1"))
    assert abs(video_duration_s(src) - 15.0) < 0.05
    r = X.export_scored_video(src, sc, tmp_path, "scored.mp4", meta=X.ExportMeta("Fixture"))
    assert all(r["video_identical"].values()), r["video_identical"]        # w/h/fps/frames/pts identical, stream copy
    assert r["video_pts_max_diff_ms"] == 0.0
    assert abs(r["av_sync"]["duration_delta_ms"]) <= 1000 * 1024 / SR + 1e-6  # <= 1 AAC frame
    assert "AI-generated music" in _tags(Path(r["path"]))["comment"]
    assert r["dialogue_source"] == "not_used"
    # rights gate blocks the mux before any file exists
    def deny(a):
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "no")
    with pytest.raises(L23Error):
        X.export_scored_video(src, sc, tmp_path, "blocked.mp4", hooks=X.Hooks(gate=deny))
    assert not (tmp_path / "blocked.mp4").exists()
    with pytest.raises(media.MediaError):
        X.export_scored_video(src, sc, tmp_path, "../esc.mp4")


@needs_ffmpeg
@needs_fixture
def test_av_offset_measured_on_click_for_aac_and_lossless(tmp_path, capsys):
    """A click rendered at exactly 2.000 s; the offset is MEASURED on the muxed files (not assumed)."""
    n = 15 * SR
    y = np.zeros((n, 2))
    t = np.arange(int(0.01 * SR)) / SR
    y[2 * SR:2 * SR + len(t), :] = (0.8 * np.sin(2 * np.pi * 1500 * t) * np.exp(-t * 400))[:, None]
    sc = ScoreRender(y, SR, 15.0, None, [], [], [])
    out = {}
    for codec, name in (("aac", "s.mp4"), ("flac", "s.mkv")):
        r = X.export_scored_video(FIX / "clip_015s.mp4", sc, tmp_path, name, audio_codec=codec, verify=True)
        m = X.measure_av_sync(r["path"], expected_onset_s=2.0)
        out[codec] = (m["onset_error_ms"], r["av_sync"]["start_delta_ms"])
        assert abs(m["onset_error_ms"]) <= 40.0 / 2                      # well inside half a video frame (20 ms @ 25 fps)
        assert abs(r["av_sync"]["start_delta_ms"]) <= 25.0
    assert abs(out["flac"][0]) <= 1.0                                   # lossless path: sample-accurate (1 ms bound)
    with capsys.disabled():
        print(f"\nWP07 measured A/V offset (onset error ms, container start delta ms): aac {out['aac']} flac {out['flac']}")


@needs_ffmpeg
@needs_fixture
def test_dialogue_plus_music_mix_null_test_and_peak(ducked, tmp_path):
    src = FIX / "dialogue_like_030s.mp4"
    r = X.export_scored_video(src, ducked, tmp_path, "mix.mkv", mix_original=True, audio_codec="flac", verify=False)
    assert r["dialogue_source"] == "original" and r["mix_peak_dbfs"] <= -1.0 + 1e-6
    out = decode_audio(r["path"], SR, 2)
    dlg = decode_audio(src, SR, 2)
    assert out.shape[0] == 30 * SR
    assert np.max(np.abs(out)) <= 10 ** (-1 / 20) + 1e-4                      # peak <= -1 dBFS on the written file
    expect = (ducked.audio + dlg[: 30 * SR]) * r["mix_gain"]
    assert db(rms(out - expect)) < -80, db(rms(out - expect))                 # 24-bit lossless path: float null test
    if r["mix_gain"] == 1.0:                                                   # dialogue untouched: out - music == source dialogue
        assert db(rms((out - ducked.audio) - dlg[: 30 * SR])) < -80
    # music-only export carries no dialogue: correlate with the source audio in a burst window
    r2 = X.export_scored_video(src, ducked, tmp_path, "musiconly.mkv", mix_original=False, audio_codec="flac", verify=False)
    mo = decode_audio(r2["path"], SR, 1)[:, 0]
    d1 = dlg[:, 0]
    a, b = int(1.0 * SR), int(2.8 * SR)
    cc = np.corrcoef(mo[a:b], d1[a:b])[0, 1]
    assert abs(cc) < 0.1, cc


@needs_ffmpeg
@needs_fixture
def test_mix_original_with_no_audio_source_reports_none(rendered, tmp_path):
    cs = sheet(15.0)
    sc = render_cuesheet(cs.model_copy(update={"cues": [cs.cues[0].model_copy(update={"end_us": int(15e6)})], "hit_points": []}),
                         {"c1": (click_track(120, 17.0), SR)}, settings=RenderSettings(channels=2, fps="25/1"))
    r = X.export_scored_video(FIX / "noaudio_015s.mp4", sc, tmp_path, "x.mp4", mix_original=True, verify=False)
    assert r["dialogue_source"] == "none"


@needs_ffmpeg
def test_capabilities_report_project_ffmpeg():
    caps = X.export_capabilities()
    info = media.find_ffmpeg()
    assert caps["license"] == info.license and caps["formats"]["wav"]["available"] == info.has_encoder("pcm_s24le")
    for f, enc in (("flac", "flac"), ("mp3", "libmp3lame")):
        assert caps["formats"][f]["available"] == info.has_encoder(enc)
        assert caps["formats"][f]["available"] or caps["formats"][f]["reason"]
    assert caps["scored_video"]["video"] == "stream copy"
