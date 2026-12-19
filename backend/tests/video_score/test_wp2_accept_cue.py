"""WP2 acceptance (VID-028..035): cue sheet drafting checked against FIXTURE ground truth.

Ground truth comes ONLY from `qa/fixtures/vid/*.truth.json` (synthetic FFmpeg fixtures made by
scripts/make_vid_fixtures.py: label FIXTURE, never real footage). The expectations below are computed from those
truth files with plain Python, not by calling the code under test. No GPU, no AI.
"""
from __future__ import annotations

import copy
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

from app.l23 import ErrorCode, L23Error  # noqa: E402
from app.video_score import cuesheet as cs  # noqa: E402
from app.video_score.models import ProjectSettings  # noqa: E402

FIX = Path(__file__).resolve().parents[4] / "qa" / "fixtures" / "vid"
CLIPS = ["clip_015s", "clip_030s", "clip_040s", "clip_060s", "clip_180s", "mixed_cut_fade_030s"]


def truth(name):
    t = json.loads((FIX / f"{name}.truth.json").read_text("utf-8"))
    assert t["label"] == "FIXTURE" and t["real_footage"] is False and t["ai_output"] is False
    return t


def fixture_scenes(t):
    """Scenes straight from the truth file (frame -> exact microseconds), independent of the analyser."""
    fps = Fraction(t["fps"])
    us = lambda f: int(Fraction(f) / fps * 1_000_000)  # noqa: E731
    out = []
    for s in t["scenes"]:
        out.append({"id": f"sc{s['index']}", "video_id": "v", "idx": s["index"], "start_us": us(s["start_frame"]),
                    "end_us": us(s["end_frame_exclusive"]), "boundary_type": {"start": "start", "cut": "cut"}.get(
                        s["entered_by"], "fade"), "boundary_conf": 0.9, "motion_mean": 0.3, "motion_peak": 0.5})
    return out


def curve_for(t, hz=10):
    n = int(t["duration_s"] * hz)
    return [0.2 + 0.7 * (1.0 if n * 0.55 <= i < n * 0.7 else 0.0) for i in range(n)]      # climax 55..70 %


def draft(name, mode, **kw):
    t = truth(name)
    sc = fixture_scenes(t)
    dur = int(round(t["duration_s"] * 1e6))
    st = kw.pop("settings", None) or ProjectSettings()
    sheet, rep = cs.draft_cuesheet("v", dur, f"{Fraction(t['fps']).numerator}/{Fraction(t['fps']).denominator}", sc,
                                   st, mode, curve=curve_for(t), **kw)
    return t, sc, sheet, rep, dur


@pytest.mark.parametrize("name", CLIPS)
@pytest.mark.parametrize("mode", ["emotional", "scene_sync", "precision"])
def test_vid028_draft_covers_duration_without_gaps_and_maps_every_scene(name, mode):
    t, sc, sheet, rep, dur = draft(name, mode, prompt="warm cinematic score")
    cues = sorted(sheet.cues, key=lambda c: c.start_us)
    assert cues[0].start_us == 0 and cues[-1].end_us == dur
    assert all(a.end_us == b.start_us for a, b in zip(cues, cues[1:]))          # no gap, no overlap
    mapped = [s for c in cues for s in c.scene_ids]
    assert sorted(mapped) == sorted(s["id"] for s in sc) and len(mapped) == len(set(mapped))
    assert rep["unmapped_scenes"] == []
    cs.validate_cuesheet(sheet, mode, scenes=sc, require_coverage=True)           # schema validates


def test_vid029_emotional_15s_ad_has_at_most_3_cues_and_2_hits_climax_and_ending():
    t, sc, sheet, rep, dur = draft("clip_015s", "emotional")
    assert len(sheet.cues) <= 3
    assert len(sheet.hit_points) <= 2 and sorted(h.kind for h in sheet.hit_points) == ["climax", "ending"]
    ending = next(h for h in sheet.hit_points if h.kind == "ending")
    assert abs(ending.target_us - dur) <= 1_000_000
    climax = next(h for h in sheet.hit_points if h.kind == "climax")
    assert 0.55 * dur <= climax.target_us <= 0.70 * dur + 100_000                 # truth: climax curve window 55-70 %


@pytest.mark.parametrize("name", ["clip_015s", "clip_030s", "clip_040s", "mixed_cut_fade_030s"])
def test_vid030_scene_sync_hits_for_all_heavy_cuts_and_cue_boundaries_on_scene_boundaries(name):
    t, sc, sheet, rep, dur = draft(name, "scene_sync", settings=ProjectSettings(sync_strength=0.5))
    truth_cuts_us = {int(round(c * 1e6)) for c in t["hard_cut_times_s"]}
    hit_us = {h.target_us for h in sheet.hit_points if h.kind in ("cut", "climax")}
    assert truth_cuts_us <= hit_us                                               # every ground-truth cut is a hit
    starts = {s["start_us"] for s in sc}
    assert {c.start_us for c in sheet.cues} - {0} <= starts                      # cue boundaries sit on scene starts
    for h in sheet.hit_points:
        if h.kind == "cut":
            assert 0.0 <= h.weight <= 1.0


@pytest.mark.parametrize("name", ["clip_015s", "clip_030s", "clip_060s", "mixed_cut_fade_030s"])
def test_vid031_precision_hit_count_equals_boundaries_plus_manual_accents_with_tolerance(name):
    t = truth(name)
    marks = [{"t_us": int(t["duration_s"] * 0.31 * 1e6), "weight": 0.8}, {"t_us": int(t["duration_s"] * 0.83 * 1e6)}]
    _, sc, sheet, rep, dur = draft(name, "precision", markers=marks)
    boundaries = len(sc) - 1                      # every scene boundary of the truth (cuts, fades, dissolves)
    assert len(sheet.hit_points) == boundaries + len(marks)
    frame_ms = 1000.0 * Fraction(t["fps"]).denominator / Fraction(t["fps"]).numerator
    assert all(h.tolerance_ms > 0 for h in sheet.hit_points)
    assert {h.tolerance_ms for h in sheet.hit_points} == {int(round(frame_ms))}   # one frame at the fixture fps
    assert sum(1 for h in sheet.hit_points if h.kind == "accent") >= len(marks)


MATRIX = [(g, m, ins, tempo, intensity) for g in ("orchestral", "electronic", "ambient") for m in ("dark", "hopeful")
          for ins, tempo, intensity in ((["cello"], None, 0.3), (["synth", "drums"], 96.0, 0.8))][:12]


@pytest.mark.parametrize("genre,mood,ins,tempo,intensity", MATRIX)
def test_vid032_every_creative_setting_reaches_prompt_and_metadata(genre, mood, ins, tempo, intensity):
    assert len(MATRIX) == 12
    st = ProjectSettings(genre=genre, mood=mood, instruments=ins, tempo_bpm=tempo, intensity=intensity,
                         reference_traits=["slow pulse"])
    t, sc, sheet, rep, dur = draft("clip_040s", "scene_sync", settings=st, prompt="tense chase")
    assert sheet.cues
    for cue in sheet.cues:
        for word in (genre, mood, *ins, "slow pulse", "tense chase", "instrumental"):
            assert word in cue.prompt
        assert cue.instruments == ins
        if tempo is not None:
            assert cue.tempo_bpm == tempo                                          # tempo/bpm field equals setting
        ctl = cs.map_controls(st, cue)
        assert ctl["bpm"] == int(round(cue.tempo_bpm)) and genre in ctl["caption"] and mood in ctl["caption"]
    assert sheet.global_.get("genre", genre) == genre


def test_vid032_intensity_setting_changes_the_draft():
    lo = draft("clip_040s", "scene_sync", settings=ProjectSettings(intensity=0.1))[2]
    hi = draft("clip_040s", "scene_sync", settings=ProjectSettings(intensity=0.9))[2]
    assert lo.to_json() != hi.to_json()


def _bad_codes(sheet, mode, sc):
    d = sheet.model_dump(by_alias=True)
    muts = {}
    o = copy.deepcopy(d)
    o["cues"][1]["start_us"] = o["cues"][0]["end_us"] - 500_000
    muts["overlap"] = o
    n = copy.deepcopy(d)
    n["cues"][0]["start_us"] = -1
    muts["negative"] = n
    out = copy.deepcopy(d)
    out["cues"][-1]["end_us"] = d["duration_us"] + 1
    muts["outside"] = out
    u = copy.deepcopy(d)
    u["cues"][0]["surprise"] = 1
    muts["unknown_field"] = u
    h = copy.deepcopy(d)
    h["hit_points"][0]["target_us"] = d["duration_us"] + 5_000_000
    muts["hit_outside"] = h
    res = {}
    for k, v in muts.items():
        with pytest.raises(L23Error) as ei:
            cs.validate_cuesheet(v, mode, scenes=sc)
        res[k] = ei.value.code
    return res


@pytest.mark.parametrize("mode", ["scene_sync", "precision"])
def test_vid033_invalid_sheets_are_rejected_with_invalid_input(mode):
    t, sc, sheet, rep, dur = draft("clip_060s", mode)
    assert len(sheet.cues) >= 2
    codes = _bad_codes(sheet, mode, sc)
    assert set(codes.values()) == {ErrorCode.INVALID_INPUT}, codes


def test_vid034_llm_off_is_deterministic_and_llm_output_validates_or_falls_back():
    a = draft("clip_040s", "scene_sync")[2]
    b = draft("clip_040s", "scene_sync")[2]
    assert a.to_json() == b.to_json()                                              # LLM off: deterministic
    good, rep = draft("clip_040s", "scene_sync", llm=lambda ctx: [{"idx": 0, "title": "Opening swell"}])[2:4]
    assert rep["llm"] == "used" and good.cues[0].title == "Opening swell"
    cs.validate_cuesheet(good, "scene_sync", scenes=fixture_scenes(truth("clip_040s")))      # still schema valid
    for bad in (lambda ctx: "garbage", lambda ctx: [{"idx": 99}], lambda ctx: 1 / 0):
        s, rep = draft("clip_040s", "scene_sync", llm=bad)[2:4]
        assert rep["llm"] == "fallback_deterministic" and s.to_json() == a.to_json()
    # a wrongly typed title is ignored (not applied): the result is still schema-valid and equals the deterministic draft
    s, rep = draft("clip_040s", "scene_sync", llm=lambda ctx: [{"idx": 0, "title": 5}])[2:4]
    assert s.to_json() == a.to_json()


def test_vid035_reference_traits_are_text_only_and_artist_names_warn():
    st = ProjectSettings(reference_traits=["slow pulse", "brushed snare"])
    sheet, rep = draft("clip_030s", "scene_sync", settings=st, prompt="warm strings")[2:4]
    dumped = json.dumps(sheet.model_dump(by_alias=True))
    assert "src_audio" not in dumped and "reference_audio" not in dumped
    assert rep["warnings"] == []
    for c in sheet.cues:
        assert "slow pulse" in c.prompt
        assert "src_audio" not in cs.map_controls(st, c)
    _, rep2 = draft("clip_030s", "scene_sync", settings=st, prompt="in the style of Hans Zimmer")[2:4]
    assert {w["code"] for w in rep2["warnings"]} >= {"named_reference"}
