"""Owner decisions 2026-12-19 (docs/OWNER_DECISIONS_2026-12-19.md): defaults and the VID-117 / VID-119 behaviours.
Synthetic scene data only; nothing here is AI output."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

from app.video_score import acceptance_metrics as AM, cuesheet as cs, generate as gen, loudness as LD, planner as pl  # noqa: E402
from app.video_score.models import CueSheet, Cue, ProjectSettings  # noqa: E402


def test_recorded_default_switches():
    assert (LD.LOUDNESS_MODE, LD.TARGET_LUFS, LD.TOLERANCE_LU, LD.PEAK_CEILING_DB) == ("absolute_lufs", -16.0, 1.0, -1.0)
    assert AM.P95_QUANTITY == "anchored" and AM.SINGLE_ARC_INTERPRETATION == "one_cue"
    r = {"hits": [{"id": "a", "kind": "cut", "status": "HONOURED", "error_ms": 1.0},
                  {"id": "b", "kind": "cut", "status": "NO_ANCHOR", "error_ms": 200.0}]}
    ev = AM.evaluate_scene_sync_p95(r)
    assert ev["selected_quantity"] == "anchored" and ev["selected_passes"] is True
    assert ev["all_quantities"]["all_measured"]["passes"] is False and ev["coverage"] == 0.5      # never hidden
    assert AM.evaluate_long_form(r)["all_quantities"]["all_measured"]["p95"] > 150 and AM.evaluate_long_form(r)["hits_total"] == 2


def _offsets(info, bpm):
    beat = 60_000_000 / bpm
    return [min((i["join_us"] / beat) % 1.0, 1 - (i["join_us"] / beat) % 1.0) * beat / 1000 for i in info]


@pytest.mark.parametrize("bpm", [60, 83, 85, 120])
def test_scene_cut_joins_snap_to_beat_and_stay_near_the_cut(bpm):
    cuts = [19_700_000, 41_300_000]
    parts, info = pl.split_cue_ex(0, 60_000_000, bpm, 20.0, beat_confidence=0.77, scene_cuts_us=cuts)
    assert len(parts) == 3 and len(info) == 2
    assert all(o <= 1.0 for o in _offsets(info, bpm))                       # on a beat (integer-us rounding only)
    beat_us = 60_000_000 / bpm
    for i, c in zip(info, cuts):
        assert abs(i["join_us"] - c) <= beat_us + 1 and i["mode"] in ("beat", "bar")
    _, plain = pl.split_cue_ex(0, 60_000_000, bpm, 20.0, beat_confidence=0.77)
    assert all(i["mode"] == "bar" for i in plain)


def test_low_beat_confidence_keeps_the_scene_boundary_and_says_so():
    _, info = pl.split_cue_ex(0, 60_000_000, 85, 20.0, beat_confidence=0.1, scene_cuts_us=[19_700_000])
    assert info[0]["join_us"] == 19_700_000 and "confidence" in info[0]["reason"]


def test_planner_passes_scene_cuts_through_plan_score_and_regeneration():
    sheet = CueSheet(video_id="v", duration_us=60_000_000, fps="25/1",
                     cues=[Cue(id="c1", idx=0, start_us=0, end_us=60_000_000, title="x", tempo_bpm=85.0)], hit_points=[])
    st = ProjectSettings(tempo_bpm=85.0)
    p0 = pl.plan_score(sheet, st, "scene_sync", max_segment_s=20.0)
    p1 = pl.plan_score(sheet, st, "scene_sync", max_segment_s=20.0, scene_cuts_us=[19_700_000, 41_300_000])
    j0 = [s.join_after_us for s in p0.segments if s.join_after_us]
    j1 = [s.join_after_us for s in p1.segments if s.join_after_us]
    assert j0 != j1 and all(abs(a - b) < 800_000 for a, b in zip(j1, [19_700_000, 41_300_000]))
    r = pl.plan_regeneration(sheet, st, "scene_sync", "c1", max_segment_s=20.0, scene_cuts_us=[19_700_000, 41_300_000])
    assert [s.join_after_us for s in r.segments if s.join_after_us] == j1


def test_generate_derives_scene_cuts_only_for_scene_sync(monkeypatch):
    scenes = [{"start_us": 0}, {"start_us": 19_700_000}, {"start_us": 41_300_000}]
    monkeypatch.setattr(gen.store, "list_scenes", lambda vid: scenes)
    sh = CueSheet(video_id="v", duration_us=60_000_000, fps="25/1", cues=[], hit_points=[])
    assert gen.scene_cuts_for_planning(sh, "scene_sync") == [19_700_000, 41_300_000]
    assert gen.scene_cuts_for_planning(sh, "emotional") == [] and gen.scene_cuts_for_planning(sh, "precision") == []
    monkeypatch.setattr(gen.store, "list_scenes", lambda vid: (_ for _ in ()).throw(RuntimeError("no db")))
    assert gen.scene_cuts_for_planning(sh, "scene_sync") == []


def _scene(dur):
    return [{"id": "s0", "video_id": "v", "idx": 0, "start_us": 0, "end_us": int(dur * 1e6), "boundary_type": "start",
             "boundary_conf": 1.0, "motion_mean": 0.02, "motion_peak": 0.04}]


@pytest.mark.parametrize("mode", ["emotional", "scene_sync", "precision"])
def test_flat_single_scene_is_one_cue_without_system_climax(mode):
    sheet, _ = cs.draft_cuesheet("v", 24_000_000, "25/1", _scene(24), ProjectSettings(tempo_bpm=63.0), mode, curve=[0.02] * 240)
    assert len(sheet.cues) == 1 and not [h for h in sheet.hit_points if h.kind == "climax"]
    ev = AM.evaluate_single_arc([c.model_dump() for c in sheet.cues], [h.model_dump() for h in sheet.hit_points], [0.02] * 240)
    assert ev["interpretation"] == "one_cue" and ev["passes"] is True


def test_non_flat_or_user_climax_keeps_the_climax_hit():
    ramp = [0.1 + 0.8 * i / 239 for i in range(240)]
    s1, _ = cs.draft_cuesheet("v", 24_000_000, "25/1", _scene(24), ProjectSettings(tempo_bpm=63.0), "scene_sync", curve=ramp)
    assert [h for h in s1.hit_points if h.kind == "climax"]
    s2, _ = cs.draft_cuesheet("v", 24_000_000, "25/1", _scene(24), ProjectSettings(tempo_bpm=63.0, climax_us=12_000_000), "scene_sync",
                              curve=[0.02] * 240)
    assert [h for h in s2.hit_points if h.kind == "climax"]
