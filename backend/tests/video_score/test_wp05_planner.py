"""WP-05 planner tests. FIXTURE cue sheets only; no GPU, no AI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

from app.l23 import ErrorCode, L23Error  # noqa: E402
from app.video_score import cuesheet as cs, planner as pl  # noqa: E402
from app.video_score.models import Cue, CueSheet, ProjectSettings  # noqa: E402

COVER_OK = pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": True, "repaint": True}}, "probe")
COVER_NO = pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": False, "repaint": False}}, "probe")


def sheet_of(lengths_s, bpm=120.0):
    cues, t = [], 0
    for i, L in enumerate(lengths_s):
        cues.append(Cue(id=f"c{i + 1}", idx=i, start_us=t, end_us=t + int(L * 1e6), prompt=f"cue {i} strings",
                        tempo_bpm=bpm, key="A minor", instruments=["strings"], intensity_start=0.3,
                        intensity_end=0.6))
        t += int(L * 1e6)
    return CueSheet(video_id="v", duration_us=t, fps="25/1", cues=cues)


ST = ProjectSettings(genre="orchestral", mood="dark")


def test_two_cue_plan_has_identical_bpm_key_and_continuity_rules():
    sh = sheet_of([20, 25])
    p_no = pl.plan_score(sh, ST, "scene_sync", capabilities=COVER_NO)
    assert [s.bpm for s in p_no.segments] == [120, 120] and {s.keyscale for s in p_no.segments} == {"A minor"}
    assert p_no.segments[1].task == "text2music" and p_no.segments[1].src is None
    assert p_no.segments[1].continuity["strategy"] == "text2music_crossfade" and p_no.segments[1].continuity["reason"]
    p_yes = pl.plan_score(sh, ST, "scene_sync", capabilities=COVER_OK)
    s2 = p_yes.segments[1]
    assert s2.task == "cover" and s2.src == {"cue_id": "c1", "tail_s": pl.COVER_TAIL_S}
    assert s2.cover_strength == pl.COVER_STRENGTH and s2.continuity["fallback"] == "text2music_crossfade"
    assert (s2.bpm, s2.keyscale) == (120, "A minor")
    assert p_yes.segments[0].task == "text2music"
    # no source path or video audio anywhere in the request payload
    assert "src_audio" not in json.dumps([s.request() for s in p_yes.segments])


def test_unprobed_model_is_not_assumed_to_support_cover():
    p = pl.plan_score(sheet_of([20, 20]), ST, "scene_sync")
    assert p.segments[1].task == "text2music" and any("no capability probe" in n for n in p.notes)
    assert p.capabilities_source == "none"


def test_capabilities_file_roundtrip(tmp_path):
    f = tmp_path / "probe.json"
    f.write_text(json.dumps({"schema_version": 1, "environment": {"x": 1}, "models": {
        "acestep-v15-turbo": {"text2music": {"ok": True}, "cover": {"ok": True}, "repaint": {"ok": False}}}}))
    c = pl.load_capabilities(f)
    assert c.supports("acestep-v15-turbo", "cover") and not c.supports("acestep-v15-turbo", "repaint")
    assert not c.supports("acestep-v15-xl-sft", "cover")
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert pl.load_capabilities(bad).source == "none" and pl.load_capabilities(tmp_path / "missing").source == "none"


def test_exact_duration_targets_and_floor():
    sh = sheet_of([6, 30.5])
    p = pl.plan_score(sh, ST, "scene_sync")
    s1, s2 = p.segments
    assert s1.requested_duration_s == 10.0 and s1.target_samples == 6 * 48000      # 10 s floor; sync trims to 6 s
    assert s2.requested_duration_s == 34.5 and s2.target_samples == round(30.5 * 48000)
    assert p.target_samples == round(36.5 * 48000)


def test_three_minute_plan_covers_duration_with_beat_aligned_joins():
    sh = sheet_of([100, 80], bpm=96.0)           # 180 s, cues longer than 60 s must be split
    p = pl.plan_score(sh, ST, "emotional", capabilities=COVER_NO, max_segment_s=60)
    assert p.covers() and p.segments[0].start_us == 0 and p.segments[-1].end_us == 180_000_000
    assert sum(s.end_us - s.start_us for s in p.segments) == 180_000_000
    assert all((s.end_us - s.start_us) <= 60_000_000 for s in p.segments)
    bar_us = round(60_000_000 / 96 * 4)
    c1_parts = [s for s in p.segments if s.cue_id == "c1"]
    assert len(c1_parts) == 2
    for s in c1_parts[:-1]:
        assert s.join_after_us is not None and (s.join_after_us - 0) % bar_us <= 1       # on a bar line of the cue
    assert sum(s.target_samples for s in p.segments) >= 179.99 * 48000
    assert all(s.requested_duration_s <= pl.MAX_DURATION_S for s in p.segments)
    # per-cue seeds are deterministic and distinct
    p2 = pl.plan_score(sh, ST, "emotional", capabilities=COVER_NO, max_segment_s=60)
    assert [s.seed for s in p.segments] == [s.seed for s in p2.segments] and len({s.seed for s in p.segments}) == len(p.segments)


def test_single_pass_option_and_limits():
    p = pl.plan_score(sheet_of([90, 90]), ST, "emotional", single_pass=True)
    assert p.strategy == "single_pass" and len(p.segments) == 1 and p.segments[0].requested_duration_s == 184.0
    with pytest.raises(L23Error) as ei:
        pl.plan_score(sheet_of([300, 300]), ST, "emotional", single_pass=True)
    assert ei.value.code == ErrorCode.INVALID_INPUT


def test_unknown_model_and_empty_sheet():
    with pytest.raises(L23Error) as ei:
        pl.plan_score(sheet_of([20]), ST, "scene_sync", model="nope")
    assert ei.value.code == ErrorCode.UNSUPPORTED_TASK
    with pytest.raises(L23Error):
        pl.plan_score(CueSheet(video_id="v", duration_us=0), ST, "scene_sync")


def test_xl_preset_flagged_unverified():
    p = pl.plan_score(sheet_of([20]), ST, "scene_sync", model="acestep-v15-xl-sft")
    assert any("unverified" in n for n in p.notes) and p.segments[0].steps == 50


def test_regeneration_plans_one_cue_new_seed_and_explicit_tasks():
    sh = sheet_of([20, 20, 20])
    base = pl.plan_score(sh, ST, "scene_sync").segments[1]
    r = pl.plan_regeneration(sh, ST, "scene_sync", "c2", prompt_override="harsher brass")
    assert [s.cue_id for s in r.segments] == ["c2"] and r.segments[0].seed != base.seed
    assert (r.segments[0].bpm, r.segments[0].keyscale) == (base.bpm, base.keyscale) and "harsher brass" in r.segments[0].caption
    assert pl.plan_regeneration(sh, ST, "scene_sync", "c2", seed=77).segments[0].seed == 77
    with pytest.raises(L23Error) as ei:                      # explicit repaint/cover without probe: refuse, no silent swap
        pl.plan_regeneration(sh, ST, "scene_sync", "c2", task="repaint", capabilities=COVER_NO)
    assert ei.value.code == ErrorCode.UNSUPPORTED_TASK
    rp = pl.plan_regeneration(sh, ST, "scene_sync", "c2", task="repaint", capabilities=COVER_OK,
                              repaint_window_s=(2.0, 9.0)).segments[0]
    assert rp.task == "repaint" and rp.src["current_take"] and rp.src["repaint_end"] == 9.0
    cv = pl.plan_regeneration(sh, ST, "scene_sync", "c2", task="cover", capabilities=COVER_OK).segments[0]
    assert cv.src["cue_id"] == "c1"
    with pytest.raises(L23Error):
        pl.plan_regeneration(sh, ST, "scene_sync", "c1", task="cover", capabilities=COVER_OK)   # no previous cue
    with pytest.raises(L23Error):
        pl.plan_regeneration(sh, ST, "scene_sync", "zzz")


def test_describe_has_no_prompt_text():
    s = json.dumps(pl.describe(pl.plan_score(sheet_of([20, 20]), ST, "scene_sync")))
    assert "orchestral" not in s and "strings" not in s
