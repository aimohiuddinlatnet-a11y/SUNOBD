"""WP2 acceptance (VID-038..045): planning, continuity, regeneration, take selection, one-GPU-job rule, take analysis
and error handling. The cue sheet is drafted from FIXTURE truth (qa/fixtures/vid/clip_040s.truth.json, synthetic).
Audio here comes from StubAdapter = a deterministic FIXTURE click track, NOT AI output, and is never counted as AI.
Independent measures: samples are counted with soundfile, concurrency is sampled by a counter that lives inside the
adapter (not the code under test), beats are compared with the stub's known click period.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from app import db  # noqa: E402
from app.l23 import ErrorCode, L23Error, store as l23_store  # noqa: E402
from app.video_score import cuesheet as cs, generate as gen, planner as pl, revisions, rights, store  # noqa: E402
from app.video_score.models import CueSheet, ProjectSettings, VideoAsset  # noqa: E402

FIX = Path(__file__).resolve().parents[4] / "qa" / "fixtures" / "vid"
CAPS = pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": True, "repaint": True}}, "probe")
CAPS_NO = pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": False, "repaint": False}}, "probe")


@pytest.fixture()
def env(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="vstest_wp2p_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    yield Path(tmp)
    if db._db is not None:
        db._db.close()


def fixture_scenes(t):
    fps = Fraction(t["fps"])
    return [{"id": f"sc{s['index']}", "video_id": "v", "idx": s["index"],
             "start_us": int(Fraction(s["start_frame"]) / fps * 1_000_000),
             "end_us": int(Fraction(s["end_frame_exclusive"]) / fps * 1_000_000),
             "boundary_type": "start" if s["entered_by"] == "start" else "cut", "boundary_conf": 0.9,
             "motion_mean": 0.3, "motion_peak": 0.5} for s in t["scenes"]]


def make_project(env, clip="clip_060s", mode="scene_sync", settings=None):
    """Project whose cue sheet is drafted from the fixture truth scenes (FIXTURE video, no real footage)."""
    t = json.loads((FIX / f"{clip}.truth.json").read_text("utf-8"))
    assert t["label"] == "FIXTURE"
    dur = int(round(t["duration_s"] * 1e6))
    aid = rights.record_attestation({"owns_or_licensed": True, "third_party_music_present": False,
                                     "allow_reference_audio": False})["id"]
    a = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path="x", sha256="ab" * 32, fps_num=25, fps_den=1,
                   duration_us=dur, rights_attestation_id=aid, status="ready")
    store.insert_video_asset(a)
    rights.bind_attestation(aid, a.id)
    st = settings or ProjectSettings(tempo_bpm=120.0, genre="orchestral")
    proj = revisions.create_project(a.id, "p", mode, st)
    sheet, _ = cs.draft_cuesheet(a.id, dur, "25/1", fixture_scenes(t), st, mode, curve=[0.4] * int(t["duration_s"] * 10))
    cs.apply_cuesheet(proj["id"], proj["current_revision_id"], sheet)
    return proj["id"], a.id


def cur(pid):
    return CueSheet.model_validate(revisions.current(pid)["cuesheet"])


def test_vid038_two_cue_plan_shares_bpm_and_key_and_cover_src_is_previous_take_only(env):
    pid, _ = make_project(env)
    sheet = cur(pid)
    assert len(sheet.cues) >= 2
    plan = pl.plan_score(sheet, ProjectSettings(tempo_bpm=120.0, genre="orchestral"), "scene_sync", capabilities=CAPS)
    assert len({s.bpm for s in plan.segments}) == 1 and len({s.keyscale for s in plan.segments}) == 1
    assert plan.segments[0].src is None
    assert plan.segments[1].task == "cover" and plan.segments[1].src["cue_id"] == sheet.cues[0].id
    # without cover support the continuity is an explicit text2music crossfade, still identical bpm/key
    p_no = pl.plan_score(sheet, ProjectSettings(tempo_bpm=120.0, genre="orchestral"), "scene_sync", capabilities=CAPS_NO)
    assert p_no.segments[1].task == "text2music" and p_no.segments[1].src is None
    assert {s.bpm for s in p_no.segments} == {s.bpm for s in plan.segments}
    # executed: the src_audio handed to the engine for cue 2 is a crop of the FIRST cue's take, not the video audio
    ad = gen.StubAdapter()
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", capabilities=CAPS, scope="cues",
                             cue_ids=[sheet.cues[0].id, sheet.cues[1].id])
    assert rep["status"] == "done" and rep["ai_output_takes"] == 0
    assert [c["task"] for c in ad.calls[:2]] == ["text2music", "cover"]
    assert ad.calls[1]["src_audio"] is not None and Path(ad.calls[1]["src_audio"]).name.endswith("srctail.wav")
    assert ad.calls[0]["src_audio"] is None
    assert len({(c["bpm"], c["keyscale"]) for c in ad.calls[:2]}) == 1
    assert "clip_060s" not in json.dumps([str(c["src_audio"]) for c in ad.calls])


def test_vid039_regenerate_cue2_keeps_other_takes_and_makes_a_revision(env):
    pid, _ = make_project(env, "clip_040s")
    gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes", scope="all")
    sheet = cur(pid)
    cues = sheet.cues
    assert len(cues) >= 2
    before = {c.id: (c.take_id, list(c.take_ids)) for c in cues}
    n_rev = len(store.list_revisions(pid))
    rep = gen.regenerate_cue(pid, cues[1].id, adapter=gen.StubAdapter(), takes_dir=env / "takes")
    assert rep["status"] == "done"
    after = {c.id: (c.take_id, list(c.take_ids)) for c in cur(pid).cues}
    for c in cues:
        if c.id != cues[1].id:
            assert after[c.id] == before[c.id]                      # other cues: take ids unchanged
    assert after[cues[1].id][0] != before[cues[1].id][0]            # cue 2 has a NEW take
    assert before[cues[1].id][0] in after[cues[1].id][1]            # old take still stored
    assert len(store.list_revisions(pid)) > n_rev


def test_vid040_selecting_a_take_updates_revision_and_render_input_unselected_remain(env):
    pid, _ = make_project(env, "clip_015s")
    gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes", scope="all", variants=3)
    c = cur(pid).cues[0]
    assert len(c.take_ids) == 3
    pick = c.take_ids[2]
    rev_before = revisions.current(pid)["revision_id"]
    gen.select_take(pid, c.id, pick)
    now = revisions.current(pid)
    assert now["revision_id"] != rev_before
    c2 = CueSheet.model_validate(now["cuesheet"]).cues[0]
    assert c2.take_id == pick and c2.take_ids == c.take_ids                           # render input follows selection
    for tid in c.take_ids:                                                             # every take still stored on disk
        assert Path(store.get_take(tid, include_path=True)["audio_path"]).exists()


class _CountingStub(gen.StubAdapter):
    """Samples concurrency independently of generate.py's own counters."""
    lock = threading.Lock()
    running = 0
    peak = 0
    samples: list = []

    def generate(self, req):
        cls = _CountingStub
        with cls.lock:
            cls.running += 1
            cls.peak = max(cls.peak, cls.running)
            cls.samples.append(cls.running)
        try:
            return super().generate(req)
        finally:
            with cls.lock:
                cls.running -= 1


def test_vid041_three_generate_jobs_never_run_more_than_one_at_a_time(env):
    pid, _ = make_project(env, "clip_015s")
    _CountingStub.running = _CountingStub.peak = 0
    _CountingStub.samples = []
    done, errs = [], []

    def worker():
        try:
            done.append(gen.run_generation(pid, adapter=_CountingStub(sleep_s=0.15), takes_dir=env / "takes",
                                           scope="all", wait_s=30))
        except L23Error as e:
            errs.append(e.code)

    ts = [threading.Thread(target=worker) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(done) == 3 and not errs
    assert _CountingStub.peak == 1 and max(_CountingStub.samples) == 1 and len(_CountingStub.samples) >= 3


def test_vid042_take_samples_equal_file_samples_and_beats_match_the_click_period(env):
    pid, _ = make_project(env, "clip_040s", settings=ProjectSettings(tempo_bpm=90.0))
    rep = gen.run_generation(pid, adapter=gen.StubAdapter(sr=24000), takes_dir=env / "takes", scope="all")
    assert rep["status"] == "done"
    for c in cur(pid).cues:
        t = store.get_take(c.take_id, include_path=True)
        info = sf.info(t["audio_path"])
        assert t["duration_samples"] == info.frames and t["sample_rate"] == info.samplerate
        assert len(t["beats"]) >= 3
        beats = np.asarray(t["beats"], dtype=float)
        period = 60.0 / 90.0                                    # the stub's known click period (independent truth)
        assert abs(float(np.median(np.diff(beats))) - period) <= 0.02


def test_vid045_engine_failure_gives_typed_code_failed_cue_and_editable_project(env):
    pid, _ = make_project(env, "clip_040s")
    cues = cur(pid).cues
    assert len(cues) >= 2
    rep = gen.run_generation(pid, adapter=gen.StubAdapter(fail_with=ErrorCode.ENGINE_CRASH, fail_after=1),
                             takes_dir=env / "takes", scope="all")
    assert rep["status"] == "failed" and rep["error_code"] == "ENGINE_CRASH"
    st = [c.gen_status for c in cur(pid).cues]
    assert st[0] == "done" and st[1] == "failed" and all(s != "done" for s in st[2:])
    r = revisions.current(pid)
    out = revisions.edit(pid, r["revision_id"], [{"op": "cue.update", "cue_id": cues[1].id,
                                                  "fields": {"title": "still editable"}}])
    assert out["cuesheet"]["cues"][1]["title"] == "still editable"
    for code in (ErrorCode.ENGINE_CRASH, ErrorCode.ENGINE_TIMEOUT):
        pid2, _ = make_project(env, "clip_015s")
        rep2 = gen.run_generation(pid2, adapter=gen.StubAdapter(fail_with=code), takes_dir=env / "t2", scope="all")
        assert rep2["status"] == "failed" and rep2["error_code"] == code.value
        assert cur(pid2).cues[0].gen_status == "failed"


def test_vid033_invalid_sheet_creates_no_revision(env):
    pid, aid = make_project(env, "clip_040s")
    base = revisions.current(pid)["revision_id"]
    bad = cur(pid).model_dump(by_alias=True)
    bad["cues"][0]["end_us"] = bad["cues"][1]["start_us"] + 1_000_000
    n = len(store.list_revisions(pid))
    with pytest.raises(L23Error) as ei:
        cs.apply_cuesheet(pid, base, bad)
    assert ei.value.code == ErrorCode.INVALID_INPUT and len(store.list_revisions(pid)) == n
