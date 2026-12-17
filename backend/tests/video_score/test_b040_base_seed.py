"""B040 regression tests: optional `base_seed` on video-score /generate and /arrange.

Covers: planner determinism per base_seed, different base_seed -> different segment seeds, the default (12345)
reproduces the historical seed family, API validation (typed INVALID_INPUT, nothing queued), and the generate job
plumbing. FIXTURE cue sheets and fake job dispatch only: no GPU, no model, no audio, no AI output.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.l23 import register_l23  # noqa: E402
from app.l23.errors import ErrorCode  # noqa: E402
from app.video_score import generate as gen_mod, jobs, planner as pl, router as vr  # noqa: E402
from app.video_score.models import Cue, CueSheet, ProjectSettings  # noqa: E402

DEFAULT_BASE_SEED = 12345
MAX_SEED = 2 ** 31 - 1
ST = ProjectSettings(genre="orchestral", mood="dark")
PID = "d" * 32
GEN = f"/api/video-score/projects/{PID}/generate"
ARR = f"/api/video-score/projects/{PID}/arrange"


def sheet_of(lengths_s, bpm=120.0):
    cues, t = [], 0
    for i, L in enumerate(lengths_s):
        cues.append(Cue(id=f"c{i + 1}", idx=i, start_us=t, end_us=t + int(L * 1e6), prompt=f"cue {i} strings",
                        tempo_bpm=bpm, key="A minor", instruments=["strings"], intensity_start=0.3,
                        intensity_end=0.6))
        t += int(L * 1e6)
    return CueSheet(video_id="v", duration_us=t, fps="25/1", cues=cues)


def _plan(base_seed=None):
    kw = {} if base_seed is None else {"base_seed": base_seed}
    # cue 2 is 130 s: split into several parts by the 60 s segment cap, so the part seeds are exercised too
    return pl.plan_score(sheet_of([20, 130]), ST, "scene_sync", capabilities=pl.Capabilities(), **kw)


# --- planner ---------------------------------------------------------------------------------------------------
def test_same_base_seed_gives_identical_plan():
    a, b = _plan(101), _plan(101)
    assert [s.seed for s in a.segments] == [s.seed for s in b.segments]
    assert [s.request() for s in a.segments] == [s.request() for s in b.segments]


def test_different_base_seed_gives_different_segment_seeds():
    a, b = _plan(101), _plan(202)
    assert len(a.segments) == len(b.segments) >= 3          # the 130 s cue really is split into parts
    assert all(x.seed != y.seed for x, y in zip(a.segments, b.segments))
    assert len({s.seed for s in a.segments}) == len(a.segments)  # distinct inside one plan
    assert all(0 <= s.seed <= MAX_SEED for s in a.segments + b.segments)


def test_default_base_seed_is_the_historical_family():
    omitted = pl.plan_score(sheet_of([20, 130]), ST, "scene_sync", capabilities=pl.Capabilities())
    assert [s.seed for s in omitted.segments] == [s.seed for s in _plan(DEFAULT_BASE_SEED).segments]


def test_plan_regeneration_follows_base_seed():
    sh = sheet_of([20, 30])
    a = pl.plan_regeneration(sh, ST, "scene_sync", "c2", capabilities=pl.Capabilities(), base_seed=101, attempt=1)
    b = pl.plan_regeneration(sh, ST, "scene_sync", "c2", capabilities=pl.Capabilities(), base_seed=202, attempt=1)
    a2 = pl.plan_regeneration(sh, ST, "scene_sync", "c2", capabilities=pl.Capabilities(), base_seed=101, attempt=1)
    assert a.segments[0].seed != b.segments[0].seed
    assert a.segments[0].seed == a2.segments[0].seed


# --- API validation (typed error, nothing queued) ----------------------------------------------------------------
@pytest.fixture
def api(monkeypatch):
    calls = []
    monkeypatch.setattr(vr, "_project_or_404", lambda pid: {"id": pid, "video_id": "a" * 32, "mode": "precision",
                                                            "settings": {}})
    monkeypatch.setattr(vr.revisions, "current", lambda pid: {"cuesheet": {"cues": [{"id": "c1"}], "hit_points": []}})
    monkeypatch.setattr(vr, "_gen_gate", lambda p: None)
    monkeypatch.setattr(vr, "_preflight", lambda p: {"ok_for_gpu": True, "cues": [], "blocking_conflicts": [],
                                                     "conflicts": []})

    def fake_create(specs, **kw):
        calls.append(specs)
        return [{"id": "b" * 32, "type": specs[0][0], "status": "queued"}], {}, False

    monkeypatch.setattr(jobs, "create_jobs", fake_create)
    app = FastAPI()
    register_l23(app)
    app.include_router(vr.router)
    return TestClient(app), calls


BAD_SEEDS = [-1, MAX_SEED + 1, "7", True, 1.5, None]


@pytest.mark.parametrize("bad", BAD_SEEDS)
def test_generate_rejects_invalid_base_seed(api, bad):
    c, calls = api
    r = c.post(GEN, json={"base_seed": bad})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == ErrorCode.INVALID_INPUT.value
    assert calls == []


@pytest.mark.parametrize("ok", [0, 101, MAX_SEED])
def test_generate_accepts_base_seed_bounds(api, ok):
    c, calls = api
    r = c.post(GEN, json={"base_seed": ok})
    assert r.status_code == 202, r.text
    assert calls[-1][0][1]["base_seed"] == ok


def test_generate_default_base_seed_is_12345(api):
    c, calls = api
    assert c.post(GEN, json={}).status_code == 202
    assert calls[-1][0][1]["base_seed"] == DEFAULT_BASE_SEED


@pytest.mark.parametrize("bad", BAD_SEEDS)
def test_arrange_rejects_invalid_base_seed(api, bad):
    c, calls = api
    r = c.post(ARR, json={"base_seed": bad})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == ErrorCode.INVALID_INPUT.value
    assert calls == []


def test_arrange_base_seed_is_separate_from_repaint_seed(api):
    c, calls = api
    assert c.post(ARR, json={}).status_code == 202
    p = calls[-1][0][1]
    assert p["base_seed"] == DEFAULT_BASE_SEED and p["seed"] == DEFAULT_BASE_SEED
    assert c.post(ARR, json={"base_seed": 303}).status_code == 202
    p = calls[-1][0][1]
    assert p["base_seed"] == 303 and p["seed"] == DEFAULT_BASE_SEED


# --- generate job plumbing (jobs._h_generate -> generate.run_generation) --------------------------------------
def _run_generate_job(monkeypatch, tmp_path, params):
    seen = {}

    @contextlib.contextmanager
    def fake_adapter_job(adapter):
        yield None

    def fake_run(project_id, **kw):
        seen.update(kw)
        return {"status": "done", "segments": 0}

    monkeypatch.setattr(jobs.store, "get_project", lambda pid: {"video_id": "a" * 32})
    monkeypatch.setattr(jobs.rights, "check_video_attestation", lambda *a, **k: None)
    monkeypatch.setattr(jobs, "project_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(jobs, "_adapter", lambda: None)
    monkeypatch.setattr(jobs, "_caps", lambda: None)
    monkeypatch.setattr(gen_mod, "adapter_job", fake_adapter_job)
    monkeypatch.setattr(gen_mod, "run_generation", fake_run)

    class Ctx:
        pass

    ctx = Ctx()
    ctx.params, ctx.project_id, ctx.cancel = params, PID, None
    ctx.stage = lambda *a, **k: None
    jobs._h_generate(ctx)
    return seen


def test_generate_job_passes_base_seed_to_run_generation(monkeypatch, tmp_path):
    seen = _run_generate_job(monkeypatch, tmp_path, {"scope": "all", "variants": 1, "base_seed": 101})
    assert seen["base_seed"] == 101


def test_generate_job_without_base_seed_uses_default(monkeypatch, tmp_path):
    seen = _run_generate_job(monkeypatch, tmp_path, {"scope": "all", "variants": 1})
    assert seen["base_seed"] == DEFAULT_BASE_SEED
