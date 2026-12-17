"""WP-05 generation job tests. Every audio file here is a FIXTURE click track from StubAdapter (NOT AI output);
the report must never count it as AI. No GPU, no network, no model."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from app import db  # noqa: E402
from app.l23 import ErrorCode, L23Error, store as l23_store  # noqa: E402
from app.video_score import cuesheet as cs, generate as gen, gpu, planner as pl, revisions, rights, store  # noqa: E402
from app.video_score.models import Cue, CueSheet, ProjectSettings, VideoAsset  # noqa: E402

CAPS = pl.Capabilities({"acestep-v15-turbo": {"text2music": True, "cover": True, "repaint": True}}, "probe")


@pytest.fixture()
def env(monkeypatch):
    tmp = tempfile.mkdtemp(prefix="vstest5g_")
    monkeypatch.setattr(db, "DB_PATH", Path(tmp) / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", Path(tmp))
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(store, "_ready_for", None)
    yield Path(tmp)
    if db._db is not None:
        db._db.close()


def make_project(lengths_s=(12, 12, 12), settings=None, mode="scene_sync", locked=()):
    aid = rights.record_attestation({"owns_or_licensed": True, "third_party_music_present": False,
                                     "allow_reference_audio": False})["id"]
    total = int(sum(lengths_s) * 1e6)
    a = VideoAsset(id=store.new_id(), created_at=store.now_iso(), path="x", sha256="ab" * 32, fps_num=25, fps_den=1,
                   duration_us=total, rights_attestation_id=aid, status="ready")
    store.insert_video_asset(a)
    rights.bind_attestation(aid, a.id)
    proj = revisions.create_project(a.id, "p", mode, settings or ProjectSettings(tempo_bpm=120.0, genre="orchestral"))
    cues, t = [], 0
    for i, L in enumerate(lengths_s):
        cues.append(Cue(id=f"c{i + 1}", idx=i, start_us=t, end_us=t + int(L * 1e6), prompt=f"cue {i}", tempo_bpm=120.0,
                        key="A minor", locked=(f"c{i + 1}" in locked)))
        t += int(L * 1e6)
    sheet = CueSheet(video_id=a.id, duration_us=total, fps="25/1", cues=cues)
    cs.apply_cuesheet(proj["id"], proj["current_revision_id"], sheet)
    return proj["id"], a.id, aid


def cur_sheet(pid):
    return CueSheet.model_validate(revisions.current(pid)["cuesheet"])


def test_generate_all_cues_stub_takes_are_analysed_and_never_counted_as_ai(env):
    pid, _, _ = make_project()
    ad = gen.StubAdapter()
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes")
    assert rep["status"] == "done" and len(rep["items"]) == 3
    assert rep["ai_output_takes"] == 0 and rep["fixture_takes"] == 3
    sheet = cur_sheet(pid)
    for c in sheet.cues:
        assert c.gen_status == "done" and c.take_id and c.take_ids == [c.take_id]
        t = store.get_take(c.take_id, include_path=True)
        info = sf.info(t["audio_path"])
        assert t["duration_samples"] == info.frames and t["sample_rate"] == info.samplerate    # VID-042
        assert len(t["beats"]) > 3 and t["ace_model"] == gen.STUB_MODEL
        assert t["params"]["fixture"] is True and t["params"]["ai_output"] is False
        assert abs(t["params"]["duration_error_s"]) <= 0.5 and t["params"]["bpm_requested"] == 120
        assert "caption_sha256" in t["params"] and "orchestral" not in str(t["params"])
    assert all(call["bpm"] == 120 and call["keyscale"] == "A minor" for call in ad.calls)
    assert not (env / "takes" / "_work").exists()


def test_regenerate_one_cue_changes_only_that_cue(env):
    pid, _, _ = make_project()
    gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes")
    before = {c.id: (c.take_id, list(c.take_ids)) for c in cur_sheet(pid).cues}
    n_rev = len(store.list_revisions(pid))
    rep = gen.regenerate_cue(pid, "c2", adapter=gen.StubAdapter(), takes_dir=env / "takes", prompt_override="darker")
    assert rep["status"] == "done" and [i["cue_id"] for i in rep["items"]] == ["c2"]
    after = {c.id: (c.take_id, list(c.take_ids)) for c in cur_sheet(pid).cues}
    assert after["c1"] == before["c1"] and after["c3"] == before["c3"]
    assert after["c2"][0] != before["c2"][0] and len(after["c2"][1]) == 2 and before["c2"][0] in after["c2"][1]
    assert len(store.list_takes(pid, "c2")) == 2 and len(store.list_revisions(pid)) > n_rev
    old = store.get_take(before["c2"][0], include_path=True)
    assert Path(old["audio_path"]).exists()                 # old take kept
    new_seed = store.get_take(after["c2"][0])["seed"]
    assert new_seed != old["seed"]


def test_variants_and_take_selection(env):
    pid, _, _ = make_project((12,))
    rep = gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes", variants=3)
    assert len(rep["items"]) == 3
    sheet = cur_sheet(pid)
    cue = sheet.cues[0]
    assert len(cue.take_ids) == 3 and cue.take_id == cue.take_ids[0]
    seeds = {store.get_take(t)["seed"] for t in cue.take_ids}
    assert len(seeds) == 3
    n = len(store.list_revisions(pid))
    gen.select_take(pid, "c1", cue.take_ids[2])
    c2 = cur_sheet(pid).cues[0]
    assert c2.take_id == cue.take_ids[2] and len(c2.take_ids) == 3 and len(store.list_revisions(pid)) == n + 1
    with pytest.raises(L23Error):
        gen.select_take(pid, "c1", "nope")


def test_scopes_locked_and_stale(env):
    pid, _, _ = make_project(locked=("c2",))
    ad = gen.StubAdapter()
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes")
    assert [i["cue_id"] for i in rep["items"]] == ["c1", "c3"]
    assert cur_sheet(pid).cues[1].gen_status == "none"
    with pytest.raises(L23Error) as ei:           # nothing stale (c2 is locked): no job, no engine call
        gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", scope="stale")
    assert ei.value.code == ErrorCode.INVALID_INPUT and len(ad.calls) == 2
    with pytest.raises(L23Error) as ei:
        gen.regenerate_cue(pid, "c2", adapter=ad, takes_dir=env / "takes")
    assert ei.value.code == ErrorCode.INVALID_INPUT
    rep = gen.regenerate_cue(pid, "c2", adapter=ad, takes_dir=env / "takes", force=True)
    assert rep["status"] == "done"
    with pytest.raises(L23Error):
        gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", scope="cues", cue_ids=["zzz"])
    with pytest.raises(L23Error):
        gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", variants=9)


def test_engine_failure_marks_cue_failed_with_typed_code_and_project_stays_editable(env):
    pid, _, _ = make_project()
    ad = gen.StubAdapter(fail_with=ErrorCode.ENGINE_CRASH, fail_after=1)       # c1 ok, c2 fails
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes")
    assert rep["status"] == "failed" and rep["error_code"] == "ENGINE_CRASH"
    sheet = cur_sheet(pid)
    assert [c.gen_status for c in sheet.cues] == ["done", "failed", "none"]
    cur = revisions.current(pid)
    out = revisions.edit(pid, cur["revision_id"], [{"op": "cue.update", "cue_id": "c2", "fields": {"title": "edited"}}])
    assert out["cuesheet"]["cues"][1]["title"] == "edited"
    # the job lock is free again
    assert gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes", scope="stale")["status"] == "done"


def test_unexpected_adapter_exception_becomes_engine_crash(env):
    pid, _, _ = make_project((12,))

    class Boom(gen.StubAdapter):
        def generate(self, req):
            raise RuntimeError("secret path C:\\users\\x")

    rep = gen.run_generation(pid, adapter=Boom(), takes_dir=env / "takes")
    assert rep["status"] == "failed" and rep["error_code"] == "ENGINE_CRASH" and "secret" not in str(rep)
    assert cur_sheet(pid).cues[0].gen_status == "failed"


def test_rights_gate_blocks_engine_call_and_honours_revoke(env):
    pid, _, att = make_project((12,))
    rights.revoke_attestation(att)
    ad = gen.StubAdapter()
    with pytest.raises(L23Error) as ei:
        gen.run_generation(pid, adapter=ad, takes_dir=env / "takes")
    assert ei.value.code == ErrorCode.RIGHTS_REQUIRED and ad.calls == [] and store.list_takes(pid) == []


def test_rights_rechecked_between_engine_calls(env):
    pid, _, att = make_project()

    class Revoker(gen.StubAdapter):
        def generate(self, req):
            res = super().generate(req)
            rights.revoke_attestation(att)          # revoke after the first call
            return res

    ad = Revoker()
    with pytest.raises(L23Error) as ei:
        gen.run_generation(pid, adapter=ad, takes_dir=env / "takes")
    assert ei.value.code == ErrorCode.RIGHTS_REQUIRED and len(ad.calls) == 1


def test_one_generation_job_at_a_time(env):
    pid, _, _ = make_project((12,))
    gen.concurrency_stats(reset=True)
    results, errors = [], []

    def worker():
        try:
            results.append(gen.run_generation(pid, adapter=gen.StubAdapter(sleep_s=0.3), takes_dir=env / "takes",
                                              scope="all", wait_s=0.0))
        except L23Error as e:
            errors.append(e.code)

    ts = [threading.Thread(target=worker) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert gen.concurrency_stats()["peak"] == 1
    assert len(results) >= 1 and all(c == ErrorCode.GPU_BUSY for c in errors) and len(results) + len(errors) == 3
    # with a wait budget the jobs queue up instead of failing, still one at a time
    gen.concurrency_stats(reset=True)
    results.clear(); errors.clear()
    ts = [threading.Thread(target=lambda: results.append(gen.run_generation(
        pid, adapter=gen.StubAdapter(sleep_s=0.1), takes_dir=env / "takes", wait_s=20))) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(results) == 3 and gen.concurrency_stats()["peak"] == 1


def test_cover_continuity_uses_previous_project_take_only_then_explicit_fallback(env):
    pid, _, _ = make_project((12, 12))
    ad = gen.StubAdapter()
    rep = gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", capabilities=CAPS)
    assert rep["status"] == "done"
    assert [c["task"] for c in ad.calls] == ["text2music", "cover"]
    src = ad.calls[1]["src_audio"]
    t1 = store.get_take(cur_sheet(pid).cues[0].take_id, include_path=True)
    assert src is not None and Path(src).name.endswith("srctail.wav")      # tail crop; work dir removed after the job
    t2 = store.get_take(cur_sheet(pid).cues[1].take_id)
    assert t2["ace_task"] == "cover" and t2["params"]["continuity"]["strategy"] == "cover_tail"
    assert t1["project_id"] == pid
    # cover unsupported at run time -> explicit recorded fallback, not silent
    pid2, _, _ = make_project((12, 12))
    ad2 = gen.StubAdapter(fail_tasks=("cover",))
    rep2 = gen.run_generation(pid2, adapter=ad2, takes_dir=env / "takes2", capabilities=CAPS)
    assert rep2["status"] == "done"
    t = store.get_take(cur_sheet(pid2).cues[1].take_id)
    assert t["ace_task"] == "text2music"
    assert t["params"]["continuity"]["continuity_fallback"] == {"from": "cover", "to": "text2music",
                                                                  "reason": "UNSUPPORTED_TASK"}


def test_cover_with_no_previous_take_falls_back_explicitly(env):
    pid, _, _ = make_project((12, 12))
    ad = gen.StubAdapter()
    gen.run_generation(pid, adapter=ad, takes_dir=env / "takes", scope="cues", cue_ids=["c2"], capabilities=CAPS)
    t = store.get_take(cur_sheet(pid).cues[1].take_id)
    assert t["ace_task"] == "text2music"
    assert t["params"]["continuity"]["continuity_fallback"]["reason"] == "the source cue has no take yet"


def test_repaint_regeneration_uses_cue_current_take(env):
    pid, _, _ = make_project((12,))
    gen.run_generation(pid, adapter=gen.StubAdapter(), takes_dir=env / "takes")
    ad = gen.StubAdapter()
    rep = gen.regenerate_cue(pid, "c1", adapter=ad, takes_dir=env / "takes", task="repaint", capabilities=CAPS,
                             repaint_window_s=(2.0, 8.0))
    assert rep["status"] == "done" and ad.calls[0]["task"] == "repaint" and ad.calls[0]["src_audio"] is not None
    assert store.get_take(cur_sheet(pid).cues[0].take_id)["ace_task"] == "repaint"
    pid2, _, _ = make_project((12,))            # no take yet: repaint impossible, nothing generated
    with pytest.raises(L23Error) as ei:
        gen.regenerate_cue(pid2, "c1", adapter=gen.StubAdapter(), takes_dir=env / "t2", task="repaint",
                           capabilities=CAPS)
    assert ei.value.code == ErrorCode.INVALID_INPUT


def test_long_project_parts_are_joined_into_one_take_per_cue(env):
    """FIXTURE 3-minute plan: 2 cues of 100 s and 80 s, 60 s max segment -> 4 parts joined to 2 takes."""
    pid, _, _ = make_project((100, 80), settings=ProjectSettings(tempo_bpm=96.0))
    rep = gen.run_generation(pid, adapter=gen.StubAdapter(sr=16000), takes_dir=env / "takes")
    assert rep["status"] == "done" and rep["segments"] == 4 and len(rep["items"]) == 2
    sheet = cur_sheet(pid)
    for cue, want in zip(sheet.cues, (100.0, 80.0)):
        t = store.get_take(cue.take_id, include_path=True)
        assert t["params"]["parts"] == 2
        dur = t["duration_samples"] / t["sample_rate"]
        assert want <= dur <= want + 5.0 + 0.1         # planned length plus last part's tail pad
        assert t["duration_samples"] == sf.info(t["audio_path"]).frames


def test_real_adapter_command_and_busy_precheck_without_running(env, tmp_path):
    lock = tmp_path / "gpu.lock"
    ad = gen.HarnessAdapter(lock_path=lock)
    assert ad.is_real is True
    req = gen.AdapterRequest(name="n1", task="cover", dit="acestep-v15-turbo", caption="--evil; rm -rf, strings",
                             lyrics="", instrumental=True, bpm=120, keyscale="A minor", duration=14.0, seed=5, steps=8,
                             guidance=1.0, out_dir=tmp_path, src_audio=tmp_path / "s.wav", cover_strength=0.4)
    cmd = ad.build_command(req)
    assert isinstance(cmd, list) and "--caption=--evil; rm -rf, strings" in cmd       # one argv element, no shell
    assert {"--instrumental", "--bpm=120", "--keyscale=A minor", "--cover-strength=0.4", "--task=cover"} <= set(cmd)
    assert any(c.startswith("--src=") for c in cmd) and not any("shell" in c for c in cmd)
    import os
    lock.write_text(f"{os.getpid()} other_job")
    with pytest.raises(L23Error) as ei:
        ad._busy_check()
    assert ei.value.code == ErrorCode.GPU_BUSY
    lock.unlink()
    gpu.set_residency_probe(lambda: True)
    try:
        with pytest.raises(L23Error) as ei:
            ad._busy_check()
        assert ei.value.code == ErrorCode.GPU_BUSY
    finally:
        gpu.set_residency_probe(None)
    ad2 = gen.HarnessAdapter(python_exe=tmp_path / "missing.exe")
    with pytest.raises(L23Error) as ei:
        ad2.generate(req)
    assert ei.value.code == ErrorCode.MODEL_MISSING


def test_probe_script_dry_run_plan_only():
    import importlib.util
    p = Path(__file__).resolve().parents[4] / "scripts" / "vid_probe_tasks.py"
    spec = importlib.util.spec_from_file_location("vid_probe_tasks", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    steps = m.plan(["acestep-v15-turbo", "acestep-v15-xl-sft"])
    assert [(s["model"], s["task"]) for s in steps][:3] == [("acestep-v15-turbo", "text2music"),
                                                          ("acestep-v15-turbo", "cover"),
                                                          ("acestep-v15-turbo", "repaint")] and len(steps) == 6
    assert steps[1]["needs_src_from"] == "text2music"
