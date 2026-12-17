"""MCP tests for the music tools added on top of MCP-004..010: timeline split / duplicate / lane gain and pan / tempo /
loop region, analysis tempo and key, MIDI summary, assistant draft (MCP-009), library search with tags and paging, and
typed refusal of unknown or mistyped parameters (D-C7).

FAKE backend only (test_studio_tools.FakeStudioBackend and conftest.FakeBackend, httpx.MockTransport). The data is
synthetic; the "analysis" and "draft" answers are canned, so these tests prove wiring, refusals and output hygiene,
not audio or model quality.
"""
from __future__ import annotations

import json

from conftest import call
from test_studio_tools import SECRET, env, t  # noqa: F401  (env is the studio fixture; t() returns structured content)


def blob(x) -> str:
    return json.dumps(x)


# ---------------------------------------------------------------- D-C7: unknown and mistyped parameters

async def test_unknown_parameter_is_refused_before_any_backend_call(env):
    be, c = env
    res = await c.call_tool("library_propose_change", {"kind": "track_update", "track_id": 1, "title": "x", "path": "C:\\x"})
    body = res.structured_content
    assert res.is_error is True
    assert body["ok"] is False and body["error"]["code"] == "UNKNOWN_PARAMETER"
    assert body["error"]["details"]["unknown_parameters"] == ["path"]
    assert "title" in body["error"]["details"]["accepted_parameters"]
    assert "C:" not in blob(body), "the value of the refused parameter is never echoed"
    assert be.writes() == [] and not [x for x in be.calls if x[1].startswith("/api/tracks")], "nothing was called"


async def test_unknown_parameters_are_named_without_their_values(env):
    be, c = env
    body = (await c.call_tool("timeline_get", {"project_id": 1, "shell": "rm -rf /", "url": "https://x.example"})).structured_content
    assert body["error"]["code"] == "UNKNOWN_PARAMETER"
    assert body["error"]["details"]["unknown_parameters"] == ["shell", "url"]
    assert "rm -rf" not in blob(body) and "https://" not in blob(body)


async def test_wrong_type_is_a_typed_invalid_input_not_raw_text(env):
    _, c = env
    body = (await c.call_tool("analysis_tempo_key", {"track_id": "abc"})).structured_content
    assert body["ok"] is False and body["error"]["code"] == "INVALID_INPUT"
    assert body["error"]["details"]["fields"] == ["track_id"]
    assert "Error executing tool" not in blob(body) and "validation error" not in blob(body).lower()


async def test_valid_calls_are_not_affected_by_the_guard(env):
    _, c = env
    ok = await t(c, "timeline_get", project_id=1)
    assert ok["ok"] is True and ok["lanes"][0]["id"] == "l1"


# ---------------------------------------------------------------- analysis, MIDI summary

async def test_analysis_tempo_key_is_read_only_and_path_free(env):
    be, c = env
    r = await t(c, "analysis_tempo_key", track_id=1)
    assert r["ok"] and r["tempo_bpm"] == 96.0 and r["key"] == "A minor" and r["ai_output"] is False
    assert r["method"]["tempo"] == "librosa" and "audio_path" not in blob(r) and SECRET not in blob(r)
    assert (await t(c, "analysis_tempo_key", track_id=0))["error"]["code"] == "INVALID_INPUT"
    assert not be.writes(), "a read"


async def test_midi_summary_defaults_to_full_mix_and_refuses_other_sources(env):
    be, c = env
    r = await t(c, "midi_summary", track_id=1)
    assert r["ok"] and r["source"] == "full" and r["summary"]["notes"] == 3
    assert r["summary"]["pitch_min"] == 60 and r["summary"]["pitch_max"] == 72 and r["summary"]["tempo_bpm"] == 120.0
    assert "path" not in blob(r) and SECRET not in blob(r), "no file path or the backend's extra keys"
    bad = await t(c, "midi_summary", track_id=1, source="mix")
    assert bad["error"]["code"] == "INVALID_INPUT"
    assert any(x[1] == "/api/library/tracks/1/midi/full/summary" for x in be.calls)


async def test_analysis_propose_midi_uses_full_source_by_default(env):
    _, c = env
    md = await t(c, "analysis_propose", track_id=1, kind="midi")
    assert md["status"] == "proposed" and md["summary"]["source"] == "full" and md["summary"]["ai_output"] is True


# ---------------------------------------------------------------- assistant draft (MCP-009)

async def test_assistant_draft_is_text_only_and_scrubbed(env):
    be, c = env
    r = await t(c, "assistant_draft", task="ace-song", idea="a warm jazz trio, late night", language="en")
    assert r["ok"] and r["status"] == "draft" and r["ai_output"] is True
    assert r["saved"] is False and r["submitted"] is False
    assert r["fields"]["lyrics"].startswith("la la") and "[path]" in r["fields"]["caption"], "a path inside the draft is scrubbed"
    assert SECRET not in blob(r)
    assert any(x[1] == "/api/assistant/v1/write" for x in be.calls)
    assert not [x for x in be.calls if x[0] == "POST" and x[1] == "/api/jobs"], "a draft is never submitted"


async def test_assistant_draft_refusals_make_no_backend_call(env):
    be, c = env
    cases = [
        dict(task="translate", idea="a song"),                      # not a draft task
        dict(task="ace-song", idea=""),                             # empty idea
        dict(task="ace-song", idea="x" * 4001),                     # too long
        dict(task="ace-song", idea="see https://example.org/a"),    # URL
        dict(task="ace-song", idea="put it in C:\\music\\x"),       # drive path
        dict(task="ace-song", idea="a song", language="EN"),        # not lowercase
        dict(task="ace-song", idea="a song", language="english"),   # not a code
    ]
    for kw in cases:
        r = await t(c, "assistant_draft", **kw)
        assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT", kw
    assert not [x for x in be.calls if x[1].startswith("/api/assistant")], "refused before the assistant is touched"


async def test_assistant_draft_waits_for_the_gpu_gate(env):
    be, c = env
    be.active_jobs = [{"id": 7, "status": "running"}]
    r = await t(c, "assistant_draft", task="ace-instrumental", idea="calm piano")
    assert r["ok"] is False and r["error"]["code"] == "GPU_BUSY" and r["error"]["retryable"] is True
    assert not [x for x in be.calls if x[1].startswith("/api/assistant")]


async def test_assistant_backend_failure_is_typed(env):
    _, c = env
    r = await t(c, "assistant_draft", task="sa3", idea="ambient rain")
    assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT" and "boom" in r["error"]["message"]


# ---------------------------------------------------------------- timeline: split, duplicate, gain, pan, tempo, loop

async def test_timeline_split_duplicate_gain_pan_tempo_loop_apply(env):
    be, c = env
    be.project["data"]["lanes"][0]["settings"] = {"volume": 1.0, "pan": 0.0}
    ops = [
        {"op": "split_clip", "lane_id": "l1", "clip_id": "c1", "at": 2.5, "new_clip_id": "c3"},
        {"op": "duplicate_clip", "lane_id": "l1", "clip_id": "c2", "timeline_start": 8.0, "new_clip_id": "c4"},
        {"op": "set_lane_gain", "lane_id": "l1", "gain": 0.5},
        {"op": "set_lane_pan", "lane_id": "l1", "pan": -0.25},
        {"op": "set_tempo", "bpm": 100},
        {"op": "set_loop_region", "enabled": True, "start": 1.0, "end": 3.0},
    ]
    pr = await t(c, "timeline_propose_edit", project_id=1, ops=ops)
    assert pr["status"] == "proposed" and pr["applied"] is False and pr["summary"]["operation_count"] == 6
    assert not be.writes("/api/projects"), "propose writes nothing"
    ap = await t(c, "timeline_apply_edit", project_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ap["applied"] is True and ap["actor"] == "mcp"
    data = be.project["data"]
    clips = {cl["id"]: cl for cl in data["lanes"][0]["clips"]}
    assert clips["c1"]["trimEnd"] == 1.5 and clips["c1"]["timelineStart"] == 1.0
    assert clips["c3"]["timelineStart"] == 2.5 and clips["c3"]["trimStart"] == 1.5 and clips["c3"]["trimEnd"] == 4.0
    assert clips["c4"]["timelineStart"] == 8.0 and clips["c4"]["sourceLabel"] == "snare" and clips["c4"]["trimEnd"] == 2.0
    assert [cl["id"] for cl in data["lanes"][0]["clips"]] == ["c1", "c3", "c2", "c4"]
    assert data["lanes"][0]["settings"] == {"volume": 0.5, "pan": -0.25}
    assert data["bpm"] == 100 and data["loopRegion"] == {"start": 1.0, "end": 3.0, "enabled": True}
    g = await t(c, "timeline_get", project_id=1)
    assert g["bpm"] == 100 and g["loop_region"]["enabled"] is True


async def test_split_keeps_the_audible_span_of_a_warped_clip(env):
    be, c = env
    be.project["data"]["bpm"] = 100
    be.project["data"]["lanes"][0]["clips"][0].update(warpEnabled=True, originalBpm=120)
    # source 4.0 s at ratio 120/100 = 1.2: the clip spans 4.8 timeline s
    pr = await t(c, "timeline_propose_edit", project_id=1, ops=[
        {"op": "split_clip", "lane_id": "l1", "clip_id": "c1", "at": 1.0 + 2.4, "new_clip_id": "c9"}])
    ap = await t(c, "timeline_apply_edit", project_id=1, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ap["applied"] is True
    clips = {cl["id"]: cl for cl in be.project["data"]["lanes"][0]["clips"]}
    # 2.4 timeline s is 2.0 source s at ratio 1.2: the cut is at source 2.0
    assert abs(clips["c1"]["trimEnd"] - 2.0) < 1e-9 and abs(clips["c9"]["trimStart"] - 2.0) < 1e-9
    left = (clips["c1"]["trimEnd"] - clips["c1"]["trimStart"]) * 1.2
    right = (clips["c9"]["trimEnd"] - clips["c9"]["trimStart"]) * 1.2
    assert abs((left + right) - 4.8) < 1e-9, "the two pieces play exactly the original length"


async def test_timeline_new_ops_refuse_bad_input_without_writing(env):
    be, c = env
    be.project["data"]["lanes"][0]["settings"] = {"volume": 1.0, "pan": 0.0}
    bad_ops = [
        [{"op": "split_clip", "lane_id": "l1", "clip_id": "c1", "at": 0.5, "new_clip_id": "c8"}],   # before the clip
        [{"op": "split_clip", "lane_id": "l1", "clip_id": "c1", "at": 2.0, "new_clip_id": "c2"}],   # id already used
        [{"op": "duplicate_clip", "lane_id": "l1", "clip_id": "c1", "timeline_start": 9.0, "new_clip_id": "c2"}],
        [{"op": "set_lane_gain", "lane_id": "l1", "gain": 3.0}],                                   # above 2
        [{"op": "set_lane_pan", "lane_id": "l1", "pan": 1.5}],
        [{"op": "set_tempo", "bpm": 500}],
        [{"op": "set_loop_region", "enabled": True, "start": 3.0, "end": 1.0}],
        [{"op": "set_tempo", "bpm": 120, "lane_id": "l1"}],                                         # extra field
        [{"op": "reverse_clip", "lane_id": "l1", "clip_id": "c1"}],                                 # not an op
        [{"op": "set_loop_region", "enabled": "yes", "start": 1.0, "end": 3.0}],                   # not a bool
    ]
    for ops in bad_ops:
        r = await t(c, "timeline_propose_edit", project_id=1, ops=ops)
        assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT", ops
    assert not be.writes("/api/projects"), "every refusal happened before any write"


async def test_split_refuses_note_clips(env):
    be, c = env
    be.project["data"]["lanes"][0]["clips"][0].update(type="midi", notes=[{"note": 60, "start": 0, "dur": 1}])
    r = await t(c, "timeline_propose_edit", project_id=1, ops=[
        {"op": "split_clip", "lane_id": "l1", "clip_id": "c1", "at": 2.0, "new_clip_id": "c7"}])
    assert r["ok"] is False and r["error"]["code"] == "INVALID_INPUT" and "note clips" in r["error"]["message"]


# ---------------------------------------------------------------- library search: tags, paging, D-C7 (conftest FakeBackend)

async def test_library_search_matches_tags_and_pages(client):
    first = await call(client, "library_search", query="jazz", limit=10)
    assert first["total"] == 30 and len(first["tracks"]) == 10 and first["next_cursor"] == "10"
    assert all(t["id"] % 2 == 1 and "jazz" in t["tags"] for t in first["tracks"]), "a tag match, not a title or lyric match"
    ids, cursor = [], None
    while True:
        page = await call(client, "library_search", query="jazz", limit=7, **({"cursor": cursor} if cursor else {}))
        ids += [t["id"] for t in page["tracks"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert ids == list(range(1, 61, 2)), "every match exactly once across pages"


async def test_library_search_every_word_and_lyrics_and_cursor(client):
    both = await call(client, "library_search", query="la  LA")
    assert both["total"] == 60 and "lyrics" not in both["tracks"][0] and len(both["tracks"][0]["lyrics_preview"]) <= 120
    assert (await call(client, "library_search", query="jazz nosuchword"))["total"] == 0
    assert (await call(client, "library_search", cursor="abc"))["error"]["code"] == "INVALID_INPUT"


async def test_d_c7_unknown_and_mistyped_parameters_on_the_real_surface(client):
    res = await client.call_tool("library_search", {"query": "", "path": "C:\\x"})
    body = res.structured_content
    assert res.is_error is True and body["error"]["code"] == "UNKNOWN_PARAMETER"
    assert body["error"]["details"]["unknown_parameters"] == ["path"] and "C:" not in json.dumps(body)
    bad = (await client.call_tool("job_status", {"job_id": "abc"})).structured_content
    assert bad["ok"] is False and bad["error"]["code"] == "INVALID_INPUT" and bad["error"]["details"]["fields"] == ["job_id"]
