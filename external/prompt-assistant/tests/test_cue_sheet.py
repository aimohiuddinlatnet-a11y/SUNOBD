"""The "cue-sheet" task (VID-034) with a fake model: accepted replies, ones asked for again, what it returns."""
from __future__ import annotations

import json

import pytest

from prompt_assistant import tasks


def fake(*replies: str):
    calls: list[dict] = []

    def generate(system: str, user: str, max_new: int, temperature: float, seed: int | None):
        calls.append({"system": system, "user": user, "seed": seed})
        return replies[min(len(calls) - 1, len(replies) - 1)], 10

    generate.calls = calls  # type: ignore[attr-defined]
    return generate


IDEA = json.dumps({"mode": "scene_sync", "brief": "warm strings", "cues": [
    {"idx": 0, "role": "opening", "start_s": 0, "end_s": 4, "intensity": 0.2},
    {"idx": 1, "role": "peak", "start_s": 4, "end_s": 9, "intensity": 0.9}]})


def test_task_is_listed():
    assert "cue-sheet" in tasks.TASKS


def test_good_reply_is_cleaned_and_returned():
    g = fake('{"cues": [{"idx": 0, "title": "\\"Quiet [dawn]\\"", "prompt_hint": "soft strings"}, {"idx": 1, "title": "Big arrival"}]}')
    out = tasks.run("cue-sheet", g, IDEA)
    assert out == {"cues": [{"idx": 0, "title": "Quiet dawn", "prompt_hint": "soft strings"}, {"idx": 1, "title": "Big arrival"}]}


def test_reply_missing_a_cue_is_asked_again_then_fails():
    g = fake('{"cues": [{"idx": 0, "title": "Only one"}]}')
    with pytest.raises(tasks.TaskError):
        tasks.run("cue-sheet", g, IDEA)
    assert len(g.calls) == 3


def test_unknown_idx_is_dropped_and_bad_input_is_refused():
    g = fake('{"cues": [{"idx": 7, "title": "Ghost"}, {"idx": 0, "title": "A"}, {"idx": 1, "title": "B"}]}')
    assert [c["idx"] for c in tasks.run("cue-sheet", g, IDEA)["cues"]] == [0, 1]
    with pytest.raises(tasks.TaskError):
        tasks.run("cue-sheet", fake("{}"), "not json")
