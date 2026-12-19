"""VID-034 (conditional row): POST .../cuesheet/draft with use_llm=true goes through the app's local prompt assistant.
The assistant HTTP call is replaced here by an in-process fake (no model, no network): this file proves the wiring,
validation and fallback. The real-model run is in qa/evidence/5090/audit/batchL_dl/."""
from __future__ import annotations

import io
import json

from app.video_score import cue_llm

from .test_wp08_api import B, ATT, CLIP, env, flow, pytestmark  # noqa: F401  (fixtures)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(reply_cues, seen):
    def fake(req, timeout=None):
        seen.append(json.loads(req.data.decode()))
        return _Resp(json.dumps({"task": "cue-sheet", "fields": {"cues": reply_cues}, "tokens": 12, "took_ms": 5,
                                 "device": "cuda", "model": "Qwen/test"}).encode())
    return fake


async def _ready():
    return None


def test_llm_on_applies_valid_titles_and_reports_it(env, flow, monkeypatch):
    c = env.client
    monkeypatch.setattr(cue_llm, "ensure_ready", _ready)
    seen: list = []
    monkeypatch.setattr(cue_llm.urllib.request, "urlopen", _fake_urlopen([{"idx": 0, "title": "Dawn arrival", "prompt_hint": "soft strings"}], seen))
    r = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "warm strings", "use_llm": True})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["report"]["llm"] == "used" and j["report"]["llm_detail"]["model"] == "Qwen/test"
    assert j["cuesheet"]["cues"][0]["title"] == "Dawn arrival"
    sent = json.loads(seen[0]["idea"])
    assert seen[0]["task"] == "cue-sheet" and sent["brief"] == "warm strings" and sent["cues"]
    assert set(sent["cues"][0]) == {"idx", "role", "start_s", "end_s", "intensity"}   # no paths / ids / media names are sent


def test_llm_failure_falls_back_to_the_deterministic_draft_and_says_so(env, flow, monkeypatch):
    c = env.client
    monkeypatch.setattr(cue_llm, "ensure_ready", _ready)
    off = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "x", "use_llm": False}).json()

    def boom(req, timeout=None):
        raise OSError("assistant went away")
    monkeypatch.setattr(cue_llm.urllib.request, "urlopen", boom)
    r = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "x", "use_llm": True})
    assert r.status_code == 200, r.text
    assert r.json()["report"]["llm"] == "fallback_deterministic" and r.json()["report"]["llm_detail"] == {}
    assert [x["title"] for x in r.json()["cuesheet"]["cues"]] == [x["title"] for x in off["cuesheet"]["cues"]]
    # out-of-range idx from the model is rejected by the validator, not applied
    monkeypatch.setattr(cue_llm.urllib.request, "urlopen", _fake_urlopen([{"idx": 99, "title": "Nope"}], []))
    r2 = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "x", "use_llm": True})
    assert r2.json()["report"]["llm"] == "fallback_deterministic"
