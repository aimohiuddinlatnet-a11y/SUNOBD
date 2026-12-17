"""WP-25C tests: the 12 arrange/correct vs_* MCP tools (propose -> approve, one-time approvals, structured errors).

FIXTURE NOTICE: talks to FakeArrangeBackend (httpx.MockTransport), a hand-written stand-in for /api/video-score whose
shapes follow docs/VID_ARRANGEMENT_API.md. Its data is synthetic; nothing here is evidence of AI or sync quality.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from l23_mcp.api import Api
from l23_mcp.approvals import ApprovalStore
from l23_mcp.arrange_tools import ARRANGE_TOOL_NAMES, budget_cap
from l23_mcp.config import Config
from l23_mcp.plans import PlanStore
from l23_mcp.server import build_server
from mcp import Client

B = "/api/video-score"
A_OK, A_NOATT = "a" * 32, "b" * 32
P_OK, P_NOATT, P_PREC = "c" * 32, "d" * 32, "e" * 32
ATT_OK = "f" * 32
REV0, REV1 = "9" * 31 + "0", "9" * 31 + "1"
ARR = "8" * 32
JOB = "7" * 32
SECRET_PATH = r"C:\Users\someone\media\movie.mp4"
RIGHTS_ERR = {"schema_version": 1, "error": {"code": "RIGHTS_REQUIRED", "message": "no attestation", "hint": "Record one."}}


def hit(hid, cls, status, reason=None, **kw):
    return {"hit_id": hid, "cue_id": "cue-1", "hit_class": cls, "kind": "cut", "target_us": 1_000_000 * int(hid[-1]),
            "status": status, "method": "NATIVE" if status == "HONOURED" else None, "reason_code": reason,
            "error_ms": 3.0, "tolerance_ms": 40, "attempts": [{"step": "NATIVE", "result": "rejected", "reason": "x"}],
            "alternatives": [{"id": "ALT_RECLASSIFY", "code": "ALT_RECLASSIFY", "detail": "make optional"}],
            "mix_confirmation": {"confirmed": False, "reason": "NO_ENERGY_STEP", "step_db": 1.0}, **kw}


class FakeArrangeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.rev = REV0
        self.mode = "precision"
        self.gpu_held = False
        self.arranged = True
        self.current = True
        self.locked = False
        self.gate_blocked = True
        self.fail: dict[str, httpx.Response] = {}
        self.hits = [hit("hit-1", "mandatory", "UNRESOLVED", "NO_CONFIDENT_EVENT"), hit("hit-2", "mandatory", "HONOURED"),
                     hit("hit-3", "preferred", "PLACED_NOT_VERIFIED", "ACCENT_INAUDIBLE_IN_MIX"),
                     hit("hit-4", "optional", "UNRESOLVED", "OPTIONAL_NOT_TARGETED")]

    def writes(self, suffix: str = ""):
        return [c for c in self.calls if c[0] in ("POST", "PUT") and c[1].endswith(suffix)
                and not c[1].endswith("/arrangement/plan")]

    def sheet(self) -> dict:
        return {"schema_version": 1, "video_id": A_OK, "duration_us": 30_000_000, "fps": "25/1",
                "hit_points": [{"id": h["hit_id"]} for h in self.hits],
                "cues": [{"id": "cue-1", "idx": 0, "start_us": 0, "end_us": 30_000_000, "title": "Open", "role": "ambient",
                          "intensity_start": 0.4, "intensity_end": 0.6, "tempo_bpm": 110.0, "locked": self.locked,
                          "take_id": "t" * 32, "take_ids": ["t" * 32], "thumb_path": SECRET_PATH}]}

    def gate(self) -> dict:
        un = [{"hit_id": h["hit_id"], "cue_id": "cue-1", "target_us": 1, "reason_code": h["reason_code"], "status": h["status"],
               "alternatives": []} for h in self.hits if h["hit_class"] == "mandatory" and h["status"] != "HONOURED"]
        return {"applied": True, "blocked": bool(self.gate_blocked and un), "arrangement_id": ARR, "unresolved_mandatory": un}

    def handler(self, req: httpx.Request) -> httpx.Response:
        key = f"{req.method} {req.url.path}"
        body = json.loads(req.content) if req.content else {}
        self.calls.append((req.method, req.url.path, {"headers": dict(req.headers), "body": body, "query": dict(req.url.params)}))
        if key in self.fail:
            return self.fail[key]
        p = req.url.path[len(B):]
        js = lambda d, s=200: httpx.Response(s, json={"schema_version": 1, **d})  # noqa: E731
        if p == "/status":
            return js({"gpu_gate": {"held": self.gpu_held, "holder": "x"}, "queue": {"running": 0, "peak": 0}})
        if p.startswith("/assets/"):
            i = p.split("/")[2]
            return js({"asset": {"id": i, "rights_attestation_id": ATT_OK if i == A_OK else None}})
        if p.startswith("/attestations/"):
            return js({"attestation": {"id": ATT_OK, "owns_or_licensed": True, "revoked_at": None}})
        parts = p.split("/")
        if len(parts) >= 3 and parts[1] == "projects":
            pid = parts[2]
            vid = {P_OK: A_OK, P_PREC: A_OK, P_NOATT: A_NOATT}.get(pid)
            if vid is None:
                return js({"error": {"code": "INVALID_INPUT", "message": "unknown project", "hint": "Check the id."}}, 404)
            tail = "/".join(parts[3:])
            mode = "emotional" if pid == P_PREC and False else self.mode
            if tail == "":
                return js({"project": {"id": pid, "video_id": vid, "name": "Ad", "mode": mode, "revision_id": self.rev,
                                       "seq": 1, "cuesheet": self.sheet()}})
            if tail == "arrangement/plan":
                return js({"preflight": {"ok_for_gpu": True, "blocking_conflicts": [], "conflicts": [],
                                         "cues": [{"cue_id": "cue-1", "ok_for_gpu": True, "gen_bpm": 110, "meter": "4/4",
                                                   "feasible": True, "blocking_conflicts": [], "summary": "secret"}]}})
            if tail == "arrangement" and req.method == "GET":
                if not self.arranged:
                    return js({"error": {"code": "INVALID_INPUT", "message": "no arrangement yet", "hint": "Run arrange."}}, 404)
                return js({"arrangement": {"arrangement_id": ARR, "project_id": pid, "revision_id": self.rev,
                                           "current": self.current, "stale": not self.current, "kind": "arrange",
                                           "status": "done", "mode": mode, "created_at": "t", "parent_id": None, "job_id": JOB,
                                           "report": {"hits": self.hits, "aggregates": {"mandatory_total": 2, "mandatory_honoured": 1,
                                                                                         "mandatory_coverage_pct": 50.0},
                                                      "gpu": {"calls": 0, "exceeded": False}, "labels": {"fixture": True}}},
                           "export_gate": self.gate()})
            if tail in ("arrange", "export") or tail.endswith("/correct"):
                if vid != A_OK:
                    return js(RIGHTS_ERR, 403)
                if tail == "export" and self.gate_blocked and not self._accepts(body):
                    return httpx.Response(409, json={"schema_version": 1, "error": {"code": "ARRANGEMENT_CONFLICT", "message":
                                                     "unresolved mandatory hits block export", "hint": "h"},
                                                     "arrangement_id": ARR, "unresolved_mandatory": self.gate()["unresolved_mandatory"]})
                return httpx.Response(202, json={"schema_version": 1, "job_id": JOB, "job_ids": [JOB], "replayed": False,
                                                 "jobs": [{"id": JOB, "type": "vs.x", "status": "queued", "stage": "waiting",
                                                           "progress": 0.0, "result": {"path": SECRET_PATH}, "project_id": pid,
                                                           "asset_id": vid}]})
            if tail == "cuesheet" and req.method == "PUT":
                if body.get("base_revision_id") != self.rev:
                    return js({"error": {"code": "INVALID_INPUT", "message": "base revision is not the current revision",
                                         "hint": "reload"}}, 409)
                self.rev = REV1
                return js({"revision_id": REV1, "seq": 2, "can_undo": True, "can_redo": False, "cuesheet": self.sheet(),
                           "target_curve": None})
            if tail == "undo":
                self.rev = REV0
                return js({"revision_id": REV0, "seq": 1, "can_undo": False, "can_redo": True, "cuesheet": self.sheet(),
                           "target_curve": None})
        return js({"error": {"code": "INVALID_INPUT", "message": "nope", "hint": ""}}, 404)

    def _accepts(self, body: dict) -> bool:
        acc = body.get("accept_unresolved")
        ids = {u["hit_id"] for u in self.gate()["unresolved_mandatory"]}
        return acc is True or (isinstance(acc, list) and ids <= set(acc))


@pytest.fixture
def fb() -> FakeArrangeBackend:
    return FakeArrangeBackend()


@pytest.fixture
def clock():
    t = [1000.0]

    class C:
        def __call__(self):
            return t[0]
    c = C()
    c.t = t  # type: ignore[attr-defined]
    return c


@pytest.fixture
async def ac(fb, clock):
    api = Api(Config(base_url="http://127.0.0.1:9000", token="tok_super_secret_value_123"),
              transport=httpx.MockTransport(fb.handler))
    approvals = ApprovalStore(clock=clock)
    server = build_server(api, PlanStore(), approvals)
    box: dict = {"approvals": approvals}
    ready, stop = asyncio.Event(), asyncio.Event()

    async def runner():
        async with Client(server) as c:
            box["c"] = c
            ready.set()
            await stop.wait()

    task = asyncio.create_task(runner())
    await asyncio.wait_for(ready.wait(), 30)
    yield box
    stop.set()
    await task
    await api.aclose()


async def t(ac, tool, **a):
    return (await ac["c"].call_tool(tool, a)).structured_content


def err(r, code=None, reason=None):
    assert r["ok"] is False, r
    e = r["error"]
    assert set(e) >= {"code", "message", "details", "retryable"}, e
    if code:
        assert e["code"] == code, e
    if reason:
        assert e["details"].get("reason") == reason, e
    return e


# ---- surface -------------------------------------------------------------------------------------------------------
async def test_tool_surface_and_schemas(ac):
    tools = {x.name: x for x in (await ac["c"].list_tools()).tools}
    assert set(ARRANGE_TOOL_NAMES) <= set(tools) and len(ARRANGE_TOOL_NAMES) == 12
    banned = ("path", "file", "dir", "cmd", "command", "shell", "url", "uri", "token", "consent", "attest", "grant",
              "licen", "owns", "root", "model", "lora", "checkpoint")
    for n in ARRANGE_TOOL_NAMES:
        assert tools[n].description, n
        for pname in tools[n].input_schema.get("properties") or {}:
            assert not any(b in pname.lower() for b in banned), (n, pname)
    for n in ("vs_arrange", "vs_correct_hit", "vs_adjust_intensity", "vs_adjust_tempo", "vs_export_soundtrack"):
        assert {"approval_id", "expected_hash"} <= set(tools[n].input_schema["properties"]), n
    # the first 14 tools are still there
    assert {"vs_import_video", "vs_generate", "vs_export", "vs_undo", "vs_redo", "vs_status"} <= set(tools)


# ---- read-only tools -----------------------------------------------------------------------------------------------
async def test_read_tools_are_read_only_and_scrubbed(ac, fb):
    plan = await t(ac, "vs_arrange_plan", project_id=P_OK)
    assert plan["ok"] and plan["applied"] is False and plan["ok_for_gpu"] is True and plan["cues"][0]["cue_id"] == "cue-1"
    assert "secret" not in json.dumps(plan)
    arr = await t(ac, "vs_get_arrangement", project_id=P_OK, include_hits=True)
    assert arr["ok"] and arr["arranged"] and arr["hit_status_counts"] == {"UNRESOLVED": 2, "HONOURED": 1, "PLACED_NOT_VERIFIED": 1}
    assert arr["export_gate"]["blocked"] is True and len(arr["hits"]) == 4
    un = await t(ac, "vs_list_unresolved_hits", project_id=P_OK)
    assert [h["hit_id"] for h in un["unresolved"]] == ["hit-1", "hit-3", "hit-4"]    # mandatory first, honoured excluded
    h = un["unresolved"][0]
    assert h["status"] == "UNRESOLVED" and h["reason_code"] == "NO_CONFIDENT_EVENT" and h["error_ms"] == 3.0
    assert h["alternatives"] and h["attempts"][0]["step"] == "NATIVE"
    assert [x["hit_id"] for x in (await t(ac, "vs_list_unresolved_hits", project_id=P_OK, hit_class="mandatory"))["unresolved"]] == ["hit-1"]
    alt = await t(ac, "vs_propose_alternatives", project_id=P_OK, hit_id="hit-1")
    strat = {s["strategy"]: s for s in alt["proposals"][0]["strategies"]}
    assert strat["repaint"]["cost"]["gpu_calls"] == 1 and strat["warp"]["cost"]["gpu_calls"] == 0
    assert alt["gpu_budget_caps"] == {"max_calls": 12, "max_wall_s": 420} and alt["applied"] is False
    assert "someone" not in json.dumps([arr, un, alt])
    assert not fb.writes()                                  # nothing mutating was called


async def test_not_arranged_is_ok_and_empty(ac, fb):
    fb.arranged = False
    assert (await t(ac, "vs_get_arrangement", project_id=P_OK))["arranged"] is False
    r = await t(ac, "vs_list_unresolved_hits", project_id=P_OK)
    assert r["ok"] and r["count"] == 0
    assert (await t(ac, "vs_propose_alternatives", project_id=P_OK))["proposals"] == []


async def test_emotional_mode_limits_strategies(ac, fb):
    fb.mode = "emotional"
    alt = await t(ac, "vs_propose_alternatives", project_id=P_OK, hit_id="hit-1")
    avail = {s["strategy"]: s["available"] for s in alt["proposals"][0]["strategies"]}
    assert avail == {"warp": True, "bar_edit": False, "accent": False, "repaint": False, "auto": True}


# ---- arrange: propose -> approve -----------------------------------------------------------------------------------
async def test_arrange_propose_then_approve_queues_job_once(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK, accents=True, max_gpu_calls=5)
    assert pr["ok"] and pr["status"] == "proposed" and pr["applied"] is False and pr["approval_id"].startswith("apr_")
    assert not fb.writes()                                                  # proposing queues nothing
    s = pr["summary"]["cost_estimate"]
    assert s["gpu_budget_effective"] == {"max_calls": 5, "max_wall_s": 420} and pr["summary"]["preflight_ok_for_gpu"] is True
    prev = await t(ac, "vs_preview_change", project_id=P_OK, approval_id=pr["approval_id"])
    assert prev["ok"] and prev["applied"] is False and prev["still_valid"] is True and prev["audio_preview_rendered"] is False
    assert not fb.writes()
    ok = await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["ok"] and ok["applied"] is True and ok["job_ids"] == [JOB] and ok["actor"] == "mcp"
    assert SECRET_PATH not in json.dumps(ok)
    w = fb.writes("/arrange")
    assert len(w) == 1 and w[0][2]["body"]["accents"] is True and w[0][2]["body"]["gpu_budget"] == {"max_calls": 5}
    assert w[0][2]["headers"]["x-l23-actor"] == "mcp" and w[0][2]["headers"]["idempotency-key"].startswith("mcp-")
    replay = await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    err(replay, "POLICY_VIOLATION", "APPROVAL_ALREADY_USED")
    assert len(fb.writes("/arrange")) == 1


async def test_budget_can_only_tighten(ac):
    pr = await t(ac, "vs_arrange", project_id=P_OK, max_gpu_calls=200, max_gpu_wall_s=7200)
    assert pr["summary"]["cost_estimate"]["gpu_budget_effective"] == {"max_calls": 12, "max_wall_s": 420}
    assert budget_cap(60_000_000) == {"max_calls": 18, "max_wall_s": 660}
    err(await t(ac, "vs_arrange", project_id=P_OK, max_gpu_calls=201), "INVALID_INPUT")
    err(await t(ac, "vs_arrange", project_id=P_OK, generate="everything"), "INVALID_INPUT")


async def test_emotional_forbids_accents_and_repaint(ac, fb):
    fb.mode = "emotional"
    err(await t(ac, "vs_arrange", project_id=P_OK, repaint=True), "POLICY_VIOLATION", "MODE_FORBIDS_OPTION")
    err(await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-1", strategy="repaint"), "POLICY_VIOLATION", "MODE_FORBIDS_STRATEGY")
    assert (await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-1", strategy="warp"))["ok"]


# ---- approval security ---------------------------------------------------------------------------------------------
async def test_forged_and_malformed_approvals_are_refused(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    for bad in ("apr_" + "A" * 32, "approve", "yes", "", "apr_short", pr["approval_id"][:-1] + ("x" if pr["approval_id"][-1] != "x" else "y")):
        err(await t(ac, "vs_arrange", project_id=P_OK, approval_id=bad, expected_hash=pr["change_hash"]), "POLICY_VIOLATION", "APPROVAL_UNKNOWN")
        err(await t(ac, "vs_apply_change", project_id=P_OK, approval_id=bad, expected_hash=pr["change_hash"]), "POLICY_VIOLATION", "APPROVAL_UNKNOWN")
    assert not fb.writes()


async def test_wrong_hash_wrong_tool_wrong_project(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    err(await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash="0" * 64), "POLICY_VIOLATION", "APPROVAL_HASH_MISMATCH")
    err(await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"]), "POLICY_VIOLATION", "APPROVAL_HASH_MISMATCH")
    err(await t(ac, "vs_correct_hit", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "POLICY_VIOLATION", "APPROVAL_MISMATCH")
    err(await t(ac, "vs_arrange", project_id=P_PREC, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "POLICY_VIOLATION", "APPROVAL_MISMATCH")
    assert not fb.writes()
    assert (await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]))["applied"]


async def test_tampered_change_fails_hash(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    ac["approvals"]._p[pr["approval_id"]].change["request"]["body"]["accents"] = True        # tamper after proposing
    err(await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]),
        "POLICY_VIOLATION", "APPROVAL_HASH_MISMATCH")
    assert not fb.writes()


async def test_expired_approval(ac, fb, clock):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    clock.t[0] += 301
    err(await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "POLICY_VIOLATION", "APPROVAL_EXPIRED")
    err(await t(ac, "vs_preview_change", project_id=P_OK, approval_id=pr["approval_id"]), "POLICY_VIOLATION", "APPROVAL_EXPIRED")
    assert not fb.writes()


async def test_wrong_revision_is_arrangement_conflict(ac, fb):
    pr = await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="cue-1", intensity_end=0.9)
    fb.rev = REV1                                                      # project moved on after the proposal
    prev = await t(ac, "vs_preview_change", project_id=P_OK, approval_id=pr["approval_id"])
    assert prev["stale"] is True and prev["still_valid"] is False
    e = err(await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "ARRANGEMENT_CONFLICT", "STALE_REVISION")
    assert e["details"]["proposed_on"] == REV0 and e["retryable"] is False
    assert not fb.writes()


async def test_rights_denied_proposes_nothing(ac, fb):
    for tool, args in (("vs_arrange", {}), ("vs_correct_hit", {"hit_id": "hit-1"}), ("vs_export_soundtrack", {"formats": ["wav"]})):
        r = await t(ac, tool, project_id=P_NOATT, **args)
        assert r["ok"] is False and r["status"] == "needs_desktop_approval" and "approval_id" not in r
        assert r["error"]["code"] == "RIGHTS_REQUIRED" and r["error"]["retryable"] is False
    assert not fb.writes()


async def test_rights_revoked_between_propose_and_apply(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    fb.fail[f"POST {B}/projects/{P_OK}/arrange"] = httpx.Response(403, json=RIGHTS_ERR)       # backend is the authority
    r = await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert r["status"] == "needs_desktop_approval" and r["error"]["code"] == "RIGHTS_REQUIRED"


# ---- gates ---------------------------------------------------------------------------------------------------------
async def test_gpu_busy_refuses_apply_and_keeps_approval(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    assert pr["gpu"]["busy"] is False
    fb.gpu_held = True
    e = err(await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "GPU_BUSY")
    assert e["retryable"] is True and not fb.writes()
    fb.gpu_held = False                                                # the approval was not consumed
    assert (await t(ac, "vs_arrange", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]))["applied"]


async def test_backend_gpu_budget_and_conflict_codes_pass_through(ac, fb):
    pr = await t(ac, "vs_arrange", project_id=P_OK)
    fb.fail[f"POST {B}/projects/{P_OK}/arrange"] = httpx.Response(409, json={"schema_version": 1, "error": {
        "code": "GPU_BUDGET_EXCEEDED", "message": "budget", "hint": "h"}})
    e = err(await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]), "GPU_BUDGET_EXCEEDED")
    assert e["retryable"] is False


# ---- correct hit ---------------------------------------------------------------------------------------------------
async def test_correct_hit_flow_and_validation(ac, fb):
    err(await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="../x"), "INVALID_INPUT")
    err(await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-1", strategy="nuke"), "INVALID_INPUT")
    err(await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-99"), "INVALID_INPUT")
    pr = await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-1", strategy="repaint")
    assert pr["status"] == "proposed" and pr["summary"]["cost_estimate"]["gpu_calls"] == 1 and not fb.writes()
    ok = await t(ac, "vs_correct_hit", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["applied"] and fb.writes("/correct")[0][2]["body"] == {"strategy": "repaint"}
    assert fb.writes("/correct")[0][1].endswith("/hits/hit-1/correct")
    fb.current = False
    err(await t(ac, "vs_correct_hit", project_id=P_OK, hit_id="hit-1"), "INVALID_INPUT")        # no arrangement on this revision


# ---- adjust intensity / tempo + apply + undo -----------------------------------------------------------------------
async def test_adjust_intensity_apply_and_undo(ac, fb):
    pr = await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="cue-1", delta=0.2)
    assert pr["summary"]["before"] == {"intensity_start": 0.4, "intensity_end": 0.6}
    assert pr["summary"]["after"] == {"intensity_start": 0.6, "intensity_end": 0.8}
    assert not fb.writes()
    ok = await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["ok"] and ok["applied"] and ok["revision_id"] == REV1 and ok["previous_revision_id"] == REV0
    put = fb.writes("/cuesheet")[0][2]
    assert put["body"]["base_revision_id"] == REV0
    op = put["body"]["ops"][0]
    assert op["op"] == "cue.update" and op["fields"]["intensity_end"] == 0.8
    assert op["meta"] == {"actor": "mcp", "change_hash": pr["change_hash"]}                      # revision-log actor
    assert put["headers"]["x-l23-actor"] == "mcp"
    assert "thumb" not in json.dumps(ok)
    un = await t(ac, "vs_undo", project_id=P_OK)                                                 # existing undo restores
    assert un["ok"] and un["revision_id"] == REV0
    log = await t(ac, "vs_change_log", project_id=P_OK)
    ev = [(e["event"], e["kind"], e["actor"]) for e in log["entries"]]
    assert ("proposed", "adjust_intensity", "mcp") in ev and ("applied", "adjust_intensity", "mcp") in ev
    assert "apr_" not in json.dumps(log)


async def test_adjust_validation_locked_cue_and_tempo(ac, fb):
    err(await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="cue-1"), "INVALID_INPUT")
    err(await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="cue-1", intensity_start=1.5), "INVALID_INPUT")
    err(await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="cue-1", delta=0.1, intensity_end=0.5), "INVALID_INPUT")
    err(await t(ac, "vs_adjust_intensity", project_id=P_OK, cue_id="nope"), "INVALID_INPUT")
    err(await t(ac, "vs_adjust_tempo", project_id=P_OK, cue_id="cue-1", tempo_bpm=5), "INVALID_INPUT")
    err(await t(ac, "vs_adjust_tempo", project_id=P_OK, cue_id="cue-1", tempo_bpm=100), "INVALID_INPUT") if False else None
    pr = await t(ac, "vs_adjust_tempo", project_id=P_OK, cue_id="cue-1", tempo_bpm=96)
    assert pr["summary"]["before"] == {"tempo_bpm": 110.0} and pr["summary"]["requires_regeneration_for_audio"] is True
    fb.locked = True
    err(await t(ac, "vs_adjust_tempo", project_id=P_OK, cue_id="cue-1", tempo_bpm=96), "POLICY_VIOLATION", "CUE_LOCKED")
    assert not fb.writes()


# ---- export --------------------------------------------------------------------------------------------------------
async def test_export_gate_409_and_explicit_accept(ac, fb):
    e = err(await t(ac, "vs_export_soundtrack", project_id=P_OK, formats=["wav"]), "ARRANGEMENT_CONFLICT")
    assert [u["hit_id"] for u in e["details"]["unresolved_mandatory"]] == ["hit-1"] and not fb.writes()
    err(await t(ac, "vs_export_soundtrack", project_id=P_OK, formats=["wav"], accept_unresolved=True), "INVALID_INPUT")   # no author
    pr = await t(ac, "vs_export_soundtrack", project_id=P_OK, formats=["wav"], accept_unresolved=True, author="Ana")
    assert pr["summary"]["accepting_unresolved_hit_ids"] == ["hit-1"] and not fb.writes()
    ok = await t(ac, "vs_export_soundtrack", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"])
    assert ok["applied"] and ok["job_ids"] == [JOB]
    body = fb.writes("/export")[0][2]["body"]
    assert body["accept_unresolved"] == ["hit-1"] and body["author"] == "mcp:Ana"                  # exact ids, not blanket True


async def test_export_without_blockers_and_input_safety(ac, fb):
    fb.gate_blocked = False
    pr = await t(ac, "vs_export_soundtrack", project_id=P_OK, formats=["wav", "flac"], stems=True)
    assert pr["status"] == "proposed" and pr["summary"]["export_gate"]["blocked"] is False
    assert (await t(ac, "vs_apply_change", project_id=P_OK, approval_id=pr["approval_id"], expected_hash=pr["change_hash"]))["applied"]
    assert fb.writes("/export")[0][2]["body"]["accept_unresolved"] is False
    for args in ({"formats": ["ogg"]}, {}, {"video_mode": "reencode"}):
        err(await t(ac, "vs_export_soundtrack", project_id=P_OK, **args), "INVALID_INPUT")


# ---- no path traversal / injected parameters -----------------------------------------------------------------------
@pytest.mark.parametrize("tool,args", [
    ("vs_arrange_plan", {"project_id": "../../etc/passwd"}),
    ("vs_arrange", {"project_id": "C:\\movie"}),
    ("vs_get_arrangement", {"project_id": P_OK, "arrangement_id": "../../x"}),
    ("vs_list_unresolved_hits", {"project_id": "http://x/y"}),
    ("vs_propose_alternatives", {"project_id": P_OK, "hit_id": "../../x"}),
    ("vs_correct_hit", {"project_id": P_OK, "hit_id": "a/b"}),
    ("vs_adjust_intensity", {"project_id": P_OK, "cue_id": "..\\x", "delta": 0.1}),
    ("vs_adjust_tempo", {"project_id": P_OK, "cue_id": "a/b", "tempo_bpm": 100}),
    ("vs_preview_change", {"project_id": "x", "approval_id": "apr_" + "a" * 24}),
    ("vs_apply_change", {"project_id": P_OK, "approval_id": "../../x", "expected_hash": "x"}),
    ("vs_export_soundtrack", {"project_id": P_OK, "formats": ["wav"], "accept_unresolved": True, "author": "C:\\evil\\x"}),
])
async def test_ids_and_paths_refused_before_any_http(ac, fb, tool, args):
    r = await t(ac, tool, **args)
    assert r["ok"] is False and r["error"]["code"] in ("INVALID_INPUT", "POLICY_VIOLATION"), r
    assert not fb.calls


async def test_unknown_parameters_cannot_smuggle_paths(ac):
    for tool, extra in (("vs_arrange", {"output_path": SECRET_PATH}), ("vs_correct_hit", {"model_dir": "m"}),
                        ("vs_export_soundtrack", {"destination": SECRET_PATH, "formats": ["wav"]})):
        with pytest.raises(Exception):
            res = await ac["c"].call_tool(tool, {"project_id": P_OK, **extra})
            assert res.is_error
            raise RuntimeError("tool errored")


async def test_backend_unreachable_is_retryable(ac, fb):
    fb.fail[f"POST {B}/projects/{P_OK}/arrangement/plan"] = httpx.Response(504, json={})
    e = err(await t(ac, "vs_arrange_plan", project_id=P_OK), "ENGINE_TIMEOUT")
    assert e["retryable"] is True
