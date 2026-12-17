"""Voice module (VOX-001..012, MCP-004 backend side, GPU-005 availability): rights, consent and lifecycle.

FIXTURES ARE SYNTHETIC AND NOT VOICE: every "recording" here is a generated sine/noise WAV, and the only adapter that
returns audio is _SyntheticAdapter, a test double registered for the duration of a test. Nothing here is an AI voice
result and none of it counts as VOX acceptance evidence for audio quality; it proves the gating only.
"""
from __future__ import annotations

import io
import json
import math
import random
import sys
import tempfile
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import ErrorCode, L23Error, register_l23, rights, store, trust, voice, voice_runtime  # noqa: E402

TRUSTED = {trust.UI_SESSION_HEADER: trust.session_secret()}  # per-session secret (D-C3); the static header is gone


# ---------------------------------------------------------------- synthetic, non-voice fixtures
def synth_wav(seconds: float = 4.0, sr: int = 44100, freq: float = 220.0, seed: int = 0, width: int = 2,
              silent: bool = False) -> bytes:
    """SYNTHETIC TEST FIXTURE (sine + noise), not a voice."""
    rng = random.Random(seed)
    n = int(seconds * sr)
    amp = 0 if silent else 8000
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(amp * math.sin(2 * math.pi * freq * i / sr) + (rng.randint(-200, 200) if amp else 0))
            frames += int(v * (256 if width == 3 else 1)).to_bytes(width, "little", signed=True)
        w.writeframes(bytes(frames))
    return buf.getvalue()


class _SyntheticAdapter:
    """TEST DOUBLE. Writes a labelled synthetic sine, never a voice. Production never registers it."""

    def __init__(self, name: str, hold: bool = False):
        self.name, self.hold, self.calls = name, hold, 0

    def check(self) -> dict:
        return {"runtime": self.name, "available": True, "missing": [], "synthetic_test_double": True}

    def run(self, job, inputs, out_dir, should_cancel):
        self.calls += 1
        if self.hold:
            # simulate a revoke arriving while the job runs
            rights.revoke(store.get_voice_profile(job["profile_id"])["consent_id"])
        if job["kind"] == "voice_train":
            (out_dir / "m.pth").write_bytes(b"SYNTHETIC-TEST-MODEL")
            (out_dir / "m.index").write_bytes(b"SYNTHETIC-TEST-INDEX")
            return {"model": out_dir / "m.pth", "index": out_dir / "m.index",
                    "validation": {"holdout_evaluated": True, "synthetic_test_double": True}}
        p = out_dir / "o.wav"
        p.write_bytes(synth_wav(2.0, seed=99))
        t = out_dir / "f0.json"
        t.write_text(json.dumps({"synthetic_test_double": True, "f0": [220.0] * 10}))
        return {"audio": p, "pitch_trace": t, "meta": {"synthetic_test_double": True}}


@pytest.fixture()
def env(monkeypatch):
    d = Path(tempfile.mkdtemp(prefix="l23v_"))
    monkeypatch.setattr(db, "DB_PATH", d / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", d)
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(store, "_ready_for", None)
    # real availability checks, pointed at empty folders: nothing installed
    monkeypatch.setenv("L23_VOICE_VENV", str(d / "no-venv"))
    monkeypatch.setenv("L23_VOICE_MODELS_DIR", str(d / "no-models"))
    monkeypatch.setenv("L23_VOICE_APPROVALS", str(d / "no-approvals.json"))
    app = FastAPI()
    app.include_router(tracks_router)
    register_l23(app)
    db.get_db()
    yield d, TestClient(app)
    for r in list(voice_runtime._registry):
        voice_runtime.unregister(r)
    if db._db is not None:
        db._db.close()


def code_of(fn, *a, **k):
    with pytest.raises(L23Error) as ei:
        fn(*a, **k)
    return ei.value.code


def consent(kind="self", purposes=("render", "preview", "training", "export"), projects=("*",), commercial=False,
            expires=None, approve=True, subject="Fake Singer", doc=None):
    c = store.create_consent(subject, kind, list(purposes), list(projects), commercial, expires,
                             doc if doc is not None else (None if kind == "self" else "signed-form-001"))
    if approve:
        store.review_consent(c["id"], "approve", "fake-reviewer")
    return c


def enrolled(kind="self", **kw):
    """Profile enrolled, challenge recorded and verified, activated."""
    c = consent(kind, **kw)
    p = voice.enroll("Fake voice", "fake-owner", c["id"])
    ch = voice.issue_challenge(p["id"])
    voice.add_asset(p["id"], synth_wav(3, seed=1), "challenge", "mic", challenge_id=ch["id"])
    voice.verify_challenge(ch["id"], "verify", "fake-reviewer")
    voice.activate(p["id"], "fake-reviewer")
    return c, voice.get_profile(p["id"])


# ---------------------------------------------------------------- VOX-001 self enrolment
def test_vox001_self_needs_verified_challenge_and_reviewed_consent(env):
    c = consent(approve=False)
    p = voice.enroll("Me", "me", c["id"])
    assert p["status"] == "disabled" and p["enrollment"] == "pending"
    assert code_of(rights.check_voice_use, p["id"], "render", "x") == ErrorCode.RIGHTS_REQUIRED
    assert code_of(voice.activate, p["id"], "rev") == ErrorCode.RIGHTS_REQUIRED          # consent not reviewed
    store.review_consent(c["id"], "approve", "rev")
    assert code_of(voice.activate, p["id"], "rev") == ErrorCode.RIGHTS_REQUIRED          # no verified challenge
    ch = voice.issue_challenge(p["id"], "bn")
    assert len(ch["phrase"].split()) == 5
    assert code_of(voice.add_asset, p["id"], synth_wav(3), "challenge", "upload", challenge_id=ch["id"]) == ErrorCode.INVALID_INPUT
    voice.add_asset(p["id"], synth_wav(3), "challenge", "mic", challenge_id=ch["id"])
    assert code_of(voice.activate, p["id"], "rev") == ErrorCode.RIGHTS_REQUIRED          # recorded, not verified
    voice.verify_challenge(ch["id"], "verify", "rev")
    assert voice.activate(p["id"], "rev")["status"] == "active"
    assert rights.check_voice_use(p["id"], "render", "x")["id"] == c["id"]


def test_vox001_expired_or_reused_challenge_refused(env):
    c = consent()
    p = voice.enroll("Me", "me", c["id"])
    ch = voice.issue_challenge(p["id"])
    with db._lock:
        cx = store.conn()
        cx.execute("UPDATE voice_challenge SET expires_at=? WHERE id=?",
                   (store.now_iso(datetime.now(timezone.utc) - timedelta(seconds=1)), ch["id"]))
        cx.commit()
    assert code_of(voice.add_asset, p["id"], synth_wav(3), "challenge", "mic", challenge_id=ch["id"]) == ErrorCode.INVALID_INPUT
    ch2 = voice.issue_challenge(p["id"])
    voice.add_asset(p["id"], synth_wav(3, seed=5), "challenge", "mic", challenge_id=ch2["id"])
    assert code_of(voice.add_asset, p["id"], synth_wav(3, seed=6), "challenge", "mic", challenge_id=ch2["id"]) == ErrorCode.INVALID_INPUT


# ---------------------------------------------------------------- VOX-002 collaborator
def test_vox002_collaborator_needs_signed_scope_and_verified_challenge(env, ):
    _, client = env
    c = store.create_consent("Collab", "collaborator", ["render"], ["*"])
    with pytest.raises(L23Error):  # no signed document -> cannot be approved
        store.review_consent(c["id"], "approve", "rev")
    p = voice.enroll("Collab voice", "me", c["id"])
    store.review_consent(c["id"], "approve", "rev", document_ref="signed-scope-17")
    ch = voice.issue_challenge(p["id"])
    voice.add_asset(p["id"], synth_wav(3), "challenge", "mic", challenge_id=ch["id"])
    # verification and activation are trusted-UI only (MCP never sends the header)
    assert client.post(f"/api/l23/voice/challenges/{ch['id']}/review", json={"decision": "verify", "reviewer": "x"}).status_code == 403
    assert client.post(f"/api/l23/voice/profiles/{p['id']}/activate", json={"reviewer": "x"}).status_code == 403
    r = client.post(f"/api/l23/voice/challenges/{ch['id']}/review", json={"decision": "reject", "reviewer": "rev"}, headers=TRUSTED)
    assert r.json()["challenge"]["status"] == "rejected"
    r = client.post(f"/api/l23/voice/profiles/{p['id']}/activate", json={"reviewer": "rev"}, headers=TRUSTED)
    assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED"


def test_vox002_enrol_on_revoked_or_expired_consent_refused(env):
    c = consent()
    rights.revoke(c["id"])
    assert code_of(voice.enroll, "v", "o", c["id"]) == ErrorCode.CONSENT_REVOKED
    c2 = consent(expires=store.now_iso(datetime.now(timezone.utc) - timedelta(days=1)))
    assert code_of(voice.enroll, "v", "o", c2["id"]) == ErrorCode.CONSENT_REVOKED


# ---------------------------------------------------------------- VOX-003 library source + provenance
def test_vox003_library_asset_keeps_provenance_and_needs_rights(env):
    d, client = env
    wav = d / "lib.wav"
    wav.write_bytes(synth_wav(5, seed=3))
    tid = db.insert_track(model="upload", title="t", lyrics="", seed=None, duration_ms=5000, wall_ms=None, params={},
                          audio_path=wav, abc_path=None)
    c = consent(approve=False)
    p = voice.enroll("v", "o", c["id"])
    # reference needs an active profile whose consent covers render
    assert code_of(voice.add_asset_from_library, p["id"], tid, "reference") == ErrorCode.RIGHTS_REQUIRED
    assert code_of(voice.add_asset_from_library, p["id"], tid, "reference", "vocals") == ErrorCode.INVALID_INPUT
    _, p2 = enrolled()
    from app.l23 import source_rights  # WP-03: an uploaded library track needs its own rights attestation first
    assert code_of(voice.add_asset_from_library, p2["id"], tid, "reference") == ErrorCode.RIGHTS_REQUIRED
    source_rights.attest_track(tid, "Fake Holder")
    a = voice.add_asset_from_library(p2["id"], tid, "reference")
    assert a["provenance"]["track_id"] == tid and a["provenance"]["source"] == "library"
    assert a["provenance"]["track_model"] == "upload" and "path" not in json.dumps(a).lower()
    url = f"/api/l23/voice/profiles/{p2['id']}/assets/{a['id']}/audio"
    assert client.get(url).status_code == 403
    r = client.get(url, headers=TRUSTED)
    assert r.status_code == 200 and r.content[:4] == b"RIFF"


# ---------------------------------------------------------------- VOX-004 mic recording
def test_vox004_mic_upload_trim_and_media_checks(env):
    _, client = env
    c = consent()
    p = voice.enroll("v", "o", c["id"])
    url = f"/api/l23/voice/profiles/{p['id']}/assets"
    r = client.post(url, files={"file": ("a.wav", synth_wav(6, width=3), "audio/wav")},
                    data={"role": "sample", "source": "mic", "trim_start_s": "1", "trim_end_s": "4.5"})
    assert r.status_code == 201, r.text
    a = r.json()["asset"]
    assert abs(a["duration_s"] - 3.5) < 0.01 and a["provenance"]["quality"]["bits"] == 24
    r = client.post(url, files={"file": ("a.mp3", b"ID3fake-not-wav" * 50, "audio/mpeg")}, data={"role": "sample", "source": "upload"})
    assert r.status_code == 415 and r.json()["error"]["code"] == "UNSUPPORTED_MEDIA"
    r = client.post(url, files={"file": ("s.wav", synth_wav(4, silent=True), "audio/wav")}, data={"role": "sample", "source": "mic"})
    assert r.json()["error"]["code"] == "QC_FAILED"
    r = client.post(url, files={"file": ("a.wav", synth_wav(4), "audio/wav")}, data={"role": "sample", "source": "library"})
    assert r.status_code == 400


# ---------------------------------------------------------------- VOX-005 consent revision
def test_vox005_reuse_with_new_consent_records_revision(env):
    _, client = env
    c1, p = enrolled()
    c2 = consent()
    other = consent(subject="Someone Else")
    assert client.post(f"/api/l23/voice/profiles/{p['id']}/consent", json={"consent_id": c2["id"], "reviewer": "r"}).status_code == 403
    assert code_of(voice.rebind_consent, p["id"], other["id"], "r") == ErrorCode.RIGHTS_REQUIRED
    rights.revoke(c1["id"])
    assert code_of(rights.check_voice_use, p["id"], "render", "x") == ErrorCode.CONSENT_REVOKED
    r = client.post(f"/api/l23/voice/profiles/{p['id']}/consent", json={"consent_id": c2["id"], "reviewer": "r"}, headers=TRUSTED)
    prof = r.json()["profile"]
    assert prof["consent_revision"] == 2 and prof["consent_id"] == c2["id"] and prof["status"] == "active"
    voice_runtime.register(_SyntheticAdapter("seed_vc"))
    src = voice.add_asset(p["id"], synth_wav(4, seed=11), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=12), "reference", "upload")
    j = voice.submit_job("voice_convert", p["id"], "render", {"source_asset_id": src["id"], "reference_asset_id": ref["id"]})
    assert j["consent_revision"] == 2 and j["consent_id"] == c2["id"]


# ---------------------------------------------------------------- VOX-006 / VOX-007 conversion
def test_vox006_convert_refused_not_available_without_runtime(env):
    _, client = env
    _, p = enrolled()
    src = voice.add_asset(p["id"], synth_wav(4, seed=21), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=22), "reference", "upload")
    body = {"kind": "voice_convert", "voice_profile_id": p["id"], "purpose": "preview",
            "params": {"source_asset_id": src["id"], "reference_asset_id": ref["id"], "preview_seconds": 20}}
    assert client.post("/api/l23/voice/jobs", json=body).status_code == 403  # WP-03: trusted desktop UI only
    r = client.post("/api/l23/voice/jobs", json=body, headers=TRUSTED)
    assert r.status_code == 409 and r.json()["error"]["code"] == "NOT_AVAILABLE"
    assert "owner approval" in r.json()["error"]["message"]            # GPL runtime is approval-gated
    with db._lock:
        assert store.conn().execute("SELECT COUNT(*) FROM voice_job").fetchone()[0] == 0   # nothing queued, no audio
    body["params"]["preview_seconds"] = 45
    assert client.post("/api/l23/voice/jobs", json=body, headers=TRUSTED).json()["error"]["code"] == "INVALID_INPUT"
    body["purpose"] = "training"
    assert client.post("/api/l23/voice/jobs", json=body, headers=TRUSTED).json()["error"]["code"] == "INVALID_INPUT"
    audit = client.get("/api/l23/audit?limit=500").json()
    assert any(e["action"] == "voice_job.refused" and e["details"]["code"] == "NOT_AVAILABLE" for e in audit["items"])


def test_vox006_rights_checked_before_runtime(env):
    c = consent(purposes=("training",))
    p = voice.enroll("v", "o", c["id"])
    assert code_of(voice.submit_job, "voice_convert", p["id"], "render", {}) == ErrorCode.RIGHTS_REQUIRED
    _, p2 = enrolled(purposes=("training",))
    assert code_of(voice.submit_job, "voice_convert", p2["id"], "render", {}) == ErrorCode.RIGHTS_REQUIRED


def test_vox007_generated_song_guide_runs_only_through_adapter_with_rights(env):
    d, _ = env
    _, p = enrolled()
    wav = d / "gen.wav"
    wav.write_bytes(synth_wav(6, seed=31))
    tid = db.insert_track(model="ace_step", title="gen", lyrics="", seed=1, duration_ms=6000, wall_ms=None, params={},
                          audio_path=wav, abc_path=None)
    guide = voice.add_asset_from_library(p["id"], tid, "sample")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=32), "reference", "upload")
    params = {"source_asset_id": guide["id"], "reference_asset_id": ref["id"], "pitch_shift": -2}
    assert code_of(voice.submit_job, "voice_convert", p["id"], "render", params) == ErrorCode.NOT_AVAILABLE
    ad = _SyntheticAdapter("seed_vc")
    voice_runtime.register(ad)
    j = voice.submit_job("voice_convert", p["id"], "render", params)
    done = voice.run_job(j["id"])
    assert done["status"] == "succeeded" and ad.calls == 1
    out = voice.get_profile(p["id"])["outputs"][0]
    prov = voice.output_provenance(out["id"])
    assert prov["ai_voice_conversion"] and prov["params"]["pitch_shift"] == -2 and prov["pitch_trace"]
    assert prov["runtime_licence"] == "GPL-3.0" and prov["adapter_meta"]["synthetic_test_double"]


# ---------------------------------------------------------------- VOX-008 training
def test_vox008_training_splits_rights_and_singer_approval(env):
    _, p = enrolled()
    tr = [voice.add_asset(p["id"], synth_wav(31, seed=40 + i), "train", "mic", take_id=f"take{i}") for i in range(2)]
    ho = voice.add_asset(p["id"], synth_wav(5, seed=50), "holdout", "mic", take_id="take0")
    bad = {"train_asset_ids": [a["id"] for a in tr], "holdout_asset_ids": [ho["id"]]}
    assert code_of(voice.submit_job, "voice_train", p["id"], "training", bad) == ErrorCode.INVALID_INPUT  # same take
    ho2 = voice.add_asset(p["id"], synth_wav(5, seed=51), "holdout", "mic", take_id="take9")
    short = {"train_asset_ids": [tr[0]["id"]], "holdout_asset_ids": [ho2["id"]]}
    assert code_of(voice.submit_job, "voice_train", p["id"], "training", short) == ErrorCode.QC_FAILED
    ok = {"train_asset_ids": [a["id"] for a in tr], "holdout_asset_ids": [ho2["id"]], "epochs": 5}
    assert code_of(voice.submit_job, "voice_train", p["id"], "training", ok) == ErrorCode.NOT_AVAILABLE
    voice_runtime.register(_SyntheticAdapter("rvc"))
    j = voice.submit_job("voice_train", p["id"], "training", ok)
    assert "less than 10 minutes" in " ".join(j["warnings"])
    assert voice.run_job(j["id"])["status"] == "succeeded"
    m = voice.get_profile(p["id"])["models"][0]
    assert m["status"] == "pending_approval" and m["model_sha256"] and m["index_sha256"]
    assert voice.review_model(m["id"], "approve", "singer")["status"] == "approved"
    _, p_no_train = enrolled(purposes=("render",))
    assert code_of(voice.add_asset, p_no_train["id"], synth_wav(31), "train", "mic") == ErrorCode.RIGHTS_REQUIRED


# ---------------------------------------------------------------- VOX-009 inference
def test_vox009_infer_needs_approved_model_with_matching_hashes(env):
    _, p = enrolled()
    voice_runtime.register(_SyntheticAdapter("rvc"))
    tr = [voice.add_asset(p["id"], synth_wav(31, seed=60 + i), "train", "mic", take_id=f"t{i}") for i in range(2)]
    ho = voice.add_asset(p["id"], synth_wav(5, seed=70), "holdout", "mic", take_id="h")
    j = voice.submit_job("voice_train", p["id"], "training",
                         {"train_asset_ids": [a["id"] for a in tr], "holdout_asset_ids": [ho["id"]]})
    voice.run_job(j["id"])
    m = voice.get_profile(p["id"])["models"][0]
    src = voice.add_asset(p["id"], synth_wav(4, seed=71), "sample", "mic")
    params = {"model_id": m["id"], "source_asset_id": src["id"]}
    assert code_of(voice.submit_job, "voice_infer", p["id"], "render", params) == ErrorCode.RIGHTS_REQUIRED  # unapproved
    voice.review_model(m["id"], "approve", "singer")
    j2 = voice.submit_job("voice_infer", p["id"], "render", params)
    assert j2["status"] == "queued"
    (voice.profile_dir(p["id"]) / f"model_{m['model_sha256']}.pth").write_bytes(b"tampered")
    assert code_of(voice.submit_job, "voice_infer", p["id"], "render", params) == ErrorCode.MODEL_MISSING


# ---------------------------------------------------------------- VOX-010 pitch / range
def test_vox010_explicit_semitone_shift_and_range(env):
    _, client = env
    _, p = enrolled()
    url = f"/api/l23/voice/profiles/{p['id']}/settings"
    assert client.patch(url, json={"pitch_shift": 3, "range_low_midi": 55, "range_high_midi": 79}).json()["profile"]["pitch_shift"] == 3
    assert client.patch(url, json={"pitch_shift": 25}).json()["error"]["code"] == "INVALID_INPUT"
    assert client.patch(url, json={"range_low_midi": 80}).json()["error"]["code"] == "INVALID_INPUT"
    assert client.patch(url, json={"pitch_shift": 1.5}).json()["error"]["code"] == "INVALID_INPUT"
    assert client.patch(url, json={"unknown": 1}).json()["error"]["code"] == "INVALID_INPUT"
    voice_runtime.register(_SyntheticAdapter("seed_vc"))
    src = voice.add_asset(p["id"], synth_wav(4, seed=81), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=82), "reference", "upload")
    j = voice.submit_job("voice_convert", p["id"], "render", {"source_asset_id": src["id"], "reference_asset_id": ref["id"]})
    assert j["params"]["pitch_shift"] == 3  # profile default applied explicitly, recorded in the job


# ---------------------------------------------------------------- VOX-011 revocation and deletion
def test_vox011_revoke_denies_queued_cancels_running_quarantines_outputs(env):
    c, p = enrolled()
    voice_runtime.register(_SyntheticAdapter("seed_vc"))
    src = voice.add_asset(p["id"], synth_wav(4, seed=91), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=92), "reference", "upload")
    prm = {"source_asset_id": src["id"], "reference_asset_id": ref["id"]}
    j_done = voice.submit_job("voice_convert", p["id"], "render", prm)
    voice.run_job(j_done["id"])
    out = voice.get_profile(p["id"])["outputs"][0]
    assert (voice.profile_dir(p["id"]) / f"out_{out['sha256']}.wav").is_file()
    j_queued = voice.submit_job("voice_convert", p["id"], "render", prm)
    with db._lock:  # a job some worker already started
        cx = store.conn()
        j_run = voice.submit_job("voice_convert", p["id"], "render", prm)
        cx.execute("UPDATE voice_job SET status='running' WHERE id=?", (j_run["id"],))
        cx.commit()
    rights.revoke(c["id"])
    assert voice.get_job(j_queued["id"])["status"] == "canceled"
    assert voice.get_job(j_run["id"])["status"] == "cancel_requested"
    assert voice.get_profile(p["id"])["outputs"][0]["status"] == "quarantined"
    assert not (voice.profile_dir(p["id"]) / f"out_{out['sha256']}.wav").exists()
    assert code_of(voice.output_audio, out["id"]) == ErrorCode.CONSENT_REVOKED
    assert voice.run_job(j_queued["id"])["status"] == "canceled"  # denied, never reaches the adapter


def test_vox011_revoke_during_run_discards_output(env):
    _, p = enrolled()
    voice_runtime.register(_SyntheticAdapter("seed_vc", hold=True))
    src = voice.add_asset(p["id"], synth_wav(4, seed=93), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=94), "reference", "upload")
    j = voice.submit_job("voice_convert", p["id"], "render", {"source_asset_id": src["id"], "reference_asset_id": ref["id"]})
    assert voice.run_job(j["id"])["status"] == "canceled"
    assert voice.get_profile(p["id"])["outputs"] == []


def test_vox011_delete_removes_private_data_and_derived_tracks(env):
    d, client = env
    _, p = enrolled()
    voice.add_asset(p["id"], synth_wav(4, seed=95), "sample", "mic")
    wav = d / "derived.wav"
    wav.write_bytes(synth_wav(3, seed=96))
    tid = db.insert_track(model="editor", title="d", lyrics="", seed=None, duration_ms=3000, wall_ms=None,
                          params={"l23_voice": {"voice_profile_id": p["id"]}}, audio_path=wav, abc_path=None)
    assert client.get(f"/api/tracks/{tid}/audio").status_code == 200
    assert client.delete(f"/api/l23/voice/profiles/{p['id']}").status_code == 403
    r = client.delete(f"/api/l23/voice/profiles/{p['id']}", headers=TRUSTED)
    assert r.status_code == 200 and r.json()["library_tracks_trashed"] == [tid]
    assert not voice.profile_dir(p["id"]).exists()
    prof = voice.get_profile(p["id"])
    assert prof["name"] == "[deleted]" and prof["deleted_at"] and all(a["status"] == "deleted" for a in prof["assets"])
    assert code_of(rights.check_voice_use, p["id"], "render", "x") == ErrorCode.CONSENT_REVOKED
    r = client.get(f"/api/tracks/{tid}/audio")
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    assert store.verify_audit_chain()["ok"]


# ---------------------------------------------------------------- VOX-012 consent-gated export
def test_vox012_export_scope_expiry_commercial_and_provenance(env):
    d, client = env
    exp = store.now_iso(datetime.now(timezone.utc) + timedelta(days=30))
    c, p = enrolled(purposes=("render", "export"), projects=("7",), expires=exp)
    voice_runtime.register(_SyntheticAdapter("seed_vc"))
    src = voice.add_asset(p["id"], synth_wav(4, seed=101), "sample", "mic")
    ref = voice.add_asset(p["id"], synth_wav(4, seed=102), "reference", "upload")
    j = voice.submit_job("voice_convert", p["id"], "render", {"source_asset_id": src["id"], "reference_asset_id": ref["id"]},
                         project_id="7")
    voice.run_job(j["id"])
    out = voice.get_profile(p["id"])["outputs"][0]
    url = f"/api/l23/voice/outputs/{out['id']}/export"
    assert client.post(url, json={"project_id": "7"}).status_code == 403                       # trusted UI only
    assert client.post(url, json={"project_id": "8"}, headers=TRUSTED).json()["error"]["code"] == "RIGHTS_REQUIRED"
    assert client.post(url, json={"project_id": "7", "commercial": True}, headers=TRUSTED).json()["error"]["code"] == "RIGHTS_REQUIRED"
    r = client.post(url, json={"project_id": "7"}, headers=TRUSTED)
    prov = r.json()["provenance"]
    assert prov["ai_voice_conversion"] and prov["export"]["consent_id"] == c["id"] and prov["status"] == "exported"
    # library track carrying the voice: download is gated and carries the provenance header
    wav = d / "voiced.wav"
    wav.write_bytes(synth_wav(3, seed=103))
    tid = db.insert_track(model="editor", title="v", lyrics="", seed=None, duration_ms=3000, wall_ms=None,
                          params={"l23_voice": {"voice_profile_id": p["id"], "voice_output_id": out["id"], "project_id": "7"}},
                          audio_path=wav, abc_path=None)
    r = client.get(f"/api/tracks/{tid}/download")
    assert r.status_code == 200 and json.loads(r.headers["X-L23-Provenance"])["ai_voice_conversion"]
    assert client.get(f"/api/l23/voice/export-check?track_id={tid}&commercial=true").json()["error"]["code"] == "RIGHTS_REQUIRED"
    # expiry: the same export is refused once the consent has expired
    with db._lock:
        cx = store.conn()
        cx.execute("UPDATE consent_record SET expires_at=? WHERE id=?",
                   (store.now_iso(datetime.now(timezone.utc) - timedelta(seconds=1)), c["id"]))
        cx.commit()
    r = client.get(f"/api/tracks/{tid}/download")
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    assert client.get(f"/api/l23/voice/export-check?track_id={tid}").json()["error"]["code"] == "CONSENT_REVOKED"


def test_vox012_ordinary_tracks_unaffected(env):
    d, client = env
    wav = d / "plain.wav"
    wav.write_bytes(synth_wav(2, seed=104))
    tid = db.insert_track(model="upload", title="p", lyrics="", seed=None, duration_ms=2000, wall_ms=None, params={},
                          audio_path=wav, abc_path=None)
    assert client.get(f"/api/tracks/{tid}/download").status_code == 403  # E-06: uploaded file, no attestation yet
    assert client.post("/api/l23/source-rights", json={"track_id": tid, "holder": "fake", "attested": True},
                       headers=TRUSTED).status_code == 200
    r = client.get(f"/api/tracks/{tid}/download")
    assert r.status_code == 200 and "X-L23-Provenance" not in r.headers
    assert client.get(f"/api/l23/voice/export-check?track_id={tid}").json()["voice"] is False


# ---------------------------------------------------------------- GPU-005 / runtime availability (real checks)
def test_runtime_availability_reports_missing_pieces(env):
    _, client = env
    items = {i["runtime"]: i for i in client.get("/api/l23/voice/runtimes").json()["items"]}
    assert items["rvc"]["licence"] == "MIT" and items["rvc"]["available"] is False
    assert items["seed_vc"]["gpl"] is True and any("owner approval" in m for m in items["seed_vc"]["missing"])
    assert any("weight rmvpe" in m for m in items["rvc"]["missing"])
    assert all(len(w.sha256) == 64 for s in voice_runtime.RUNTIMES.values() for w in s.weights)


def test_voice_engine_disabled_state_and_hash_mismatch_refused(env):
    d, client = env
    items = {i["runtime"]: i for i in client.get("/api/l23/voice/runtimes").json()["items"]}
    assert items["rvc"]["state"] == "weights_not_installed" and "not installed" in items["rvc"]["state_label"]
    assert items["rvc"]["available"] is False
    # a wrong file at the right path is refused, never trusted (tiny fake bytes, not a model)
    w = voice_runtime.RUNTIMES["rvc"].weights[0]
    f = d / "no-models" / "rvc" / w.relpath
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x" * w.size)
    a = voice_runtime.availability("rvc")
    assert a["available"] is False and a["state"] == "weights_hash_mismatch" and any("hash mismatch" in m for m in a["missing"])
    # backend refuses inference and training without verified weights, even with valid consent
    _, p = enrolled()
    for kind in ("voice_train", "voice_infer"):
        assert code_of(voice.submit_job, kind, p["id"], "training" if kind == "voice_train" else "render", {}) in (
            ErrorCode.NOT_AVAILABLE, ErrorCode.INVALID_INPUT)
    with db._lock:
        assert store.conn().execute("SELECT COUNT(*) FROM voice_job").fetchone()[0] == 0


def test_profile_api_has_no_paths(env):
    _, client = env
    c = consent()
    r = client.post("/api/l23/voice/profiles", json={"name": "v", "owner": "o", "consent_id": c["id"]})
    pid = r.json()["profile"]["id"]
    client.post(f"/api/l23/voice/profiles/{pid}/assets", files={"file": ("a.wav", synth_wav(4), "audio/wav")},
                data={"role": "sample", "source": "mic"})
    body = json.dumps(client.get(f"/api/l23/voice/profiles/{pid}").json())
    assert "l23_voice" not in body and ":\\\\" not in body and "/tmp" not in body
    assert client.post("/api/l23/voice/profiles", json={"name": "v", "owner": "o", "consent_id": c["id"], "x": 1}).status_code == 400
