"""WP09 (B): POST /api/tracks needs the trusted UI session; video-score and style-profile attestations are bound to the
UI session, can expire and can be revoked (own revoke route and the shared sha256 revocation of source_rights).
Negative tests first: missing / forged / MCP / expired / revoked. Synthetic audio only; no engine, no GPU."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.api.routes_tracks import router as tracks_router  # noqa: E402
from app.l23 import register_l23, store as l23_store, trust  # noqa: E402
from app.l23.errors import ErrorCode, L23Error  # noqa: E402
from app.style import profiles  # noqa: E402
from app.style.router import router as style_router  # noqa: E402
from app.video_score import register_video_score, rights, store as vs_store  # noqa: E402
from app.video_score.models import VideoAsset  # noqa: E402

SECRET = "wp09-session-secret"
UI = {trust.UI_SESSION_HEADER: SECRET}
FORGED = {trust.UI_SESSION_HEADER: "not-the-secret"}
MCP = {"X-L23-Actor": "mcp"}
ATT = {"owns_or_licensed": True, "third_party_music_present": False, "allow_reference_audio": False}
SATT = {"rights_holder": "Test Owner", "basis": "own_recording", "confirmed": True}
B = "/api/video-score"


def iso(**delta) -> str:
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


def wav(seconds=24.0, sr=22050) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 330 * t)).astype("float32"), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture()
def app_env(monkeypatch):
    tmp = Path(tempfile.mkdtemp(prefix="wp09_"))
    monkeypatch.setattr(db, "DB_PATH", tmp / "t.db")
    monkeypatch.setattr(db, "DATA_DIR", tmp)
    monkeypatch.setattr(db, "FILES_DIR", tmp / "files")
    monkeypatch.setattr(db, "_db", None)
    monkeypatch.setattr(l23_store, "_ready_for", None)
    monkeypatch.setattr(vs_store, "_ready_for", None)
    from app.l23 import source_rights
    monkeypatch.setattr(source_rights, "_tbl_for", None)

    trust.reset_for_tests(SECRET)
    app = FastAPI()
    app.include_router(tracks_router)
    app.include_router(style_router)
    register_l23(app)
    register_video_score(app)
    yield app, tmp
    trust.reset_for_tests(None)
    if db._db is not None:
        db._db.close()


def local(app):
    return TestClient(app, client=("127.0.0.1", 50123))


def code(r):
    j = r.json()
    return (j.get("error") or {}).get("code") or (j.get("detail") or {}).get("code") if isinstance(j.get("detail"), dict) else (j.get("error") or {}).get("code")


# ===================================================================== POST /api/tracks (residual risk 2)
def test_track_save_refused_without_a_trusted_session(app_env):
    app, _ = app_env
    cl = local(app)
    f = {"audio": ("a.wav", wav(), "audio/wav")}
    for hdr in ({}, FORGED, MCP, {**MCP, **UI}):  # missing, forged, MCP, MCP holding the secret
        r = cl.post("/api/tracks", data={"model": "ace_step", "title": "x"}, files=f, headers=hdr)
        assert r.status_code == 403, hdr
        assert r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
    assert cl.get("/api/tracks").json()["data"] == []                                        # nothing was filed
    r = cl.post("/api/tracks", data={"model": "ace_step", "title": "x"}, files=f, headers=UI)  # positive control
    assert r.status_code == 200 and r.json()["model"] == "ace_step"


# ===================================================================== style profiles (residual risk 4)
def post_ref(cl, hdr, att=SATT):
    return cl.post("/api/style/profiles/from-reference", files={"audio": ("r.wav", wav(), "audio/wav")},
                   data={"name": "ref", "attestation": json.dumps(att)}, headers=hdr)


def test_style_attestation_needs_the_ui_session(app_env):
    app, _ = app_env
    cl = local(app)
    for hdr in ({}, FORGED, MCP, {**MCP, **UI}):
        r = post_ref(cl, hdr)
        assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
        r = cl.post("/api/style/profiles/from-recording", json={"recording_id": "x", "name": "n", "attestation": SATT}, headers=hdr)
        assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
    assert cl.get("/api/style/profiles").json()["items"] == []
    r = post_ref(cl, UI)
    assert r.status_code == 201 and r.json()["profile"]["reference_audio_allowed"] is True       # positive control
    assert r.json()["profile"]["attestation_state"] == "valid"


def test_style_attestation_expiry(app_env):
    app, _ = app_env
    cl = local(app)
    r = post_ref(cl, UI, {**SATT, "expires_at": iso(hours=-1)})                    # already expired: refused
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    r = post_ref(cl, UI, {**SATT, "expires_at": "tomorrow-ish"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_INPUT"
    r = post_ref(cl, UI, {**SATT, "expires_at": iso(hours=1)})
    pid = r.json()["profile"]["id"]
    assert r.status_code == 201 and r.json()["profile"]["reference_audio_allowed"] is True
    p = profiles.get(pid)                                                           # time passes: rewrite the stored expiry
    p["attestation"]["expires_at"] = iso(seconds=-5)
    profiles._write(p)
    g = cl.get(f"/api/style/profiles/{pid}").json()["profile"]
    assert g["attestation_state"] == "expired" and g["reference_audio_allowed"] is False
    cond = cl.post("/api/style/conditioning", json={"profiles": [{"id": pid}]}).json()
    assert json.dumps(cond).count('"allowed": true') == 0 and cond["conditioning"]["reference_audio"]["allowed"] is False


def test_style_attestation_revoke_own_route_and_shared_sha_revocation(app_env):
    app, _ = app_env
    cl = local(app)
    pid = post_ref(cl, UI).json()["profile"]["id"]
    r = cl.post(f"/api/style/profiles/{pid}/revoke-attestation")                    # a restriction: no session needed
    assert r.status_code == 200 and r.json()["profile"]["attestation_state"] == "revoked"
    assert r.json()["profile"]["reference_audio_allowed"] is False
    assert cl.post("/api/style/profiles/" + "0" * 32 + "/revoke-attestation").status_code == 404
    # revoke by the audio hash through the shared source-rights route
    p2 = post_ref(cl, UI).json()["profile"]
    sha = p2["source_sha256"]
    assert p2["reference_audio_allowed"] is True
    time.sleep(0.01)
    assert cl.post("/api/l23/source-rights/revoke", json={"sha256": sha}).status_code == 200
    g = cl.get(f"/api/style/profiles/{p2['id']}").json()["profile"]
    assert g["attestation_state"] == "revoked" and g["reference_audio_allowed"] is False
    time.sleep(0.01)
    p3 = post_ref(cl, UI).json()["profile"]                                         # a later deliberate attestation works
    assert p3["reference_audio_allowed"] is True and p3["attestation_state"] == "valid"


# ===================================================================== video score (residual risk 4)
def test_video_attestation_routes_need_the_ui_session(app_env):
    app, _ = app_env
    cl = local(app)
    for hdr in ({}, FORGED, MCP, {**MCP, **UI}):
        r = cl.post(f"{B}/attestations", json=ATT, headers=hdr)
        assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
        r = cl.post(f"{B}/assets", content=b"x", headers={**hdr, "Content-Type": "multipart/form-data; boundary=zz"})
        assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
        r = cl.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": "a.mp4", "attestation": ATT}, headers=hdr)
        assert r.status_code == 403 and r.json()["error"]["code"] == "RIGHTS_REQUIRED", hdr
    r = cl.post(f"{B}/attestations", json=ATT, headers=UI)                           # positive control
    assert r.status_code == 201 and r.json()["attestation"]["expires_at"] is None


def make_asset(att: dict, sha="cd" * 32) -> tuple[str, str]:
    a = rights.record_attestation(att)
    v = VideoAsset(id=vs_store.new_id(), created_at=vs_store.now_iso(), path="x", sha256=sha, fps_num=25, fps_den=1,
                   duration_us=1_000_000, rights_attestation_id=a["id"], status="ready")
    vs_store.insert_video_asset(v)
    rights.bind_attestation(a["id"], v.id)
    return v.id, a["id"]


def test_video_attestation_expiry(app_env):
    app, _ = app_env
    cl = local(app)
    r = cl.post(f"{B}/attestations", json={**ATT, "expires_at": iso(hours=-1)}, headers=UI)
    assert r.status_code == 403 and r.json()["error"]["code"] == "CONSENT_REVOKED"
    r = cl.post(f"{B}/attestations", json={**ATT, "expires_at": "soon"}, headers=UI)
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_INPUT"
    aid, att_id = make_asset({**ATT, "expires_at": iso(hours=1)})
    assert rights.check_video_attestation(aid, "analysis")["expires_at"]
    with db._lock:                                                                   # time passes
        c = vs_store.conn()
        c.execute("UPDATE vs_attestation SET expires_at=? WHERE id=?", (iso(seconds=-5), att_id))
        c.commit()
    for purpose in ("analysis", "generation", "export"):
        with pytest.raises(L23Error) as e:
            rights.check_video_attestation(aid, purpose)
        assert e.value.code == ErrorCode.CONSENT_REVOKED and e.value.status == 403
    with pytest.raises(L23Error) as e:
        rights.check_reference_audio(aid)
    assert e.value.code == ErrorCode.CONSENT_REVOKED


def test_video_attestation_revoked_by_own_route_and_by_sha(app_env):
    app, _ = app_env
    cl = local(app)
    aid, att_id = make_asset(ATT)
    rights.check_video_attestation(aid, "export")                                    # valid
    assert cl.post(f"{B}/attestations/{att_id}/revoke").status_code == 200            # restriction: no session needed
    with pytest.raises(L23Error) as e:
        rights.check_video_attestation(aid, "export")
    assert e.value.code == ErrorCode.RIGHTS_REQUIRED
    # another asset of the same file: the first revocation does not touch it ...
    sha = "ef" * 32
    a2, _ = make_asset(ATT, sha=sha)
    rights.check_video_attestation(a2, "analysis")
    time.sleep(0.01)
    assert cl.post("/api/l23/source-rights/revoke", json={"sha256": sha}).status_code == 200   # ... the shared sha revoke does
    with pytest.raises(L23Error) as e:
        rights.check_video_attestation(a2, "analysis")
    assert e.value.status == 403
    time.sleep(0.01)
    a3, _ = make_asset(ATT, sha=sha)                                                  # re-attested later: works again
    rights.check_video_attestation(a3, "analysis")
    with pytest.raises(L23Error):
        rights.check_video_attestation(a2, "analysis")                                # the old attestation stays revoked
