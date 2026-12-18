"""Risk 3 hardening (W4 / SYS-007): an audio blob that is byte-identical to a file the user UPLOADED into the library
cannot be sent with an own_generated declaration. Negative control + positive controls. (Novel foreign audio that is not
in the library is still not detectable: documented residual risk.)"""
import json
from pathlib import Path

from app import db

from tests.test_wp03_authorization import (HOLDER, UI, code, env, gen_track, local, spec, upload_track,  # noqa: F401
                                           wav_bytes)


def _job(cl, blob, rights, headers=None):
    req = {"prompt": "x", "source_rights": rights}
    return cl.post("/api/jobs", data=spec(req, "stable_audio"), files={"audio": ("ctx.wav", blob, "audio/wav")},
                   headers=headers or UI)


def test_uploaded_library_file_cannot_claim_own_generated(env):
    app, d = env
    cl = local(app)
    up = upload_track(cl)                       # uploads wav_bytes() -> external library track
    gid = gen_track(d)                           # an own-generated track
    own = {"basis": "own_generated", "track_id": gid}
    r = _job(cl, wav_bytes(), own)               # same bytes as the uploaded library file, claims own
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED" and f"track {up}" in r.text
    # positive control 1: the same blob with an honest attestation passes
    assert _job(cl, wav_bytes(), HOLDER).status_code == 200
    # positive control 2: a different blob (not an upload in the library) with own_generated still passes
    assert _job(cl, wav_bytes(seconds=2.0), own).status_code == 200


def test_diagnostics_redacts_paths_with_spaces_and_escaped_backslashes():
    """SYS-011: a user/folder name with a space must not leak into the bundle."""
    from app.diagnostics import redact
    assert redact(r"open C:\Users\John Smith\My Music\a.wav now") == "open <path>/a.wav now"
    assert "Album" not in redact(r"C:\Users\saif\Music\Secret Album\take1.wav")
    assert "saif" not in redact("x C:\\\\Users\\\\saif\\\\a b\\\\z.wav y")
    assert "John" not in redact("/home/John Smith/m x/y.txt done")
    assert "fileserver" not in redact(r"at \\fileserver\share\voice dir\a.wav ok")


# ---------------------------------------------------------------- GPU-021 explicit fallback (W4)
G5090 = {"index": "0", "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-5090aaaa", "compute_cap": "12.0", "vram_mib": 32607, "driver": "1"}
G1080 = {"index": "1", "name": "NVIDIA GeForce GTX 1080", "uuid": "GPU-1080bbbb", "compute_cap": "6.1", "vram_mib": 8192, "driver": "1"}
LISTING = [("0", "GPU-5090aaaa"), ("1", "GPU-1080bbbb")]


def _fresh(monkeypatch, tmp_path):
    from app import gpu_compat
    monkeypatch.setenv("REMIQORA_DATA_DIR", str(tmp_path))
    gpu_compat._ACTIVE_FALLBACKS.clear()
    return gpu_compat


def test_gpu_fallback_rules(monkeypatch, tmp_path):
    import pytest
    from app.l23.errors import L23Error
    g = _fresh(monkeypatch, tmp_path)
    # bogus fallback / same as main / bogus main are refused at save
    assert g.set_preference("GPU-5090aaaa", LISTING, "GPU-nope")["ok"] is False
    assert g.set_preference("GPU-5090aaaa", LISTING, "GPU-5090AAAA")["ok"] is False
    assert g.set_preference("GPU-bogus", LISTING, "1")["ok"] is False
    assert g.set_preference("GPU-5090aaaa", LISTING, "1")["ok"] is True and g.fallback_preference() == "1"
    assert g.set_preference("GPU-5090aaaa", LISTING)["ok"] is True and g.fallback_preference() == "1"   # None keeps it
    assert g.set_preference("GPU-1080bbbb", LISTING)["ok"] is True and g.fallback_preference() == ""    # chosen == fallback -> cleared
    assert g.set_preference("GPU-5090aaaa", LISTING, "1")["ok"] is True
    # chosen GPU present -> used as is, no fallback recorded
    assert g.resolve_device("ace_step", "GPU-5090aaaa", LISTING, [G5090, G1080]) == "GPU-5090aaaa" and not g._ACTIVE_FALLBACKS
    # chosen GPU missing, fallback is a NON-qualified GPU (GTX 1080) -> refused, never used
    with pytest.raises(L23Error) as e:
        g.resolve_device("ace_step", "GPU-gone", LISTING, [G5090, G1080])
    assert e.value.code.value == "GPU_INCOMPATIBLE" and "No CPU fallback" in e.value.message and not g._ACTIVE_FALLBACKS
    # fallback = the qualified 5090 -> explicit fallback, recorded and visible
    assert g.set_preference("GPU-1080bbbb", LISTING, "GPU-5090aaaa")["ok"] is True
    assert g.resolve_device("ace_step", "7", LISTING, [G5090, G1080]) == "GPU-5090aaaa"
    assert g._ACTIVE_FALLBACKS["ace_step"]["wanted"] == "7" and g._ACTIVE_FALLBACKS["ace_step"]["used"] == "GPU-5090aaaa"
    # no fallback saved -> a bogus device is refused with GPU_DEVICE_INVALID (never CPU)
    assert g.set_preference("GPU-5090aaaa", LISTING, "")["ok"] is True
    with pytest.raises(L23Error) as e:
        g.resolve_device("yue2", "7", LISTING, [G5090])
    assert e.value.code.value == "GPU_DEVICE_INVALID"


def test_engine_start_uses_chosen_gpu_and_refuses_bogus(monkeypatch, tmp_path):
    """processes_for(): the process env carries the chosen GPU as CUDA_VISIBLE_DEVICES; a bogus device is refused before start."""
    import pytest
    from app import config, engine_settings, gpu_compat, gpu_select
    from app.l23.errors import L23Error
    g = _fresh(monkeypatch, tmp_path)
    monkeypatch.setattr(gpu_select, "list_gpus", lambda: LISTING)
    monkeypatch.setattr(gpu_compat, "gpus", lambda: [G5090, G1080])
    monkeypatch.setattr(gpu_compat, "probe_refusal", lambda log_dir=None: None)
    monkeypatch.setattr(engine_settings, "get", lambda engine: {"lm_model": "acestep-5Hz-lm-1.7B", "dit_model": "acestep-v15-turbo"})
    monkeypatch.setattr(config, "ACE_STEP_DEVICE", "GPU-5090aaaa")
    envs = [p.env.get("CUDA_VISIBLE_DEVICES") for p in engine_settings.processes_for("ace_step")]
    assert envs and all(v == "GPU-5090aaaa" for v in envs)
    monkeypatch.setattr(config, "ACE_STEP_DEVICE", "9")
    with pytest.raises(L23Error) as e:
        engine_settings.processes_for("ace_step")
    assert e.value.code.value == "GPU_DEVICE_INVALID"
    g.set_preference("GPU-5090aaaa", LISTING, "GPU-5090aaaa") if False else None
    (tmp_path / "gpu_device.json").write_text('{"device":"GPU-1080bbbb","fallback":"GPU-5090aaaa"}')
    envs = [p.env.get("CUDA_VISIBLE_DEVICES") for p in engine_settings.processes_for("ace_step")]
    assert all(v == "GPU-5090aaaa" for v in envs) and g._ACTIVE_FALLBACKS["ace_step"]["wanted"] == "9"


def test_empty_trash_keeps_tracks_that_a_saved_project_references(env):
    """GPU-011: cleanup preserves active/referenced assets. Unreferenced trashed audio goes, referenced stays (file + sha256)."""
    import hashlib
    app, d = env
    cl = local(app)
    used, unused, live = gen_track(d), gen_track(d), gen_track(d)
    paths = {i: Path(db.get_track(i)["audio_path"]) for i in (used, unused, live)}
    sha = {i: hashlib.sha256(p.read_bytes()).hexdigest() for i, p in paths.items()}
    with db._lock:
        c = db.get_db()
        cols = [r[1] for r in c.execute("PRAGMA table_info(projects)").fetchall()]
        vals = {"name": "P", "data_json": json.dumps({"clips": [{"src": f"/api/tracks/{used}/audio"}]}),
                "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z"}
        use = [k for k in cols if k in vals]
        c.execute(f"INSERT INTO projects ({','.join(use)}) VALUES ({','.join('?' * len(use))})", [vals[k] for k in use])
        c.commit()
    assert cl.delete(f"/api/tracks/{used}").status_code == 200 and cl.delete(f"/api/tracks/{unused}").status_code == 200
    r = cl.post("/api/tracks/trash/empty", headers=UI)
    assert r.status_code == 200 and r.json() == {"purged": 1, "kept_in_use": 1}
    assert not paths[unused].exists() and db.get_track(unused) is None                     # unreferenced: gone
    assert paths[used].exists() and hashlib.sha256(paths[used].read_bytes()).hexdigest() == sha[used]   # referenced: intact
    assert db.get_track(used) is not None and db.get_track(used)["deleted_at"]             # ... and still restorable from the trash
    assert paths[live].exists() and hashlib.sha256(paths[live].read_bytes()).hexdigest() == sha[live]   # never trashed: untouched
    assert db.purge_expired_trash() == 0 and paths[used].exists()                            # the 30-day expiry spares it as well


def test_export_check_agrees_with_the_real_export_gate(env):
    """W4: the dry-run (also the MCP voice_export_check tool) must not say 'exportable' for an uploaded track with no attestation."""
    app, d = env
    cl = local(app)
    up, gid = upload_track(cl), gen_track(d)
    r = cl.get(f"/api/l23/voice/export-check?track_id={up}")
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED"
    assert cl.get(f"/api/tracks/{up}/download").status_code == 403                      # the real gate agrees
    assert cl.get(f"/api/l23/voice/export-check?track_id={gid}").status_code == 200       # own track: exportable
    assert cl.post("/api/l23/source-rights", json={"track_id": up, "holder": "h", "attested": True}, headers=UI).status_code in (200, 201)
    assert cl.get(f"/api/l23/voice/export-check?track_id={up}").status_code == 200       # attested: exportable
    cl.post("/api/l23/source-rights/revoke", json={"track_id": up})
    r = cl.get(f"/api/l23/voice/export-check?track_id={up}")
    assert r.status_code == 403 and code(r) == "CONSENT_REVOKED"
