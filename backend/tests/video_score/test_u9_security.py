"""Batch U9 negative security tests for the Cinematic Score Studio module (no GPU, no model).

Covers: Windows reserved device names in export file names, from-root path tricks (ADS, trailing dot/space,
device names, symlink escape, directory), percent-encoded traversal in path parameters, ffmpeg argument-vector
safety for dash/protocol-looking names, multipart resource limits. FIXTURE only; nothing here is AI evidence.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.video_score import export, media  # noqa: E402
from .test_wp08_api import ATT, B, CLIP, FIX, env, multipart, upload  # noqa: E402,F401


@pytest.mark.parametrize("name", ["CON", "nul.wav", "aux", "COM1.txt", "LPT1.csv", "con.mp4", "Prn.json", "NUL .wav"])
def test_export_name_rejects_windows_device_names(tmp_path, name):
    with pytest.raises(media.MediaError) as e:
        export.safe_out_path(tmp_path, name)
    assert e.value.reason == "PATH_DENIED"


@pytest.mark.parametrize("name", ["audio.wav", "cuesheet.json", "my score 1.mp4", "console.wav", "auxiliary.csv",
                                  "COM10.txt", "nulled.wav"])
def test_export_name_allows_ordinary_names(tmp_path, name):
    assert export.safe_out_path(tmp_path, name).parent == tmp_path.resolve()


@pytest.mark.parametrize("name", ["a:b.wav", "x.wav:stream", "..\\x.wav", "a/b.wav", "C:x.wav", "\\\\srv\\s.wav",
                                  "x.wav.", "x.wav ", ".hidden", "-rf.wav", "a\x00.wav", "", "x" * 400])
def test_export_name_rejects_traversal_ads_and_junk(tmp_path, name):
    with pytest.raises(media.MediaError):
        export.safe_out_path(tmp_path, name)


@pytest.mark.parametrize("rel", ["clip_015s.mp4:Zone.Identifier", "NUL", "nul.mp4",
                                 ".", "./", "a/./../../clip_015s.mp4", "%2e%2e/clip_015s.mp4", "clip_015s.mp4\x00.txt",
                                 "\\\\?\\C:\\Windows\\win.ini", "//server/share/x.mp4", "concat:a|b", "file:clip_015s.mp4"])
def test_from_root_path_tricks_are_refused(env, rel):
    r = env.client.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": rel, "attestation": ATT})
    assert r.status_code in (400, 404, 422), (rel, r.status_code, r.text)
    assert r.json()["error"]["code"] in ("INVALID_INPUT", "RIGHTS_REQUIRED")


def test_from_root_directory_is_not_a_file(env, tmp_path):
    sub = FIX.parent
    assert sub.is_dir()
    r = env.client.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": "..", "attestation": ATT})
    assert r.status_code in (400, 404)


def test_from_root_symlink_escape_refused(env, tmp_path):
    secret = tmp_path / "outside.mp4"
    secret.write_bytes(CLIP.read_bytes()[:2048])
    link = FIX / "u9_link_escape.mp4"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation needs privilege on this machine")
    try:
        r = env.client.post(f"{B}/assets/from-root", json={"root_index": 0, "relative_path": link.name,
                                                           "attestation": ATT})
        assert r.status_code in (400, 404), r.text
    finally:
        link.unlink(missing_ok=True)


@pytest.mark.parametrize("seg", ["..%2f..%2fetc", "%2e%2e%5c%2e%2e", "..", "a%00b", "0" * 33, "x" * 5000, "%00"])
def test_path_parameters_with_traversal_are_typed_errors(env, seg):
    c = env.client
    for path in (f"/assets/{seg}", f"/assets/{seg}/proxy", f"/assets/{seg}/thumbs/{seg}", f"/projects/{seg}",
                 f"/projects/{seg}/takes/{seg}/audio", f"/exports/{seg}/download", f"/jobs/{seg}"):
        r = c.get(B + path)
        assert r.status_code in (400, 404, 405, 414, 422), (path, r.status_code)
        assert "root:" not in r.text and "[extensions]" not in r.text


@pytest.mark.parametrize("fname", ["-i evil.mp4", "-f lavfi.mp4", "concat:x.mp4", "http://x/y.mp4", "pipe:0.mp4",
                                   "a'b;c.mp4", "a$(calc).mp4", "a`b`.mp4", "a%d.mp4", "x|y.mp4"])
def test_ffmpeg_arg_vector_for_hostile_names(tmp_path, fname):
    safe = fname.replace(":", "_").replace("|", "_").replace("/", "_")
    p = tmp_path / safe
    p.write_bytes(CLIP.read_bytes()[:4096])
    # a hostile name must never be interpreted as an option or protocol; a truncated clip is simply unsupported
    with pytest.raises(media.MediaError) as e:
        from app.video_score.analysis import probe
        probe.probe_media(p, roots=[tmp_path])
    assert e.value.reason in ("EMPTY", "NOT_MEDIA", "CORRUPT", "NO_STREAMS", "PATH_DENIED", "BAD_ARGUMENT", "NO_VIDEO")


@pytest.mark.parametrize("s", ["http://x/a.mp4", "concat:a|b", "file:a.mp4", "pipe:0", "a\nb", "a\x00b", "", "rtmp://h/s",
                               "data:video/mp4;base64,AAAA"])
def test_confine_refuses_protocols_and_control_chars(tmp_path, s):
    with pytest.raises(media.MediaError) as e:
        media.confine(s, roots=[tmp_path])
    assert e.value.reason == "PATH_DENIED"


def test_multipart_extra_parts_and_oversized_attestation(env):
    c = env.client
    big = b'{"owns_or_licensed": true, "pad": "' + b"a" * 200_000 + b'"}'
    body, ct = multipart([("attestation", big, None), ("file", b"x" * 100, "m.mp4")])
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ct})
    assert r.status_code in (400, 413)
    body, ct = multipart([("attestation", b"{}", None), ("file", b"x", "a.mp4"), ("file", b"y", "b.mp4")])
    r = c.post(f"{B}/assets", content=body, headers={"Content-Type": ct})
    assert r.status_code in (400, 403)


def test_upload_with_executable_extension_is_stored_as_bin(env):
    r = upload(env.client, b"MZ" + b"\x00" * 200, fn="payload.exe")
    if r.status_code == 201:
        from app.video_score import store
        p = Path(store.get_video_asset(r.json()["asset_id"], include_path=True)["path"])
        assert p.name == "source.bin"
    else:
        assert r.status_code in (400, 415)


def test_vlm_weights_status_is_offline_and_discloses_no_paths(tmp_path):
    from app.video_score.analysis import vlm
    st = vlm.weights_status(None)
    assert st["configured"] is False and st["complete"] is False
    st = vlm.weights_status(tmp_path)
    assert st["present"] and not st["complete"] and len(st["missing"]) == len(vlm.EXPECTED_WEIGHT_FILES)
    (tmp_path / "config.json").write_bytes(b"x")
    st = vlm.weights_status(tmp_path)
    assert "config.json" in st["wrong_size"] and str(tmp_path) not in str(st)


def test_status_route_reports_weights_without_paths(env):
    j = env.client.get(f"{B}/status").json()
    w = j["vlm"]["weights"]
    assert set(w) >= {"configured", "present", "complete", "missing", "bytes_expected"}
    assert w["bytes_expected"] > 8_800_000_000
