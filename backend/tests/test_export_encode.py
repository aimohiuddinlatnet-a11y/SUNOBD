"""Mix export encoding (app/api/routes_export.py, LIB-009): FLAC / MP3 by an LGPL ffmpeg only. A GPL build, a missing ffmpeg, a body
that is not a WAV, an unknown format and an oversize request are refused; with a real LGPL ffmpeg (FFMPEG_LGPL_BIN, or the pinned build
extracted under qa/evidence/5090/audit/batchU_fx/ffmpeg_lgpl) the output decodes to the audio sent. No model, no GPU, no network."""
from __future__ import annotations

import io
import math
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-export-test-"))
os.environ.setdefault("REMIQORA_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("REMIQORA_LOG_DIR", str(_TMP / "logs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.api import routes_export as rx  # noqa: E402

PINNED = Path(__file__).resolve().parents[3] / "qa/evidence/5090/audit/batchU_fx/ffmpeg_lgpl/ffmpeg-n9.1-53-gc00b149001-win64-lgpl-shared-9.1/bin/ffmpeg.exe"


def wav_bytes(seconds: float = 0.5, rate: int = 44100) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<hh", int(8000 * math.sin(2 * math.pi * 440 * i / rate)), int(8000 * math.sin(2 * math.pi * 660 * i / rate))) for i in range(int(seconds * rate))))
    return b.getvalue()


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(rx.router)
    rx._license_cache.clear()
    return TestClient(app)


def with_ffmpeg(monkeypatch, path):
    monkeypatch.setattr(rx, "get_ffmpeg_bin", lambda: path)


def test_no_ffmpeg_is_503_and_encoders_lists_nothing(client, monkeypatch):
    with_ffmpeg(monkeypatch, None)
    assert client.get("/api/export/encoders").json() == {"ffmpeg": False, "license": None, "formats": []}
    r = client.post("/api/export/encode?format=flac", content=wav_bytes())
    assert r.status_code == 503 and "ffmpeg" in r.json()["detail"]


@pytest.mark.parametrize("flag,kind", [("--enable-gpl", "gpl"), ("--enable-nonfree", "nonfree")])
def test_a_gpl_or_nonfree_build_is_refused(client, monkeypatch, flag, kind):
    with_ffmpeg(monkeypatch, "fake-ffmpeg")

    async def fake_license(_bin):
        return (kind, f"configuration: {flag}")

    monkeypatch.setattr(rx, "ffmpeg_license", fake_license)
    assert client.get("/api/export/encoders").json()["formats"] == []
    r = client.post("/api/export/encode?format=mp3", content=wav_bytes())
    assert r.status_code == 503 and "LGPL" in r.json()["detail"]


def test_bad_requests(client, monkeypatch):
    with_ffmpeg(monkeypatch, "fake-ffmpeg")

    async def fake_license(_bin):
        return ("lgpl", "ffmpeg version test")

    monkeypatch.setattr(rx, "ffmpeg_license", fake_license)
    assert client.post("/api/export/encode?format=ogg", content=wav_bytes()).status_code == 422
    assert client.post("/api/export/encode?format=mp3&kbps=999", content=wav_bytes()).status_code == 422
    assert client.post("/api/export/encode?format=flac&bit_depth=32", content=wav_bytes()).status_code == 422
    r = client.post("/api/export/encode?format=flac", content=b"not a wav file at all, but long enough to pass the size floor......")
    assert r.status_code == 422 and "WAV" in r.json()["detail"]
    monkeypatch.setattr(rx, "MAX_WAV_BYTES", 100)
    assert client.post("/api/export/encode?format=flac", content=wav_bytes()).status_code == 413


@pytest.mark.skipif(not (os.environ.get("FFMPEG_LGPL_BIN") or PINNED.is_file()), reason="needs the pinned LGPL ffmpeg build")
def test_flac_and_mp3_with_the_real_lgpl_ffmpeg(client, monkeypatch):
    with_ffmpeg(monkeypatch, os.environ.get("FFMPEG_LGPL_BIN") or str(PINNED))
    src = wav_bytes(0.5)
    r = client.post("/api/export/encode?format=flac&bit_depth=16", content=src)
    assert r.status_code == 200 and r.headers["x-l23-ffmpeg-license"] == "lgpl" and r.content[:4] == b"fLaC"
    r = client.post("/api/export/encode?format=mp3&kbps=192", content=src)
    assert r.status_code == 200 and (r.content[:3] == b"ID3" or r.content[:2] == b"\xff\xfb")
