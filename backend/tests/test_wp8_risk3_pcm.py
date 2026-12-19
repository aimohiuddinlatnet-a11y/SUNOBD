"""WP8 / SYS-007 risk 3: a re-encoded (FLAC) copy of an uploaded library file cannot claim own_generated either.
Limit (documented, not hidden): lossy re-encodes and genuinely novel foreign audio are not detectable server-side."""
import io

import soundfile as sf

from tests.test_wp03_authorization import (UI, code, env, gen_track, local, spec, upload_track, wav_bytes)  # noqa: F401
from tests.test_w4_risk3_own_claim import _job


def _copy_of(wav: bytes) -> bytes:  # same samples, different container bytes (a tagged WAV: the engine route needs WAV)
    data, sr = sf.read(io.BytesIO(wav), dtype="int16")
    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=1, format="WAV", subtype="PCM_16") as f:
        f.title = "re-encoded copy"; f.write(data)
    return buf.getvalue()


def test_copy_copy_of_uploaded_file_cannot_claim_own_generated(env):
    app, d = env
    cl = local(app)
    up = upload_track(cl)
    own = {"basis": "own_generated", "track_id": gen_track(d)}
    copy = _copy_of(wav_bytes())
    assert copy != wav_bytes()
    r = _job(cl, copy, own)
    assert r.status_code == 403 and code(r) == "RIGHTS_REQUIRED" and f"track {up}" in r.text
    assert _job(cl, _copy_of(wav_bytes(seconds=2.0)), own).status_code == 200  # different samples: positive control
