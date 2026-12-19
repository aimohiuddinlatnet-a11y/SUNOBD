"""SYS-007 risk 3: a lossy (mp3 / ogg) re-encode or a trimmed copy of an uploaded library file cannot claim own_generated
(perceptual fingerprint). Unrelated audio is not refused. Limit (documented): audio that is not in the library is not detectable."""
import io

import numpy as np
import soundfile as sf

from app.l23 import audio_fp
from tests.test_wp03_authorization import UI, code, env, gen_track, local, spec, upload_track  # noqa: F401

SR = 22050


def music(seconds=8.0, seed=1):
    """Band-limited noise bursts with a moving tonal bed: enough spectral change over time for a fingerprint."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(int(seconds * 4)):
        f = float(rng.uniform(200, 1800))
        a, b = int(k * 0.25 * SR), int((k * 0.25 + 0.22) * SR)
        y[a:b] += 0.25 * np.sin(2 * np.pi * f * t[a:b]) * np.hanning(b - a)
    y += 0.02 * rng.standard_normal(n)
    return y.astype("float32")


def enc(y, fmt, sub, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format=fmt, subtype=sub)
    return buf.getvalue()


def test_fingerprint_survives_lossy_and_trim_but_not_other_music():
    y = music()
    wav = enc(y, "WAV", "PCM_16")
    mp3 = enc(y, "MP3", None)
    ogg = enc(y, "OGG", "VORBIS")
    other = enc(music(seed=2), "WAV", "PCM_16")
    trimmed = enc(y[int(1.5 * SR):int(6.5 * SR)], "WAV", "PCM_16")
    assert audio_fp.best_match(mp3, wav) <= audio_fp.MATCH_BER
    assert audio_fp.best_match(ogg, wav) <= audio_fp.MATCH_BER
    assert audio_fp.best_match(trimmed, wav) <= audio_fp.MATCH_BER
    assert audio_fp.best_match(other, wav) > 0.4
    assert audio_fp.best_match(enc(y[:SR], "WAV", "PCM_16"), wav) is None   # < 3 s: no verdict, never a match


def test_lossy_copy_of_uploaded_file_cannot_claim_own_generated(env):
    app, d = env
    cl = local(app)
    y = music()
    r = cl.post("/api/tracks/upload", files={"audio": ("u.wav", enc(y, "WAV", "PCM_16"), "audio/wav")}, headers=UI)
    assert r.status_code in (200, 201), r.text
    own = {"basis": "own_generated", "track_id": gen_track(d)}

    def job(blob, name, mime):
        return cl.post("/api/jobs", data=spec({"prompt": "x", "source_rights": own}, "stable_audio"),
                       files={"audio": (name, blob, mime)}, headers=UI)

    bad = job(enc(y, "OGG", "VORBIS"), "ctx.ogg", "audio/ogg")
    assert bad.status_code == 403 and code(bad) == "RIGHTS_REQUIRED" and "perceptual" in bad.text, bad.text
    assert job(enc(music(seed=3), "WAV", "PCM_16"), "ctx.wav", "audio/wav").status_code == 200   # positive control
