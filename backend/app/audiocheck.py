"""Decode check for uploaded audio (audit D-001 / REF-001): malformed or truncated files are refused with a clear
message, and the sha256 of what was stored is returned so the file is immutable-by-hash in the track params.

Decoder: soundfile (libsndfile: wav, flac, mp3) when importable, otherwise ffmpeg (decode to null). With neither,
only RIFF/WAV is verified by hand and anything else is refused (never accepted unverified).
"""
from __future__ import annotations

import hashlib
import io
import os
import struct
import subprocess
from pathlib import Path
from typing import BinaryIO, Union

CHUNK = 1 << 20


class AudioInvalid(ValueError):
    """The file is not decodable audio. str(exc) is safe to show to the user."""


def sha256_of(src: Union[Path, str, bytes]) -> str:
    h = hashlib.sha256()
    if isinstance(src, (bytes, bytearray)):
        h.update(src)
    else:
        with open(src, "rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
    return h.hexdigest()


def _wav_header_ok(head: bytes, size: int) -> None:
    """RIFF/WAVE: the data chunk must be fully present (a truncated recording declares more than it holds)."""
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise AudioInvalid("the file is not a valid WAV (no RIFF/WAVE header)")


def _wav_truncated(f: BinaryIO, size: int) -> bool:
    f.seek(12)
    pos = 12
    while pos + 8 <= size:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return True
        cid, clen = hdr[:4], struct.unpack("<I", hdr[4:])[0]
        if cid == b"data":
            if clen == 0xFFFFFFFF:  # streaming writer: length unknown
                return False
            return pos + 8 + clen > size
        pos += 8 + clen + (clen & 1)
    return True  # no data chunk


def _soundfile_check(path: Path, ext: str) -> dict:
    import soundfile as sf  # type: ignore
    try:
        info = sf.info(str(path))
    except Exception as exc:  # noqa: BLE001 - libsndfile error text is the reason
        raise AudioInvalid(f"the file is not decodable audio ({str(exc).splitlines()[0][:120]})") from exc
    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        raise AudioInvalid("the audio contains no samples")
    decoded = 0
    try:
        with sf.SoundFile(str(path)) as snd:
            while True:
                block = snd.read(65536, dtype="float32", always_2d=True)
                if len(block) == 0:
                    break
                decoded += len(block)
    except Exception as exc:  # noqa: BLE001
        raise AudioInvalid(f"the audio is corrupt or truncated ({str(exc).splitlines()[0][:120]})") from exc
    if decoded == 0:
        raise AudioInvalid("the audio could not be decoded")
    if ext in ("wav", "flac") and decoded < info.frames:
        raise AudioInvalid(f"the audio is truncated ({decoded} of {info.frames} samples decodable)")
    return {"duration_s": round(decoded / info.samplerate, 3), "sample_rate": int(info.samplerate),
            "channels": int(info.channels), "decoder": "soundfile"}


def _ffmpeg_check(path: Path) -> dict:
    from .api.routes_yue2_upload import get_ffmpeg_bin
    ff = get_ffmpeg_bin()
    if not ff:
        raise AudioInvalid("no audio decoder is available to verify this file (install ffmpeg)")
    r = subprocess.run([ff, "-hide_banner", "-v", "error", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, timeout=300)
    if r.returncode != 0 or r.stderr.strip():
        msg = (r.stderr.decode("utf-8", "replace").strip().splitlines() or ["decode failed"])[-1][:120]
        raise AudioInvalid(f"the file is not valid audio ({msg})")
    return {"decoder": "ffmpeg"}


# containers libsndfile does not read: decoded by the fixed-argument ffmpeg check (M4A from uploads)
FFMPEG_ONLY_EXT = frozenset({"m4a"})


def validate_file(path: Union[Path, str], ext: str) -> dict:
    """Raise AudioInvalid unless the file fully decodes. Returns {sha256, size_bytes, ...decoder facts}."""
    path = Path(path)
    ext = (ext or "").lower().lstrip(".")
    size = path.stat().st_size
    if size == 0:
        raise AudioInvalid("the file is empty")
    with open(path, "rb") as f:
        head = f.read(12)
        if ext == "wav":
            _wav_header_ok(head, size)
            if _wav_truncated(f, size):
                raise AudioInvalid("the WAV file is truncated (its data chunk is shorter than declared)")
    if ext in FFMPEG_ONLY_EXT:
        facts = _ffmpeg_check(path)
    else:
        try:
            import soundfile  # noqa: F401
            facts = _soundfile_check(path, ext)
        except ImportError:
            facts = _ffmpeg_check(path)
    return {"sha256": sha256_of(path), "size_bytes": size, **facts}


# Extract check (audit D-005): an "extract" take whose samples correlate with the input mix at or above this is the mix
# itself, not an isolated part. Measured: the full mix came back at 0.981; a real isolated stem sits well below.
EXTRACT_NOT_ISOLATED_CORR = 0.8
CORR_RATE = 22050
CORR_SECONDS = 60


def _mono_f32(data: bytes, ext: str):
    """Decoded mono samples (first CORR_SECONDS, CORR_RATE Hz) via the fixed-argument ffmpeg; None when no ffmpeg."""
    import tempfile

    import numpy as np
    from .api.routes_yue2_upload import get_ffmpeg_bin
    ff = get_ffmpeg_bin()
    if not ff:
        return None
    fd, tmp = tempfile.mkstemp(prefix="l23_corr_", suffix="." + (ext or "wav").lstrip(".").lower())
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        r = subprocess.run([ff, "-hide_banner", "-v", "error", "-i", tmp, "-t", str(CORR_SECONDS), "-ac", "1",
                            "-ar", str(CORR_RATE), "-f", "f32le", "-"], capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float64)


def input_correlation(input_data: bytes, input_ext: str, output_data: bytes, output_ext: str) -> float | None:
    """|Pearson correlation| of the output with the input over their common start, or None when either cannot be
    decoded or is under a second (no verdict)."""
    import numpy as np
    a = _mono_f32(input_data, input_ext)
    b = _mono_f32(output_data, output_ext)
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n < CORR_RATE:
        return None
    a, b = a[:n], b[:n]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(abs(np.corrcoef(a, b)[0, 1]))


def validate_bytes(data: bytes, ext: str) -> dict:
    """validate_file for an in-memory upload (reference audio of a job): written to a temp file for the decoder."""
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix="l23_audiocheck_", suffix="." + (ext or "wav"))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return validate_file(tmp, ext)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
