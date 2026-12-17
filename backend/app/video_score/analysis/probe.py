"""Ingest / probe for the Cinematic Score Studio (WP-02): exact timing facts about a media file.

Timing is derived from packet timestamps (pts), not from container headers alone, so variable frame rate
and odd rotation are handled.  Failures are typed ``MediaError`` (code INVALID_INPUT, ``.reason`` says why).
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Optional

from app.video_score.media import (MediaError, confine, encode_to, ffprobe_json, find_ffmpeg, require_int)

MAX_BYTES = 8 * 1024 ** 3
MAX_DURATION_S = 4 * 3600
MAX_DIM = 8192
VFR_SPREAD = 0.02  # relative spread of frame intervals above which a clip is variable frame rate


def _magic_ok(head: bytes) -> bool:
    """Cheap container sniff so obvious non-media never reaches ffmpeg."""
    if len(head) < 12:
        return False
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip", b"pnot"):
        return True
    return (head[:4] == b"\x1a\x45\xdf\xa3" or head[:4] == b"RIFF" or head[:4] in (b"OggS", b"fLaC", b"FORM")
            or head[:3] == b"ID3" or head[:4] == b"\x00\x00\x01\xba" or head[:4] == b"\x00\x00\x01\xb3"
            or head[:3] == b"FLV" or head[:4] == b"0&\xb2u" or head[0] == 0x47
            or (head[0] == 0xFF and head[1] & 0xE0 == 0xE0) or head[:4] in (b"wvpk", b"MAC ", b"caff", b"\x30\x26\xb2\x75"))


def _frac(s: Optional[str]) -> Optional[Fraction]:
    try:
        if not s or s in ("0/0", "N/A"):
            return None
        f = Fraction(s)
        return f if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


@dataclass
class AudioStreamInfo:
    index: int
    codec: str
    channels: int
    channel_layout: str
    sample_rate: int
    duration_s: Optional[float]
    bit_rate: Optional[int]


@dataclass
class MediaProbe:
    path: str
    container: str
    size_bytes: int
    duration_s: float                   # container duration
    has_video: bool
    has_audio: bool
    # video
    codec: Optional[str] = None
    width: Optional[int] = None         # coded
    height: Optional[int] = None
    display_width: Optional[int] = None  # after rotation + SAR
    display_height: Optional[int] = None
    rotation_ccw: int = 0               # ffprobe display-matrix rotation (counter-clockwise degrees to apply), 0/90/180/270
    rotation_cw: int = 0                # same as clockwise degrees
    sample_aspect_ratio: str = "1:1"
    display_aspect_ratio: Optional[str] = None
    display_aspect_ratio_float: Optional[float] = None
    fps_nominal: Optional[float] = None   # r_frame_rate
    fps_avg: Optional[float] = None
    fps_min: Optional[float] = None
    fps_max: Optional[float] = None
    is_vfr: bool = False
    duration_frames: Optional[int] = None  # exact count of video frames (packets)
    video_duration_s: Optional[float] = None  # last pts + its duration - first pts
    video_duration_exact: Optional[str] = None  # exact rational seconds, e.g. "75/5"
    first_pts_s: Optional[float] = None
    audio_streams: list[AudioStreamInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def audio_sample_rate(self) -> Optional[int]:
        return self.audio_streams[0].sample_rate if self.audio_streams else None


def probe_media(path, *, roots=None, max_bytes: int = MAX_BYTES, max_duration_s: float = MAX_DURATION_S) -> MediaProbe:
    p = confine(path, roots=roots)
    if not p.is_file():
        raise MediaError("NOT_FOUND", "media file not found")
    size = p.stat().st_size
    if size == 0:
        raise MediaError("EMPTY", "media file is empty")
    if size > max_bytes:
        raise MediaError("TOO_LARGE", "media file exceeds the size limit")
    with open(p, "rb") as fh:
        head = fh.read(64)
    if not _magic_ok(head):
        raise MediaError("NOT_MEDIA", "file does not look like a media container")

    data = ffprobe_json(p, ["-show_format", "-show_streams", "-count_packets"], timeout=120)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    vids = [s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")]
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    if not vids and not auds:
        raise MediaError("NO_STREAMS", "no audio or video streams found")
    try:
        dur = float(fmt.get("duration") or 0.0)
    except ValueError:
        dur = 0.0
    if dur <= 0 and not vids:
        raise MediaError("CORRUPT", "media has no usable duration")
    if dur > max_duration_s:
        raise MediaError("TOO_LONG", "media exceeds the duration limit")

    out = MediaProbe(path=str(p), container=str(fmt.get("format_name", "")), size_bytes=size, duration_s=dur,
                     has_video=bool(vids), has_audio=bool(auds))
    for s in auds:
        try:
            ad = float(s["duration"]) if s.get("duration") not in (None, "N/A") else None
        except ValueError:
            ad = None
        br = s.get("bit_rate")
        out.audio_streams.append(AudioStreamInfo(
            int(s.get("index", 0)), str(s.get("codec_name", "")), int(s.get("channels") or 0),
            str(s.get("channel_layout") or ""), int(s.get("sample_rate") or 0), ad,
            int(br) if br and str(br).isdigit() else None))
    if vids:
        _fill_video(out, p, vids[0], dur)
    return out


def _fill_video(out: MediaProbe, p: Path, v: dict, container_dur: float) -> None:
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    if w <= 0 or h <= 0:
        raise MediaError("CORRUPT", "video stream has no frame size")
    if w > MAX_DIM or h > MAX_DIM:
        raise MediaError("TOO_BIG_FRAME", "video frame size exceeds the limit")
    out.codec, out.width, out.height = str(v.get("codec_name", "")), w, h

    rot = 0
    for sd in v.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    if not rot:
        tag = (v.get("tags") or {}).get("rotate")
        if tag and str(tag).lstrip("-").isdigit():
            rot = -int(tag) % 360  # legacy tag is clockwise
    rot %= 360
    if rot % 90:
        rot = 0
    out.rotation_ccw, out.rotation_cw = rot, (-rot) % 360

    sar = _frac((v.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or Fraction(1)
    out.sample_aspect_ratio = f"{sar.numerator}:{sar.denominator}"
    dar = Fraction(w, h) * sar
    sw = int(round(w * sar))
    if rot in (90, 270):
        dar = 1 / dar
        out.display_width, out.display_height = h, sw
    else:
        out.display_width, out.display_height = sw, h
    out.display_aspect_ratio = f"{dar.numerator}:{dar.denominator}"
    out.display_aspect_ratio_float = float(dar)

    r, a = _frac(v.get("r_frame_rate")), _frac(v.get("avg_frame_rate"))
    out.fps_nominal = float(r) if r else None
    out.fps_avg = float(a) if a else None

    try:
        npk = int(v.get("nb_read_packets") or 0)
    except ValueError:
        npk = 0
    pk = ffprobe_json(p, ["-select_streams", f"v:{int(v.get('index', 0))}",
                          "-show_entries", "packet=pts,duration,dts", "-of", "json"], timeout=120,
                      max_stdout=32 * 1024 * 1024)
    tb = _frac(v.get("time_base")) or Fraction(1, 1000)
    pts, durs = [], []
    for k in pk.get("packets") or []:
        x = k.get("pts", k.get("dts"))
        if x in (None, "N/A"):
            continue
        pts.append(int(x))
        try:
            durs.append(int(k["duration"]))
        except (KeyError, ValueError, TypeError):
            durs.append(0)
    if not pts:
        raise MediaError("CORRUPT", "video stream has no decodable packets")
    order = sorted(range(len(pts)), key=pts.__getitem__)
    spts = [pts[i] for i in order]
    n = len(spts) if not npk else npk
    out.duration_frames = n
    deltas = [b - a_ for a_, b in zip(spts, spts[1:]) if b > a_]
    if deltas:
        med = statistics.median(deltas)
        lo, hi = min(deltas), max(deltas)
        out.is_vfr = (hi - lo) / med > VFR_SPREAD
        out.fps_min = float(1 / (hi * tb))
        out.fps_max = float(1 / (lo * tb))
        last_dur = durs[order[-1]] or int(med)
    else:
        last_dur = durs[order[-1]] or 0
    exact = (spts[-1] - spts[0] + last_dur) * tb
    out.video_duration_exact = f"{exact.numerator}/{exact.denominator}"
    out.video_duration_s = float(exact)
    out.first_pts_s = float(spts[0] * tb)
    if not out.is_vfr and out.fps_avg is None and exact > 0:
        out.fps_avg = float(n / exact)
    if out.is_vfr and exact > 0:
        out.fps_avg = float(n / exact)


# ----------------------------------------------------------------------------- proxy + audio extraction

def make_proxy(src, dst, *, height: int = 360, probe: Optional[MediaProbe] = None, roots=None,
               max_bytes: int = 512 * 1024 ** 2, timeout: float = 1800.0) -> Path:
    """Low-resolution preview. Every frame keeps its original timestamp (no fps conversion, passthrough sync).

    Output is upright (ffmpeg applies the rotation metadata while transcoding).
    """
    height = require_int("height", height, 90, 1080)
    s = confine(src, roots=roots)
    pr = probe or probe_media(s, roots=roots)
    if not pr.has_video:
        raise MediaError("NO_VIDEO", "no video stream to make a proxy from")
    info = find_ffmpeg()
    venc = "mpeg4" if info.has_encoder("mpeg4") else ("mjpeg" if info.has_encoder("mjpeg") else None)
    if venc is None:
        raise MediaError("FFMPEG_MISSING", "no usable preview video encoder in this FFmpeg build")
    vf = f"scale=-2:{height}:flags=bicubic"

    def build():
        a = ["-protocol_whitelist", "file", "-i", str(s), "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough",
             "-c:v", venc, "-q:v", "6" if venc == "mpeg4" else "8", "-pix_fmt", "yuvj420p" if venc == "mjpeg" else "yuv420p",
             "-threads", "1", "-movflags", "+faststart", "-map_metadata", "-1"]
        if pr.has_audio and info.has_encoder("aac"):
            a += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "96k"]
        return a

    return encode_to(Path(dst), build, fmt="mp4", max_bytes=max_bytes, timeout=timeout, roots=roots)


def extract_audio(src, dst, *, probe: Optional[MediaProbe] = None, stream: int = 0, channels: Optional[int] = None,
                  roots=None, max_bytes: int = 2 * 1024 ** 3, timeout: float = 1800.0) -> Path:
    """Decode an audio stream to a 48 kHz 32-bit float WAV (channel count kept unless ``channels`` is given)."""
    stream = require_int("stream", stream, 0, 63)
    if channels is not None:
        channels = require_int("channels", channels, 1, 8)
    s = confine(src, roots=roots)
    pr = probe or probe_media(s, roots=roots)
    if not pr.has_audio or stream >= len(pr.audio_streams):
        raise MediaError("NO_AUDIO", "media has no such audio stream")

    def build():
        a = ["-protocol_whitelist", "file", "-i", str(s), "-map", f"0:a:{stream}", "-vn", "-ar", "48000",
             "-c:a", "pcm_f32le", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact"]
        if channels:
            a += ["-ac", str(channels)]
        return a

    return encode_to(Path(dst), build, fmt="wav", max_bytes=max_bytes, timeout=timeout, roots=roots)
