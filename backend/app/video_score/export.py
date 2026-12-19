"""Exports of the Cinematic Score Studio (WP-07): audio masters, stems, scored video, cue sheets, EDL/FCPXML/OTIO.

Rules enforced here
  * Every output path is built from a plain file name inside the caller-given ``out_dir``; separators, ``..``,
    drive letters and absolute names are rejected (PATH_DENIED). Intermediates live in a private work folder that is
    inside ``out_dir`` and removed afterwards. Encoded files are written atomically through ``media.encode_to``.
  * ffmpeg is the project ffmpeg located by ``media.find_ffmpeg`` (LGPL build preferred). Encoders are detected, not
    assumed: an unavailable format raises ``MediaError(reason="ENCODER_UNAVAILABLE")`` and ``export_capabilities``
    reports it; there is never a silent fallback to another format or encoder.
  * Metadata (WAV: the muxer always writes its own ISFT=Lavf, so only title + comment carry L23; FLAC/MP3/MP4 also get
    ``software``): title, ``software`` and, unless the caller toggles it off, an "AI-generated music" comment.
    Source metadata and chapters are dropped (``-map_metadata -1``), so no paths, GPS, device or user names leak.
  * ``Hooks.gate`` (rights gate, WP-08 wires the real one: RIGHTS_REQUIRED) runs BEFORE anything is written;
    ``Hooks.audit`` receives one path-free event after success.

Documented limits of the interchange files (all three are UNVERIFIED IN AN NLE; owner import is separate evidence):
  * EDL: CMX3600-style, audio only (track ``AA``), non-drop-frame timecode counted at the nominal integer rate even for
    23.976/29.97 (drop-frame is not written), start timecode 00:00:00:00, one event per cue, hit points as ``* LOC:``.
  * FCPXML: version 1.9 structure, one asset (the music master, referenced by relative file name only), one
    asset-clip per cue (overlapping cues on connected lanes), hit points as markers. Only a structural check is done
    here (``validate_fcpxml``), no DTD is available offline.
  * OTIO: audio tracks of Clips with ExternalReference to the master, hit points as Markers; round-trip equality
    is checked with the installed ``opentimelineio``.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import tempfile
import wave
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np

from . import media
from .media import IN_ARGS, MediaError
from .cuesheet import fill_legacy_hit_classes
from .models import Cue, CueSheet, HitPoint
from .render import ScoreRender, cue_stems, decode_audio, match_channels, mix_dialogue_and_music
from .sync.duration import parse_fps

SOFTWARE = "L23 Cinematic Score Studio"
AI_COMMENT = "AI-generated music (L23 Cinematic Score Studio)"
MASTER_NAME = "music_mix.wav"          # media name referenced by EDL / FCPXML / OTIO
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,120}$")
_WIN_RESERVED = re.compile(r"^(con|prn|aux|nul|conin\$|conout\$|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])$", re.I)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


# ----------------------------------------------------------------------------- hooks, metadata, paths

@dataclass
class Hooks:
    """Integration points for WP-08. ``gate(action)`` may raise (e.g. L23Error RIGHTS_REQUIRED) to block an export."""
    gate: Optional[Callable[[str], None]] = None
    audit: Optional[Callable[[dict], None]] = None


@dataclass
class ExportMeta:
    title: str = "L23 score"
    ai_tag: bool = True          # VID-086: user toggle removes the AI-generated statement

    def tags(self) -> list[str]:
        t = [f"title={_clean(self.title, 120) or 'L23 score'}", f"software={SOFTWARE}"]
        if self.ai_tag:
            t.append(f"comment={AI_COMMENT}")
        out: list[str] = []
        for x in t:
            out += ["-metadata", x]
        return out


def _clean(text: str, limit: int) -> str:
    return _CTRL_RE.sub(" ", str(text)).strip()[:limit]


def _begin(hooks: Optional[Hooks], action: str) -> None:
    if hooks and hooks.gate:
        hooks.gate(action)


def _done(hooks: Optional[Hooks], action: str, **info) -> None:
    if hooks and hooks.audit:
        hooks.audit({"action": action, **info})


def _out_dir(out_dir) -> Path:
    s = str(out_dir)
    if not s or "\x00" in s:
        raise MediaError("PATH_DENIED", "invalid output directory")
    d = Path(out_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_out_path(out_dir, name: str) -> Path:
    """``out_dir/name`` where ``name`` is a plain file name. Traversal, separators, absolute/drive names are rejected."""
    d = _out_dir(out_dir)
    if not isinstance(name, str) or not _NAME_RE.match(name) or ".." in name or name.endswith((".", " ")) \
            or _WIN_RESERVED.match(name.split(".", 1)[0].rstrip(" ")):
        raise MediaError("PATH_DENIED", "output file name must be a plain file name")
    p = (d / name).resolve()
    if p.parent != d:
        raise MediaError("PATH_DENIED", "output path escapes the output directory")
    return p


class _Work:
    """Private work folder inside the output directory, always removed."""

    def __init__(self, out_dir):
        self.root = _out_dir(out_dir)

    def __enter__(self) -> Path:
        self.dir = Path(tempfile.mkdtemp(prefix=".l23work_", dir=self.root))
        return self.dir

    def __exit__(self, *exc):
        shutil.rmtree(self.dir, ignore_errors=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_pcm24_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    a = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    a = a[:, None] if a.ndim == 1 else a
    q = np.rint(a * 8388607.0).astype("<i4")
    raw = q.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(3)
        w.setframerate(int(sr))
        w.writeframes(raw.tobytes())


# ----------------------------------------------------------------------------- audio export

AUDIO_FORMATS = {"wav": ("pcm_s24le", "wav"), "flac": ("flac", "flac"), "mp3": ("libmp3lame", "mp3")}


def export_capabilities() -> dict:
    """Which master formats this machine's ffmpeg can write, with an honest reason when one cannot."""
    try:
        info = media.find_ffmpeg()
    except MediaError as e:
        why = f"ffmpeg not found: {e}"
        return {"ffmpeg": None, "license": None, "formats": {f: {"available": False, "reason": why} for f in AUDIO_FORMATS},
                "scored_video": {"available": False, "reason": why}}
    fm = {}
    for f, (enc, _mux) in AUDIO_FORMATS.items():
        ok = info.has_encoder(enc)
        fm[f] = {"available": ok, "encoder": enc,
                 "reason": "" if ok else f"this ffmpeg build ({info.license}) has no '{enc}' encoder; format disabled"}
    return {"ffmpeg": info.version, "license": info.license, "source": info.source, "formats": fm,
            "scored_video": {"available": info.has_encoder("aac") or info.has_encoder("flac"),
                             "audio_codecs": {c: info.has_encoder(c) for c in ("aac", "flac")}, "video": "stream copy"}}


def _require_encoder(enc: str, what: str) -> media.FFmpegInfo:
    info = media.find_ffmpeg()
    if not info.has_encoder(enc):
        raise MediaError("ENCODER_UNAVAILABLE", f"{what} is not available: ffmpeg has no '{enc}' encoder",
                         f"ffmpeg license={info.license}, source={info.source}")
    return info


def _max_bytes(seconds: float, ch: int, sr: int) -> int:
    return int(seconds * sr * ch * 4 + (64 << 20))


def export_audio(audio: np.ndarray, sr: int, out_dir, name: str, fmt: str, *, meta: Optional[ExportMeta] = None,
                 hooks: Optional[Hooks] = None, mp3_bitrate_k: int = 320, timeout: float = 600.0) -> dict:
    """Write one master. WAV is 24-bit PCM, FLAC 24-bit lossless (decodes to the same samples as the WAV), MP3 libmp3lame."""
    fmt = fmt.lower()
    if fmt not in AUDIO_FORMATS:
        raise MediaError("BAD_ARGUMENT", f"unknown audio format '{fmt}'")
    enc, mux = AUDIO_FORMATS[fmt]
    _begin(hooks, f"export.audio.{fmt}")
    dst = safe_out_path(out_dir, name)
    if dst.suffix.lower() != "." + fmt:
        raise MediaError("BAD_ARGUMENT", f"file name must end with .{fmt}")
    _require_encoder(enc, fmt.upper())
    meta = meta or ExportMeta()
    a = np.asarray(audio, dtype=np.float64)
    a = a[:, None] if a.ndim == 1 else a
    with _Work(out_dir) as w:
        src = w / "in.wav"
        _write_pcm24_wav(src, a, sr)
        opts = ["-c:a", enc]
        if fmt == "mp3":
            opts += ["-b:a", f"{int(mp3_bitrate_k)}k", "-id3v2_version", "3", "-write_id3v1", "0"]
        media.encode_to(dst, lambda: [*IN_ARGS, "-i", str(src), "-map", "0:a:0", "-map_metadata", "-1",
                                      *opts, *meta.tags()],
                        fmt=mux, max_bytes=_max_bytes(a.shape[0] / sr, a.shape[1], sr), timeout=timeout, roots=[_out_dir(out_dir)])
    res = {"path": str(dst), "format": fmt, "encoder": enc, "samples": int(a.shape[0]), "sample_rate": int(sr),
           "channels": int(a.shape[1]), "bytes": dst.stat().st_size, "sha256": _sha256(dst), "ai_tag": meta.ai_tag}
    _done(hooks, f"export.audio.{fmt}", format=fmt, bytes=res["bytes"])
    return res


def export_stems(render: ScoreRender, out_dir, *, prefix: str = "stem", fmt: str = "wav", meta: Optional[ExportMeta] = None,
                 hooks: Optional[Hooks] = None) -> dict:
    """Per-cue stems + merged mix. Stems are post-sync, post-ducking MUSIC only and sum to the merged mix."""
    _begin(hooks, "export.stems")
    meta = meta or ExportMeta()
    out = {"stems": [], "merged": None}
    for i, (cue_id, stem) in enumerate(cue_stems(render), start=1):
        m = ExportMeta(f"{meta.title} stem {i:02d}", meta.ai_tag)
        r = export_audio(stem, render.sample_rate, out_dir, f"{prefix}_{i:02d}.{fmt}", fmt, meta=m)
        out["stems"].append({**r, "cue_id": cue_id})
    if render.accent_stem is not None:     # WP-20/21: the accent layer is its own labelled stem, never mixed invisibly
        m = ExportMeta(f"{meta.title} accents", meta.ai_tag)
        r = export_audio(render.accent_stem, render.sample_rate, out_dir, f"{prefix}_accents.{fmt}", fmt, meta=m)
        out["stems"].append({**r, "cue_id": None, "stem": "accents",
                             "label": (render.arrangement or {}).get("accent_label", "accent layer")})
    out["merged"] = export_audio(render.audio, render.sample_rate, out_dir, f"{prefix}_merged.{fmt}", fmt, meta=meta)
    _done(hooks, "export.stems", count=len(out["stems"]))
    return out


# ----------------------------------------------------------------------------- scored video

def video_signature(path, *, roots=None) -> dict:
    """Stream facts used to prove stream-copied video is untouched: size, frame rate, packet count and pts list (ms)."""
    p = media.confine(path, roots=roots)
    d = media.ffprobe_json(p, ["-select_streams", "v:0", "-show_entries",
                               "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,start_time,time_base:"
                               "packet=pts_time,dts_time,duration_time,flags"], max_stdout=64 << 20)
    s = (d.get("streams") or [{}])[0]
    pk = d.get("packets", [])
    return {"codec": s.get("codec_name"), "width": s.get("width"), "height": s.get("height"),
            "r_frame_rate": s.get("r_frame_rate"), "avg_frame_rate": s.get("avg_frame_rate"),
            "start_time": float(s.get("start_time") or 0.0), "frames": len(pk),
            "pts_ms": [round(float(x.get("pts_time", 0)) * 1000, 3) for x in pk],
            "keyframes": [i for i, x in enumerate(pk) if "K" in x.get("flags", "")]}


def _stream_start(p: Path, kind: str) -> Optional[float]:
    d = media.ffprobe_json(p, ["-select_streams", kind, "-show_entries", "stream=start_time,duration"])
    s = (d.get("streams") or [None])[0]
    if s is None:
        return None
    return float(s.get("start_time") or 0.0)


def export_scored_video(video_path, score: ScoreRender, out_dir, name: str, *, mix_original: bool = False,
                        dialogue_gain_db: float = 0.0, audio_codec: str = "aac", audio_bitrate_k: int = 256,
                        meta: Optional[ExportMeta] = None, hooks: Optional[Hooks] = None, verify: bool = True,
                        video_roots=None, max_bytes: int = 4 << 30, timeout: float = 1800.0,
                        loudness_mode: Optional[str] = None, loudness_target_lufs: Optional[float] = None,
                        loudness_tolerance_lu: Optional[float] = None) -> dict:
    """Mux ``score`` into the video. Video is stream-copied; the audio is the music alone (``mix_original=False``) or the
    music over the original audio (``True``; duck by passing ``dialogue_regions`` to ``render_cuesheet``).

    ``audio_codec``: ``aac`` -> .mp4/.mov/.m4v, ``flac`` (lossless, for null tests) -> .mkv. The audio always starts at the
    first video frame (video start_time is compensated with -itsoffset).
    """
    _begin(hooks, "export.scored_video")
    dst = safe_out_path(out_dir, name)
    ext = dst.suffix.lower()
    table = {"aac": ({".mp4", ".mov", ".m4v"}, {".mp4": "mp4", ".mov": "mov", ".m4v": "ipod"}),
             "flac": ({".mkv"}, {".mkv": "matroska"})}
    if audio_codec not in table or ext not in table[audio_codec][0]:
        raise MediaError("BAD_ARGUMENT", "audio_codec must be 'aac' with .mp4/.mov/.m4v or 'flac' with .mkv")
    _require_encoder(audio_codec, f"{audio_codec} audio in the scored video")
    vp = media.confine(video_path, roots=video_roots)
    meta = meta or ExportMeta()
    sr = score.sample_rate
    music = score.audio
    dlg = None
    if mix_original:
        dlg = decode_audio(vp, sr, music.shape[1], roots=video_roots)
    mix = mix_dialogue_and_music(music, dlg, dialogue_gain_db=dialogue_gain_db)
    from . import loudness as _ld          # VID-081: selectable loudness target (default report_only = measure only)
    lmode = loudness_mode or _ld.LOUDNESS_MODE
    src_for_loudness = dlg if dlg is not None else (decode_audio(vp, sr, music.shape[1], roots=video_roots)
                                                    if lmode == "match_source" else None)
    mixed, lrep = _ld.apply_loudness_target(mix.audio, sr, mode=lmode, target_lufs=loudness_target_lufs,
                                            tolerance_lu=loudness_tolerance_lu, source_audio=src_for_loudness)
    if lrep.gain_db_applied:
        mix = type(mix)(mixed, mix.gain * 10 ** (lrep.gain_db_applied / 20), lrep.peak_after_dbfs)
    v0 = _stream_start(vp, "v:0")
    if v0 is None:
        raise MediaError("NO_VIDEO", "the source has no video stream")
    with _Work(out_dir) as w:
        wav = w / "audio.wav"
        _write_pcm24_wav(wav, mix.audio, sr)
        codec_opts = ["-c:a", audio_codec] + (["-b:a", f"{int(audio_bitrate_k)}k"] if audio_codec == "aac" else [])
        mov = ["-movflags", "+faststart"] if ext in (".mp4", ".mov", ".m4v") else []

        def args():
            return [*IN_ARGS, "-i", str(vp), *( ["-itsoffset", f"{v0:.6f}"] if v0 > 0 else []), *IN_ARGS, "-i", str(wav),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *codec_opts, "-map_metadata", "-1",
                    "-map_chapters", "-1", *mov, *meta.tags()]
        media.encode_to(dst, args, fmt=table[audio_codec][1][ext], max_bytes=max_bytes, timeout=timeout,
                        roots=[_out_dir(out_dir)])
    res = {"path": str(dst), "audio_codec": audio_codec, "mode": "mix_original" if mix_original else "music_only",
           "dialogue_source": ("none" if mix_original and dlg is None else ("original" if mix_original else "not_used")),
           "mix_gain": mix.gain, "mix_peak_dbfs": mix.peak_dbfs, "bytes": dst.stat().st_size, "sha256": _sha256(dst),
           "ai_tag": meta.ai_tag, "video": "stream copy", "loudness": lrep.to_dict()}
    if verify:
        a, b = video_signature(vp, roots=video_roots), video_signature(dst)
        res["video_identical"] = {k: a[k] == b[k] for k in ("codec", "width", "height", "r_frame_rate", "frames")}
        res["video_identical"]["pts"] = a["pts_ms"] == b["pts_ms"]
        res["video_pts_max_diff_ms"] = (max(abs(x - y) for x, y in zip(a["pts_ms"], b["pts_ms"])) if a["frames"] == b["frames"] and a["frames"] else None)
        res["av_sync"] = measure_av_sync(dst)
    _done(hooks, "export.scored_video", mode=res["mode"], bytes=res["bytes"])
    return res


def measure_av_sync(path, expected_onset_s: Optional[float] = None, *, window_s: float = 0.4, roots=None) -> dict:
    """Measure A/V alignment of a media file.

    * ``start_delta_ms``: audio stream start_time - video stream start_time (container level);
    * ``duration_delta_ms``: audio duration - video duration;
    * with ``expected_onset_s``: the audio is decoded and the first sample above 20 % of the local peak inside
      +/- ``window_s`` of the expected click is located; ``onset_error_ms`` = measured - expected (content level).
    """
    p = media.confine(path, roots=roots)
    d = media.ffprobe_json(p, ["-show_entries", "stream=codec_type,start_time,duration"])
    st = {s["codec_type"]: s for s in d.get("streams", []) if s.get("codec_type") in ("video", "audio")}
    out: dict = {}
    if "video" in st and "audio" in st:
        f = lambda s, k: float(s.get(k) or 0.0)
        out["start_delta_ms"] = round((f(st["audio"], "start_time") - f(st["video"], "start_time")) * 1000, 3)
        out["duration_delta_ms"] = round((f(st["audio"], "duration") - f(st["video"], "duration")) * 1000, 3)
    if expected_onset_s is not None:
        sr = 48000
        a = decode_audio(p, sr, 1, roots=roots)
        if a is None:
            raise MediaError("NO_AUDIO", "no audio stream to measure")
        x = np.abs(a[:, 0])
        i0, i1 = max(0, int((expected_onset_s - window_s) * sr)), min(len(x), int((expected_onset_s + window_s) * sr))
        seg = x[i0:i1]
        if seg.size == 0 or seg.max() < 1e-4:
            out["onset_error_ms"] = None
            out["note"] = "no onset found in the window"
        else:
            k = int(np.argmax(seg > 0.2 * seg.max()))
            out["measured_onset_s"] = round((i0 + k) / sr, 6)
            out["onset_error_ms"] = round(((i0 + k) / sr - expected_onset_s) * 1000, 3)
    return out


# ----------------------------------------------------------------------------- cue sheet CSV / JSON

CSV_COLUMNS = ["row_type", "id", "cue_id", "idx", "start_us", "end_us", "title", "role", "prompt", "tempo_bpm", "key",
               "instruments", "intensity_start", "intensity_end", "vocal", "lyrics", "seed", "locked", "gen_status",
               "take_id", "take_ids", "scene_ids", "target_us", "kind", "weight", "tolerance_ms", "snap", "achieved_us",
               "error_ms", "video_id", "duration_us", "fps", "target_curve_ref", "global_json", "hit_class", "origin",
               "accent_ok", "recipe", "class_source"]
# WP-16 hit fields (written on hit rows). Import: a column that is absent (an old CSV) leaves the key out of the hit
# payload, so the model default applies and cuesheet.fill_legacy_hit_classes gives the per-mode class.
_FORMULA = ("=", "+", "-", "@", "\t", "\r", "'")


def _esc(v: str) -> str:
    return "'" + v if v and v[0] in _FORMULA else v


def _unesc(v: str) -> str:
    return v[1:] if len(v) > 1 and v[0] == "'" and v[1] in _FORMULA else v


def _ostr(v: Optional[str]) -> str:
    """Optional string: None -> '', '' -> a lone quote (so the two stay distinguishable)."""
    return "" if v is None else ("'" if v == "" else _esc(v))


def _unostr(v: str) -> Optional[str]:
    return None if v == "" else ("" if v == "'" else _unesc(v))


def _opt(v) -> str:
    return "" if v is None else repr(v) if isinstance(v, float) else str(v)


def cuesheet_to_json(cs: CueSheet) -> str:
    """Machine cue sheet: a small envelope around the strict schema, canonical key order, indented."""
    body = json.loads(cs.to_json())
    return json.dumps({"format": "l23.cuesheet", "schema_version": cs.schema_version, "cuesheet": body}, sort_keys=True,
                      indent=2, ensure_ascii=True) + "\n"


def cuesheet_from_json(text: str) -> CueSheet:
    d = json.loads(text)
    if not isinstance(d, dict) or d.get("format") != "l23.cuesheet" or "cuesheet" not in d:
        raise MediaError("BAD_ARGUMENT", "not an l23.cuesheet JSON document")
    return CueSheet.model_validate(d["cuesheet"])


def cuesheet_to_csv(cs: CueSheet) -> str:
    """One ``sheet`` row, then one ``cue`` row per cue and one ``hit`` row per hit point (UTF-8, CRLF, formula-escaped)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, CSV_COLUMNS, lineterminator="\r\n")
    w.writeheader()
    w.writerow({"row_type": "sheet", "video_id": _esc(cs.video_id), "duration_us": cs.duration_us, "fps": cs.fps,
                "target_curve_ref": _esc(cs.target_curve_ref or ""),
                "global_json": _esc(json.dumps(cs.global_, sort_keys=True, ensure_ascii=True))})
    for c in cs.cues:
        w.writerow({"row_type": "cue", "id": _esc(c.id), "idx": c.idx, "start_us": c.start_us, "end_us": c.end_us,
                    "title": _esc(c.title), "role": c.role, "prompt": _esc(c.prompt), "tempo_bpm": _opt(c.tempo_bpm),
                    "key": _ostr(c.key), "instruments": _esc(json.dumps(c.instruments, ensure_ascii=True)),
                    "intensity_start": repr(c.intensity_start), "intensity_end": repr(c.intensity_end),
                    "vocal": int(c.vocal), "lyrics": _esc(c.lyrics), "seed": _opt(c.seed), "locked": int(c.locked),
                    "gen_status": c.gen_status, "take_id": _ostr(c.take_id),
                    "take_ids": _esc(json.dumps(c.take_ids)), "scene_ids": _esc(json.dumps(c.scene_ids))})
    for h in cs.hit_points:
        w.writerow({"row_type": "hit", "id": _esc(h.id), "cue_id": _esc(h.cue_id), "target_us": h.target_us, "kind": h.kind,
                    "weight": repr(h.weight), "tolerance_ms": h.tolerance_ms, "snap": h.snap,
                    "achieved_us": _opt(h.achieved_us), "error_ms": _opt(h.error_ms),
                    "hit_class": _esc(h.hit_class), "origin": _esc(h.origin), "accent_ok": int(h.accent_ok),
                    "recipe": _ostr(h.recipe), "class_source": _esc(h.class_source)})
    return buf.getvalue()


def cuesheet_from_csv(text: str, mode: Optional[str] = None) -> CueSheet:
    """Read a cue-sheet CSV. ``mode`` (optional) applies the per-mode default class to hits whose CSV has no hit-class
    columns (an old CSV); without it those hits keep the model default and stay unmarked until the caller fills them."""
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = list(reader)
    cols = set(reader.fieldnames or [])
    sheet = next((r for r in rows if r["row_type"] == "sheet"), None)
    if sheet is None:
        raise MediaError("BAD_ARGUMENT", "CSV has no sheet row")
    i = lambda v: None if v == "" else int(v)
    f = lambda v: None if v == "" else float(v)
    cues = [{"id": _unesc(r["id"]), "idx": int(r["idx"]), "start_us": int(r["start_us"]), "end_us": int(r["end_us"]),
             "scene_ids": json.loads(_unesc(r["scene_ids"]) or "[]"), "title": _unesc(r["title"]), "role": r["role"],
             "prompt": _unesc(r["prompt"]), "tempo_bpm": f(r["tempo_bpm"]), "key": _unostr(r["key"]),
             "instruments": json.loads(_unesc(r["instruments"]) or "[]"), "intensity_start": float(r["intensity_start"]),
             "intensity_end": float(r["intensity_end"]), "vocal": r["vocal"] == "1", "lyrics": _unesc(r["lyrics"]),
             "seed": i(r["seed"]), "locked": r["locked"] == "1", "gen_status": r["gen_status"],
             "take_id": _unostr(r["take_id"]),
             "take_ids": json.loads(_unesc(r["take_ids"]) or "[]")} for r in rows if r["row_type"] == "cue"]
    hits = []
    for r in rows:
        if r["row_type"] != "hit":
            continue
        h = {"id": _unesc(r["id"]), "cue_id": _unesc(r["cue_id"]), "target_us": int(r["target_us"]), "kind": r["kind"],
             "weight": float(r["weight"]), "tolerance_ms": int(r["tolerance_ms"]), "snap": r["snap"],
             "achieved_us": i(r["achieved_us"]), "error_ms": f(r["error_ms"])}
        if "hit_class" in cols:  # WP-16 columns: present only in a CSV written after WP-16
            h.update({"hit_class": _unesc(r["hit_class"]), "origin": _unesc(r["origin"]),
                      "accent_ok": r["accent_ok"] == "1", "recipe": _unostr(r["recipe"]),
                      "class_source": _unesc(r["class_source"])})
        hits.append(h)
    out = CueSheet.model_validate({"video_id": _unesc(sheet["video_id"]), "duration_us": int(sheet["duration_us"]),
                                   "fps": sheet["fps"], "cues": cues, "hit_points": hits,
                                   "target_curve_ref": _unesc(sheet["target_curve_ref"]) or None,
                                   "global": json.loads(_unesc(sheet["global_json"]) or "{}")})
    return fill_legacy_hit_classes(out, mode) if mode else out


def _write_text(dst: Path, text: str, newline: str = "") -> None:
    tmp = dst.with_name(dst.name + ".part")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def export_cuesheet(cs: CueSheet, out_dir, base: str = "cuesheet", *, hooks: Optional[Hooks] = None) -> dict:
    _begin(hooks, "export.cuesheet")
    pj, pc = safe_out_path(out_dir, base + ".json"), safe_out_path(out_dir, base + ".csv")
    _write_text(pj, cuesheet_to_json(cs))
    _write_text(pc, cuesheet_to_csv(cs))
    _done(hooks, "export.cuesheet", cues=len(cs.cues), hits=len(cs.hit_points))
    return {"json": str(pj), "csv": str(pc), "cues": len(cs.cues), "hits": len(cs.hit_points)}


# ----------------------------------------------------------------------------- timecode helpers

def _fps(cs: CueSheet, fps) -> Fraction:
    f = parse_fps(fps if fps is not None else (cs.fps or "25/1"))
    if f <= 0:
        raise MediaError("BAD_ARGUMENT", "invalid fps")
    return f


def us_to_frames(us: int, fps: Fraction) -> int:
    return int((Fraction(us, 1_000_000) * fps).__round__())


def frames_to_tc(frames: int, fps: Fraction) -> str:
    nom = max(1, int(round(float(fps))))
    s, f = divmod(frames, nom)
    return f"{s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d}:{f:02d}"


def tc_to_frames(tc: str, fps: Fraction) -> int:
    nom = max(1, int(round(float(fps))))
    h, m, s, f = (int(x) for x in tc.split(":"))
    return ((h * 60 + m) * 60 + s) * nom + f


def _lanes(cues: Sequence[Cue]) -> list[tuple[int, Cue]]:
    ends: list[int] = []
    out = []
    for c in sorted(cues, key=lambda c: (c.start_us, c.idx)):
        for ln, e in enumerate(ends):
            if e <= c.start_us:
                ends[ln] = c.end_us
                break
        else:
            ln = len(ends)
            ends.append(c.end_us)
        out.append((ln, c))
    return out


def _line(text: str, n: int = 120) -> str:
    return _clean(text, n).replace("\n", " ")


# ----------------------------------------------------------------------------- EDL

def cuesheet_to_edl(cs: CueSheet, *, fps=None, title: str = "L23 SCORE", media_name: str = MASTER_NAME) -> str:
    """CMX3600-style audio EDL. UNVERIFIED IN AN NLE. Non-drop-frame TC, 00:00:00:00 start, one event per cue."""
    fr = _fps(cs, fps)
    lines = [f"TITLE: {_line(title, 60).upper()}", "FCM: NON-DROP FRAME", ""]
    for n, c in enumerate(sorted(cs.cues, key=lambda c: (c.start_us, c.idx)), start=1):
        a, b = frames_to_tc(us_to_frames(c.start_us, fr), fr), frames_to_tc(us_to_frames(c.end_us, fr), fr)
        lines.append(f"{n:03d}  AX       AA        C        {a} {b} {a} {b}")
        lines.append(f"* FROM CLIP NAME: {media_name}")
        if c.title:
            lines.append(f"* COMMENT: {_line(c.title)}")
        for h in sorted((h for h in cs.hit_points if h.cue_id == c.id), key=lambda h: h.target_us):
            lines.append(f"* LOC: {frames_to_tc(us_to_frames(h.target_us, fr), fr)} RED      HIT {h.kind} w={h.weight:g}")
        lines.append("")
    return "\r\n".join(lines)


def export_edl(cs: CueSheet, out_dir, name: str = "cuesheet.edl", *, fps=None, hooks: Optional[Hooks] = None) -> dict:
    _begin(hooks, "export.edl")
    dst = safe_out_path(out_dir, name)
    _write_text(dst, cuesheet_to_edl(cs, fps=fps))
    _done(hooks, "export.edl", events=len(cs.cues))
    return {"path": str(dst), "format": "cmx3600-audio", "verified_in_nle": False, "status": "unverified in an NLE"}


# ----------------------------------------------------------------------------- FCPXML

def _rt(frames: int, fps: Fraction) -> str:
    v = Fraction(frames) / fps
    return "0s" if v == 0 else (f"{v.numerator}s" if v.denominator == 1 else f"{v.numerator}/{v.denominator}s")


def cuesheet_to_fcpxml(cs: CueSheet, *, fps=None, title: str = "L23 score", width: int = 1920, height: int = 1080,
                       sample_rate: int = 48000, channels: int = 2, media_name: str = MASTER_NAME) -> str:
    """FCPXML 1.9 (structure only; UNVERIFIED IN AN NLE). Markers sit inside their clip, in the master's (= timeline) time."""
    fr = _fps(cs, fps)
    total = us_to_frames(cs.duration_us or max((c.end_us for c in cs.cues), default=0), fr)
    root = ET.Element("fcpxml", version="1.9")
    res = ET.SubElement(root, "resources")
    ET.SubElement(res, "format", id="r1", frameDuration=_rt(1, fr), width=str(width), height=str(height))
    asset = ET.SubElement(res, "asset", id="r2", name=_line(media_name, 60), start="0s", duration=_rt(total, fr),
                          hasAudio="1", audioSources="1", audioChannels=str(channels), audioRate=str(sample_rate))
    ET.SubElement(asset, "media-rep", kind="original-media", src=media_name)
    lib = ET.SubElement(root, "library")
    ev = ET.SubElement(lib, "event", name=_line(title, 60))
    pr = ET.SubElement(ev, "project", name=_line(title, 60))
    seq = ET.SubElement(pr, "sequence", format="r1", duration=_rt(total, fr), tcStart="0s", tcFormat="NDF",
                        audioLayout="stereo" if channels > 1 else "mono", audioRate="48k")
    spine = ET.SubElement(seq, "spine")
    gap = ET.SubElement(spine, "gap", name="Video", offset="0s", start="0s", duration=_rt(total, fr))
    for ln, c in _lanes(cs.cues):
        s, e = us_to_frames(c.start_us, fr), us_to_frames(c.end_us, fr)
        clip = ET.SubElement(gap, "asset-clip", ref="r2", lane=str(-(ln + 1)), offset=_rt(s, fr),
                             name=_line(c.title or f"cue {c.idx}", 60), start=_rt(s, fr), duration=_rt(e - s, fr),
                             audioRole="music")
        for h in sorted((h for h in cs.hit_points if h.cue_id == c.id), key=lambda h: h.target_us):
            ET.SubElement(clip, "marker", start=_rt(us_to_frames(h.target_us, fr), fr), duration=_rt(1, fr),
                          value=f"HIT {h.kind}")
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _parse_rt(s: str) -> Fraction:
    if not s.endswith("s"):
        raise ValueError(f"bad rational time {s!r}")
    return Fraction(s[:-1])


def validate_fcpxml(text: str) -> dict:
    """Structural check (no DTD offline): root/version, resources, ref resolution, all times are whole frames, clip inside the sequence."""
    root = ET.fromstring(text.split("<!DOCTYPE fcpxml>", 1)[-1])
    errs: list[str] = []
    if root.tag != "fcpxml" or root.get("version") != "1.9":
        errs.append("root must be fcpxml version 1.9")
    fmt = root.find("./resources/format")
    ids = {e.get("id") for e in root.findall("./resources/*")}
    if fmt is None:
        errs.append("missing format")
        return {"ok": False, "errors": errs}
    fd = _parse_rt(fmt.get("frameDuration"))
    seq = root.find("./library/event/project/sequence")
    if seq is None or seq.find("spine") is None:
        errs.append("missing sequence/spine")
        return {"ok": False, "errors": errs}
    if seq.get("format") not in ids:
        errs.append("sequence format ref unresolved")
    total = _parse_rt(seq.get("duration"))
    n_clips = n_markers = 0
    for el in seq.iter():
        for attr in ("offset", "start", "duration"):
            if el.get(attr) is not None:
                v = _parse_rt(el.get(attr))
                if (v / fd).denominator != 1:
                    errs.append(f"{el.tag}@{attr}={el.get(attr)} is not a whole number of frames")
        if el.tag == "asset-clip":
            n_clips += 1
            if el.get("ref") not in ids:
                errs.append("asset-clip ref unresolved")
            if _parse_rt(el.get("offset")) + _parse_rt(el.get("duration")) > total:
                errs.append("asset-clip extends past the sequence")
        if el.tag == "marker":
            n_markers += 1
    return {"ok": not errs, "errors": errs, "clips": n_clips, "markers": n_markers, "frame_duration": str(fd)}


def export_fcpxml(cs: CueSheet, out_dir, name: str = "cuesheet.fcpxml", *, fps=None, hooks: Optional[Hooks] = None, **kw) -> dict:
    _begin(hooks, "export.fcpxml")
    dst = safe_out_path(out_dir, name)
    text = cuesheet_to_fcpxml(cs, fps=fps, **kw)
    check = validate_fcpxml(text)
    if not check["ok"]:
        raise MediaError("TOOL_FAILED", "generated FCPXML failed the structure check", "; ".join(check["errors"])[:200])
    _write_text(dst, text)
    _done(hooks, "export.fcpxml", clips=check["clips"])
    return {"path": str(dst), "format": "fcpxml-1.9", "structure_check": check, "verified_in_nle": False,
            "status": "unverified in an NLE"}


# ----------------------------------------------------------------------------- OTIO

def cuesheet_to_otio(cs: CueSheet, *, fps=None, title: str = "L23 score", media_name: str = MASTER_NAME):
    import opentimelineio as otio
    fr = _fps(cs, fps)
    rate = float(fr)
    R = lambda frames: otio.opentime.RationalTime(frames, rate)
    TR = lambda a, d: otio.opentime.TimeRange(R(a), R(d))
    total = us_to_frames(cs.duration_us or max((c.end_us for c in cs.cues), default=0), fr)
    tl = otio.schema.Timeline(name=_line(title, 60))
    tl.metadata["l23"] = {"software": SOFTWARE, "ai_generated_music": True, "video_id": cs.video_id, "fps": f"{fr.numerator}/{fr.denominator}"}
    tracks: dict[int, tuple[otio.schema.Track, int]] = {}
    for ln, c in _lanes(cs.cues):
        tr, pos = tracks.get(ln) or (otio.schema.Track(name=f"Music {ln + 1}", kind=otio.schema.TrackKind.Audio), 0)
        s, e = us_to_frames(c.start_us, fr), us_to_frames(c.end_us, fr)
        if s > pos:
            tr.append(otio.schema.Gap(source_range=TR(0, s - pos)))
        ref = otio.schema.ExternalReference(target_url=media_name, available_range=TR(0, total))
        clip = otio.schema.Clip(name=_line(c.title or f"cue {c.idx}", 60), media_reference=ref, source_range=TR(s, e - s))
        clip.metadata["l23"] = {"cue_id": c.id, "role": c.role}
        for h in sorted((h for h in cs.hit_points if h.cue_id == c.id), key=lambda h: h.target_us):
            m = otio.schema.Marker(name=f"HIT {h.kind}", marked_range=TR(us_to_frames(h.target_us, fr), 1),
                                   color=otio.schema.MarkerColor.RED)
            m.metadata["l23"] = {"hit_id": h.id, "weight": h.weight, "tolerance_ms": h.tolerance_ms}
            clip.markers.append(m)
        tr.append(clip)
        tracks[ln] = (tr, e)
    for ln in sorted(tracks):
        tl.tracks.append(tracks[ln][0])
    return tl


def export_otio(cs: CueSheet, out_dir, name: str = "cuesheet.otio", *, fps=None, hooks: Optional[Hooks] = None, **kw) -> dict:
    import opentimelineio as otio
    _begin(hooks, "export.otio")
    dst = safe_out_path(out_dir, name)
    if dst.suffix.lower() != ".otio":
        raise MediaError("BAD_ARGUMENT", "file name must end with .otio")
    tl = cuesheet_to_otio(cs, fps=fps, **kw)
    tmp = dst.with_name(dst.name + ".part.otio")
    try:
        otio.adapters.write_to_file(tl, str(tmp))
        back = otio.adapters.read_from_file(str(tmp))
        equal = back.to_json_string() == tl.to_json_string()
        if not equal:
            raise MediaError("TOOL_FAILED", "OTIO round-trip did not reproduce the timeline")
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    _done(hooks, "export.otio", tracks=len(tl.tracks))
    return {"path": str(dst), "format": "otio", "round_trip_equal": equal, "verified_in_nle": False,
            "status": "unverified in an NLE"}
