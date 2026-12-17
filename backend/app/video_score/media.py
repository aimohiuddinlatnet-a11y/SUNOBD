"""FFmpeg / ffprobe wrappers for the Cinematic Score Studio (WP-02).

Safety rules enforced here:
  * subprocess is only ever used with an argument list, never with a shell;
  * every call has a timeout and a cap on captured output;
  * user paths are resolved to absolute paths, checked against the approved roots,
    and passed after ``-protocol_whitelist file`` so ffmpeg never interprets them as URLs;
  * user text must go through ``escape_filter_value`` / ``require_int`` before it can be
    part of a filter string (this module itself only builds filters from validated numbers);
  * output files are written to ``<name>.part`` and renamed on success, with a size cap (``-fs``).
"""
from __future__ import annotations

import functools
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from app.l23.errors import ErrorCode, L23Error

# ----------------------------------------------------------------------------- errors


class MediaError(L23Error):
    """Typed media failure. The API code is always INVALID_INPUT; ``reason`` is the precise cause.

    reasons: PATH_DENIED, NOT_FOUND, EMPTY, NOT_MEDIA, CORRUPT, NO_STREAMS, NO_VIDEO, NO_AUDIO,
    TOO_LARGE, TOO_LONG, TOO_BIG_FRAME, TIMEOUT, FFMPEG_MISSING, TOOL_FAILED, OUTPUT_TOO_LARGE, BAD_ARGUMENT
    """

    def __init__(self, reason: str, message: str, hint: Optional[str] = None):
        self.reason = reason
        super().__init__(ErrorCode.INVALID_INPUT, message, hint)


# ----------------------------------------------------------------------------- path safety

_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]+:")  # 2+ letter scheme ("concat:", "http:"); a drive letter is 1 char
_roots_override: Optional[list[Path]] = None


def set_approved_roots(roots: Optional[Iterable[os.PathLike | str]]) -> None:
    """Set the approved media roots for this process (None = fall back to env VS_MEDIA_ROOTS)."""
    global _roots_override
    _roots_override = None if roots is None else [Path(r).resolve() for r in roots]


def approved_roots() -> list[Path]:
    if _roots_override is not None:
        return list(_roots_override)
    env = os.environ.get("VS_MEDIA_ROOTS", "")
    return [Path(p).resolve() for p in env.split(os.pathsep) if p.strip()]


def confine(path: os.PathLike | str, *, roots: Optional[Sequence[os.PathLike | str]] = None) -> Path:
    """Resolve ``path`` to an absolute path and require it to sit inside an approved root.

    If no roots are configured (neither argument, set_approved_roots nor VS_MEDIA_ROOTS) only the
    syntactic checks apply; the router (WP-08) is expected to configure roots.
    """
    s = os.fspath(path)
    if not s or "\x00" in s or "\n" in s or "\r" in s:
        raise MediaError("PATH_DENIED", "invalid path")
    if "://" in s or _SCHEME_RE.match(s):
        raise MediaError("PATH_DENIED", "URLs and protocol prefixes are not accepted as media paths")
    p = Path(s).resolve()
    rs = [Path(r).resolve() for r in roots] if roots is not None else approved_roots()
    if rs and not any(p == r or r in p.parents for r in rs):
        raise MediaError("PATH_DENIED", "path is outside the approved media folders")
    return p


# ----------------------------------------------------------------------------- filter-string safety

def escape_filter_value(text: str) -> str:
    """Escape user text for use as a filter option VALUE (two-level ffmpeg escaping)."""
    s = str(text).replace("\x00", "").replace("\r", " ").replace("\n", " ")
    s = s.replace("\\", "\\\\").replace("'", "\\'")
    for ch in (":", ",", ";", "[", "]", "=", "%"):
        s = s.replace(ch, "\\" + ch)
    return s


def require_int(name: str, value, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or not lo <= int(value) <= hi:
        raise MediaError("BAD_ARGUMENT", f"{name} must be an integer in [{lo}, {hi}]")
    return int(value)


# ----------------------------------------------------------------------------- running tools

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class RunResult:
    returncode: int
    stdout: bytes
    stderr: str
    truncated: bool = False


def run_tool(args: Sequence[str], *, timeout: float = 60.0, max_stdout: int = 8 * 1024 * 1024,
             max_stderr: int = 64 * 1024) -> RunResult:
    """Run an executable with an argument list (never a shell). Output is capped, the process is killed on timeout."""
    argv = [str(a) for a in args]
    if not argv or any("\x00" in a for a in argv):
        raise MediaError("BAD_ARGUMENT", "invalid argument vector")
    try:
        proc = subprocess.Popen(argv, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, cwd=tempfile.gettempdir(), creationflags=_NOWIN,
                                env={**os.environ, "AV_LOG_FORCE_NOCOLOR": "1"})
    except OSError as exc:
        raise MediaError("FFMPEG_MISSING", f"cannot start media tool: {type(exc).__name__}") from None
    bufs: dict[str, bytearray] = {"o": bytearray(), "e": bytearray()}
    over = {"o": False, "e": False}

    def pump(stream, key, cap):
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    return
                room = cap - len(bufs[key])
                if room > 0:
                    bufs[key] += chunk[:room]
                if len(chunk) > max(room, 0):
                    over[key] = True  # keep draining so the child never blocks
        except (OSError, ValueError):
            return

    ts = [threading.Thread(target=pump, args=(proc.stdout, "o", max_stdout), daemon=True),
          threading.Thread(target=pump, args=(proc.stderr, "e", max_stderr), daemon=True)]
    for t in ts:
        t.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise MediaError("TIMEOUT", f"media tool timed out after {timeout:g}s") from None
    finally:
        for t in ts:
            t.join(5)
    return RunResult(proc.returncode, bytes(bufs["o"]), bufs["e"].decode("utf-8", "replace"), over["o"] or over["e"])


# ----------------------------------------------------------------------------- locating ffmpeg

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_LGPL_DIR = _PROJECT_ROOT / "qa" / "evidence" / "5090" / "ffmpeg_lgpl_probe"
_EXE = ".exe" if os.name == "nt" else ""

WANTED_ENCODERS = ("libmp3lame", "flac", "aac", "pcm_f32le", "pcm_s16le", "mpeg4", "libopenh264", "ffv1", "mjpeg")
WANTED_FILTERS = ("atempo", "loudnorm", "sidechaincompress", "xfade", "scale", "aresample", "testsrc2", "gradients",
                  "aevalsrc", "volume", "acrossfade")


@dataclass(frozen=True)
class FFmpegInfo:
    ffmpeg: str
    ffprobe: str
    source: str            # "env" | "lgpl" | "path"
    version: str
    license: str           # "lgpl" | "gpl" | "unknown"
    encoders: frozenset = field(default_factory=frozenset)
    filters: frozenset = field(default_factory=frozenset)

    def has_encoder(self, name: str) -> bool:
        return name in self.encoders

    def has_filter(self, name: str) -> bool:
        return name in self.filters

    def capabilities(self) -> dict:
        return {"source": self.source, "version": self.version, "license": self.license, "ffmpeg": self.ffmpeg,
                "encoders": {n: n in self.encoders for n in WANTED_ENCODERS},
                "filters": {n: n in self.filters for n in WANTED_FILTERS}}


def _pair(d: Path) -> Optional[tuple[str, str]]:
    f, p = d / ("ffmpeg" + _EXE), d / ("ffprobe" + _EXE)
    return (str(f), str(p)) if f.is_file() and p.is_file() else None


def _candidates() -> list[tuple[str, tuple[str, str]]]:
    out: list[tuple[str, tuple[str, str]]] = []
    env = os.environ.get("FFMPEG_BIN_DIR", "").strip()
    if env:
        pr = _pair(Path(env))
        if pr:
            out.append(("env", pr))
    if _LGPL_DIR.is_dir():
        for d in sorted(_LGPL_DIR.glob("x/*/bin")):
            pr = _pair(d)
            if pr:
                out.append(("lgpl", pr))
                break
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d.strip():
            pr = _pair(Path(d))
            if pr:
                out.append(("path", pr))
                break
    return out


def _parse_names(text: str, filters: bool) -> frozenset:
    names = set()
    for line in text.splitlines():
        t = line.split()
        if len(t) < 3 or not line.startswith(" ") or len(t[0]) > 7 or not re.fullmatch(r"[A-Za-z.]+", t[0]):
            continue
        if filters and "->" not in t[2]:
            continue
        names.add(t[1])
    return frozenset(names)


@functools.lru_cache(maxsize=8)
def _locate(env_dir: str, path_env: str) -> FFmpegInfo:  # keyed on env so tests can change it
    cands = _candidates()
    if not cands:
        raise MediaError("FFMPEG_MISSING", "ffmpeg/ffprobe not found",
                         "Set FFMPEG_BIN_DIR, install the LGPL build, or put ffmpeg on PATH.")
    source, (ff, fp) = cands[0]
    ver = run_tool([ff, "-hide_banner", "-version"], timeout=20).stdout.decode("utf-8", "replace")
    first = ver.splitlines()[0] if ver else ""
    conf = next((ln for ln in ver.splitlines() if ln.startswith("configuration:")), "")
    lic = "gpl" if "--enable-gpl" in conf else ("lgpl" if conf else "unknown")
    enc = _parse_names(run_tool([ff, "-hide_banner", "-encoders"], timeout=30, max_stdout=2_000_000).stdout.decode("utf-8", "replace"), False)
    flt = _parse_names(run_tool([ff, "-hide_banner", "-filters"], timeout=30, max_stdout=2_000_000).stdout.decode("utf-8", "replace"), True)
    return FFmpegInfo(ff, fp, source, first, lic, enc, flt)


def find_ffmpeg() -> FFmpegInfo:
    """The single place that decides which FFmpeg is used: FFMPEG_BIN_DIR, then the project LGPL build, then PATH.

    The result (including detected encoders/filters) is cached; call ``reset_ffmpeg_cache`` after changing env.
    """
    return _locate(os.environ.get("FFMPEG_BIN_DIR", ""), os.environ.get("PATH", ""))


def reset_ffmpeg_cache() -> None:
    _locate.cache_clear()


# ----------------------------------------------------------------------------- ffprobe / ffmpeg helpers

IN_ARGS = ("-protocol_whitelist", "file")


def ffprobe_json(path: Path, extra: Sequence[str], *, timeout: float = 60.0, max_stdout: int = 8 * 1024 * 1024) -> dict:
    import json
    info = find_ffmpeg()
    r = run_tool([info.ffprobe, "-v", "error", "-of", "json", *IN_ARGS, *extra, "-i", str(path)],
                 timeout=timeout, max_stdout=max_stdout)
    if r.truncated:
        raise MediaError("OUTPUT_TOO_LARGE", "ffprobe output exceeded the size cap")
    if r.returncode != 0:
        raise MediaError("CORRUPT", "file could not be read as media", (r.stderr.strip().splitlines() or [""])[-1][:200])
    try:
        return json.loads(r.stdout.decode("utf-8", "replace") or "{}")
    except ValueError:
        raise MediaError("CORRUPT", "ffprobe returned unreadable output") from None


def run_ffmpeg(args: Sequence[str], *, timeout: float = 600.0) -> RunResult:
    info = find_ffmpeg()
    return run_tool([info.ffmpeg, "-hide_banner", "-nostdin", "-v", "error", *args], timeout=timeout)


def encode_to(dst: Path, build_args, *, fmt: str, max_bytes: int, timeout: float, roots=None) -> Path:
    """Run ffmpeg writing ``dst`` atomically. ``build_args()`` returns the ffmpeg args before the output options."""
    dst = confine(dst, roots=roots)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    try:
        r = run_ffmpeg([*build_args(), "-fs", str(int(max_bytes)), "-f", fmt, "-y", str(tmp)], timeout=timeout)
        if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise MediaError("TOOL_FAILED", "ffmpeg could not produce the output",
                             (r.stderr.strip().splitlines() or [""])[-1][:200])
        if tmp.stat().st_size >= max_bytes:
            raise MediaError("OUTPUT_TOO_LARGE", "output reached the size cap and was discarded")
        os.replace(tmp, dst)
        return dst
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
