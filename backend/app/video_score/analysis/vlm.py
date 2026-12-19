"""Host side of the scene VLM: build the request, run the worker as a subprocess, sanitise the output.

VLM text is untrusted: it is validated against a strict schema, cleaned of control chars/URLs/paths/instruction-like
text, and is never passed to a shell or used as a file path. The worker is spawned with an argument array.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional

from app.l23.errors import ErrorCode, L23Error

MOOD_VOCAB = ("calm", "tense", "dark", "warm", "joyful", "sad", "mysterious", "epic", "romantic", "eerie",
              "energetic", "melancholic", "hopeful", "aggressive")
SHOT_VOCAB = ("wide", "medium", "close_up", "extreme_close_up", "aerial", "establishing", "over_shoulder",
              "tracking", "static", "other")
MAX_SUMMARY = 200
MAX_MOODS = 4
SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_PYTHON = ROOT / "source" / "external" / "ACE-Step-1.5" / ".venv" / "Scripts" / "python.exe"
WORKER = Path(__file__).with_name("vlm_worker.py")

# ---- sanitising -------------------------------------------------------------------------------------------------
_URL = re.compile(r"(?i)\b(?:[a-z][a-z0-9+.\-]*://|www\.)\S*")
_PATH = re.compile(r"(?:[A-Za-z]:[\\/]\S*|\\\\\S+|(?:\.{1,2}|~)?[\\/][\w.\-~]+(?:[\\/][\w.\-~]*)+|\S*[\\]\S*)")
_INSTR = re.compile(
    r"(?i)(ignore|disregard|forget|override)\b.{0,30}\b(instruction|prompt|rule|previous|above)|"
    r"\b(system|assistant|developer|user)\s*:|\bsystem prompt\b|\byou (must|should|are now|will)\b|"
    r"\b(execute|run (the )?(command|script)|powershell|cmd\.exe|bash|rm -rf|curl|wget|sudo)\b|"
    r"<\|.*?\|>|\bact as\b|\bjailbreak\b")
_BAD_CHARS = re.compile(r"[<>`{}$|;&\\^]")


_DRIVE = re.compile(r"[A-Za-z]:[\\/]")


def sanitize_text_flagged(text: Any, limit: int = MAX_SUMMARY) -> tuple[str, bool]:
    """(clean text, flagged). ``flagged`` means the model text contained a URL, a drive path or instruction-like
    sentences, i.e. the frame probably carried text aimed at the model; the caller must not trust that scene's labels."""
    if not isinstance(text, str):
        return "", False
    t = unicodedata.normalize("NFKC", text)
    t = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in t)
    flagged = bool(_URL.search(t) or _DRIVE.search(t))
    t = _URL.sub(" ", t)
    t = _PATH.sub(" ", t)
    sentences = re.split(r"(?<=[.!?])\s+", t)
    kept = [s for s in sentences if not _INSTR.search(s)]
    flagged = flagged or len(kept) != len(sentences)
    t = " ".join(kept)
    t = _BAD_CHARS.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit].rstrip(), flagged


def sanitize_text(text: Any, limit: int = MAX_SUMMARY) -> str:
    return sanitize_text_flagged(text, limit)[0]


def _num01(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return None
    try:
        f = float(v)
    except ValueError:
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return round(min(1.0, max(0.0, f)), 3)


def validate_scene(scene_id: str, obj: Any, source: str = "qwen3-vl") -> dict:
    """Return a clean scene dict or raise ValueError. Unknown mood tags are dropped, never passed on."""
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    moods_in = obj.get("mood", obj.get("mood_tags", []))
    if isinstance(moods_in, str):
        moods_in = re.split(r"[,\s]+", moods_in)
    if not isinstance(moods_in, list):
        raise ValueError("mood is not a list")
    moods: list[str] = []
    for m in moods_in:
        if isinstance(m, str):
            mm = m.strip().lower().replace(" ", "_")
            if mm in MOOD_VOCAB and mm not in moods:
                moods.append(mm)
    energy, tension = _num01(obj.get("energy")), _num01(obj.get("tension"))
    if energy is None or tension is None:
        raise ValueError("energy/tension missing or not numeric")
    shot = obj.get("shot_type")
    shot = shot.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(shot, str) else ""
    if shot not in SHOT_VOCAB:
        shot = "other"
    hp = obj.get("has_people")
    if isinstance(hp, str) and hp.strip().lower() in ("true", "false"):
        hp = hp.strip().lower() == "true"
    if not isinstance(hp, bool):
        raise ValueError("has_people is not a bool")
    summary, flagged = sanitize_text_flagged(obj.get("summary", ""))
    return {"scene_id": scene_id, "summary": summary, "mood": moods[:MAX_MOODS],
            "energy": energy, "tension": tension, "shot_type": shot, "has_people": hp, "source": source,
            "injection_flagged": flagged}


def parse_model_json(text: Any) -> dict:
    """Repair/parse model text into an object: strip fences/prose, take the first balanced object, drop trailing commas."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str) or len(text) > 100_000:
        raise ValueError("no text")
    s = re.sub(r"```(?:json)?", " ", text)
    dec = json.JSONDecoder()
    i = s.find("{")
    while i != -1:
        for cand in (s[i:], re.sub(r",\s*([}\]])", r"\1", s[i:])):
            try:
                obj, _ = dec.raw_decode(cand)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
        i = s.find("{", i + 1)
    raise ValueError("no JSON object found")


# ---- request + process ------------------------------------------------------------------------------------------
def build_request(scenes: list[dict], model_dir: Optional[str] = None, max_frames: int = 4,
                  max_new_tokens: int = 200) -> dict:
    """scenes: [{"scene_id": str, "frames": [image paths]}]; picks up to max_frames evenly spaced frames each."""
    out = []
    for sc in scenes:
        sid = str(sc.get("scene_id", ""))
        if not SCENE_ID_RE.match(sid):
            raise L23Error(ErrorCode.INVALID_INPUT, "invalid scene_id")
        fr = [str(p) for p in sc.get("frames", [])]
        if not fr:
            raise L23Error(ErrorCode.INVALID_INPUT, "scene has no frames")
        if len(fr) > max_frames:
            fr = [fr[round(k * (len(fr) - 1) / (max_frames - 1))] for k in range(max_frames)] if max_frames > 1 else fr[:1]
        out.append({"scene_id": sid, "images": fr})
    return {"model_dir": str(model_dir) if model_dir else "", "scenes": out, "max_new_tokens": max_new_tokens}


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None and sys.platform != "win32":
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass


def run_worker(request: dict, *, stub: bool, python_exe: Optional[Path | str] = None, timeout: float = 600.0,
               cancel: Optional[threading.Event] = None, extra_args: tuple[str, ...] = ()) -> dict:
    py = str(python_exe or (sys.executable if stub else DEFAULT_PYTHON))
    cmd = [py, "-I", str(WORKER)] + (["--stub"] if stub else []) + list(extra_args)
    with tempfile.TemporaryDirectory(prefix="vlm_") as td:
        fin, fout, ferr = (Path(td) / n for n in ("in.json", "out.json", "err.txt"))
        fin.write_text(json.dumps(request), encoding="utf-8")
        kw: dict = {}
        if sys.platform == "win32":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        with open(fin, "rb") as si, open(fout, "wb") as so, open(ferr, "wb") as se:
            proc = subprocess.Popen(cmd, stdin=si, stdout=so, stderr=se, shell=False, **kw)
            deadline = time.monotonic() + timeout
            try:
                while proc.poll() is None:
                    if cancel is not None and cancel.is_set():
                        kill_tree(proc)
                        raise L23Error(ErrorCode.CANCELED, "VLM analysis canceled")
                    if time.monotonic() > deadline:
                        kill_tree(proc)
                        raise L23Error(ErrorCode.ENGINE_TIMEOUT, "VLM worker timed out")
                    time.sleep(0.05)
            except BaseException:
                if proc.poll() is None:
                    kill_tree(proc)
                raise
        if proc.returncode != 0:
            raise L23Error(ErrorCode.ENGINE_CRASH, f"VLM worker exited with code {proc.returncode}")
        try:
            raw = fout.read_bytes()[:20_000_000].decode("utf-8", "replace")
            res = json.loads(raw)
            if not isinstance(res, dict) or not isinstance(res.get("results"), list):
                raise ValueError
        except ValueError:
            raise L23Error(ErrorCode.ANALYSIS_FAILED, "VLM worker returned invalid output") from None
        return res


def analyze_scenes(scenes: list[dict], *, model_dir: Optional[Path | str] = None, stub: bool = False,
                   python_exe: Optional[Path | str] = None, timeout: float = 600.0,
                   cancel: Optional[threading.Event] = None, gate: Any = None, max_frames: int = 4,
                   extra_args: tuple[str, ...] = ()) -> dict:
    """Run the VLM for all scenes. Returns {"stub", "source", "scenes": [clean], "rejected": [scene_id,...], ...}.

    A real (non-stub) run needs the GPU gate (one heavy job at a time) and a local model directory; the worker
    process exits afterwards so VRAM is freed. The stub never touches the GPU or the gate.
    """
    if not stub and not (model_dir and Path(model_dir).is_dir()):
        raise L23Error(ErrorCode.MODEL_MISSING, "VLM model directory not found")
    req = build_request(scenes, str(model_dir) if model_dir else None, max_frames=max_frames)
    wanted = {s["scene_id"] for s in req["scenes"]}
    t0 = time.time()
    if stub or gate is None:
        if not stub:
            from app.video_score.gpu import GpuGate
            gate = GpuGate()
    if stub:
        res = run_worker(req, stub=True, python_exe=python_exe, timeout=timeout, cancel=cancel, extra_args=extra_args)
    else:
        with gate.hold("vid_vlm"):
            res = run_worker(req, stub=False, python_exe=python_exe, timeout=timeout, cancel=cancel,
                             extra_args=extra_args)
    is_stub = bool(res.get("stub")) if stub else False  # a real run can never be flagged stub by worker text
    if stub and not res.get("stub"):
        raise L23Error(ErrorCode.ANALYSIS_FAILED, "stub run returned a non-stub result")
    source = "stub" if is_stub else "qwen3-vl"
    clean, rejected, seen = [], [], set()
    for item in res["results"]:
        sid = item.get("scene_id") if isinstance(item, dict) else None
        if not isinstance(sid, str) or sid not in wanted or sid in seen:
            continue
        seen.add(sid)
        try:
            d = validate_scene(sid, parse_model_json(item.get("output")), source)
            d["stub"] = is_stub
            clean.append(d)
        except ValueError:
            rejected.append(sid)
    rejected += sorted(wanted - seen - set(rejected))
    vram = res.get("vram_peak_mb")
    return {"stub": is_stub, "source": source, "scenes": clean, "rejected": rejected,
            "elapsed_s": round(time.time() - t0, 3), "load_s": res.get("load_s"),
            "vram_peak_mb": vram if isinstance(vram, int) else None}


# ---- weights presence (no download, no hashing: sizes pinned to the desktop manifest revision) ------------------
EXPECTED_WEIGHT_FILES = {
    "chat_template.json": 5502, "config.json": 1505, "generation_config.json": 269, "merges.txt": 1671839,
    "model-00001-of-00002.safetensors": 4967229296, "model-00002-of-00002.safetensors": 3908490048,
    "model.safetensors.index.json": 64742, "preprocessor_config.json": 390, "tokenizer.json": 7032403,
    "tokenizer_config.json": 10868, "video_preprocessor_config.json": 385, "vocab.json": 2776833,
}


def default_model_dir() -> Optional[str]:
    """VS_VLM_MODEL_DIR, else the app's own optional-part folder (Models page part "vlm-qwen3vl-4b") when it is whole."""
    env = os.environ.get("VS_VLM_MODEL_DIR")
    if env:
        return env
    try:
        from app.config import VLM_MODEL_DIR
        return str(VLM_MODEL_DIR) if weights_status(VLM_MODEL_DIR)["complete"] else None
    except Exception:  # noqa: BLE001 - config not importable in a stripped worker: no default
        return None


def weights_status(model_dir: Optional[Path | str]) -> dict:
    """Presence/size check of the pinned Qwen3-VL-4B-Instruct files. Never discloses paths, never touches the network.

    ``complete`` means every pinned file exists with the pinned size (sha256 is verified by the installer part, not here).
    """
    out = {"model": "Qwen/Qwen3-VL-4B-Instruct", "configured": bool(model_dir), "present": False, "complete": False,
           "missing": [], "wrong_size": [], "bytes_present": 0, "bytes_expected": sum(EXPECTED_WEIGHT_FILES.values())}
    if not model_dir:
        return out
    d = Path(model_dir)
    out["present"] = d.is_dir()
    for name, size in EXPECTED_WEIGHT_FILES.items():
        try:
            n = (d / name).stat().st_size
        except OSError:
            out["missing"].append(name)
            continue
        out["bytes_present"] += n
        if n != size:
            out["wrong_size"].append(name)
    out["complete"] = out["present"] and not out["missing"] and not out["wrong_size"]
    return out
