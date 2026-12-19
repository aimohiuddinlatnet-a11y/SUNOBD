"""Job dispatch for the Cinematic Score Studio: `vs.*` job types on their OWN single-worker queue (WP-08).

Why not gen_queue.py: that queue is built around engine HTTP calls and library takes. The vs.* jobs are in-process
Python (probe, scene detection, DSP) or one harness subprocess (ACE-Step) and need no dispatch branch there. One worker
thread runs ONE job at a time, so this queue never runs two heavy jobs together; the cross-process / cross-queue GPU
rule is kept by gpu.GpuGate (VLM) and the harness lock file (generation), which raise GPU_BUSY instead of waiting.

Job table `vs_job` (shared SQLite, create-if-not-exists). Idempotency-Key uses the L23 `idempotency_key` table: the
payload hash covers route, type, ids and the request body, so the same key with another body is INVALID_INPUT.

Privacy: audit rows and logs carry ids, job types, error codes and counters only; never a path, prompt, VLM summary,
dialogue text. `scrub()` is the local redaction used for anything this module logs (it adds prompt / vlm_summary /
transcript style keys on top of l23.errors.redact, which is not edited here).
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from .. import db
from ..l23 import store as l23_store
from ..l23.errors import ErrorCode, L23Error, RedactingFilter, redact, redact_text
from . import rights, store

log = logging.getLogger("video_score.jobs")
log.addFilter(RedactingFilter())

JOB_TYPES = ("vs.ingest", "vs.analyze_scenes", "vs.analyze_vlm", "vs.cuesheet", "vs.generate_cue", "vs.sync_render",
             "vs.export", "vs.arrange", "vs.correct_hit")
STATUSES = ("queued", "running", "done", "failed", "cancelled")
_EXTRA_SENSITIVE = ("prompt", "caption", "vlm_summary", "summary", "transcript", "dialogue", "script", "text",
                    "title", "lyrics", "name")


def scrub(value: Any) -> Any:
    """l23 redact() plus the Score Studio keys (prompt, vlm_summary, transcript, ...) removed entirely."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if any(s in str(k).lower() for s in _EXTRA_SENSITIVE):
                out[str(k)] = "[REDACTED]"
            else:
                out[str(k)] = scrub(v)
        return redact(out)
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return redact(value)


# --- configuration ---------------------------------------------------------------------------------------------
class Config:
    """Server-side switches. Tests inject the labelled stub adapter / VLM stub here; production leaves them None."""
    adapter: Any = None                 # GenerationAdapter; None -> generate.HarnessAdapter() (real ACE-Step)
    vlm_stub: bool = False              # True only from tests / an explicit operator setting
    vlm_model_dir: Optional[str] = None
    capabilities_path: Optional[str] = None
    ingest_proxy: bool = True
    max_upload_bytes: int = int(os.environ.get("VS_MAX_UPLOAD_BYTES", str(8 * 1024 ** 3)))


config = Config()


def data_root() -> Path:
    env = os.environ.get("VS_DATA_DIR")
    from .. import storage
    base = Path(env) if env else storage.active_path("video_score_projects", Path(db.DATA_DIR) / "video_score")
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def asset_dir(asset_id: str) -> Path:
    _safe_id(asset_id)
    return data_root() / "assets" / asset_id


def project_dir(project_id: str, sub: str) -> Path:
    _safe_id(project_id)
    return data_root() / sub / project_id


def _safe_id(x: str) -> str:
    if not isinstance(x, str) or len(x) != 32 or any(c not in "0123456789abcdef" for c in x):
        raise L23Error(ErrorCode.INVALID_INPUT, "malformed id")
    return x


def media_roots() -> list[Path]:
    """Approved read roots for media: the app-owned asset dir plus the server-configured VS_MEDIA_ROOTS."""
    from . import media
    return [data_root() / "assets", *media.approved_roots()]


# --- schema ----------------------------------------------------------------------------------------------------
_DDL = [
    """CREATE TABLE IF NOT EXISTS vs_job (
        id TEXT PRIMARY KEY, type TEXT NOT NULL, project_id TEXT, asset_id TEXT,
        status TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', progress REAL NOT NULL DEFAULT 0,
        params_json TEXT NOT NULL DEFAULT '{}', result_json TEXT, error_code TEXT, error_message TEXT,
        created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS vs_artifact (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, asset_id TEXT, job_id TEXT, kind TEXT NOT NULL,
        name TEXT NOT NULL, path TEXT NOT NULL, bytes INTEGER NOT NULL, sha256 TEXT NOT NULL,
        meta_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL)""",
]
_ready_for: Optional[int] = None


def conn():
    """Shared connection with vs_* and vs_job/vs_artifact tables. Call while holding db._lock."""
    global _ready_for
    c = store.conn()
    if _ready_for != id(c):
        with db._lock:
            for stmt in _DDL:
                c.execute(stmt)
            c.commit()
        _ready_for = id(c)
    return c


def _tx():
    conn()
    return store.transaction()


def _job_dict(r, with_params: bool = False) -> dict:
    d = {"id": r["id"], "type": r["type"], "project_id": r["project_id"], "asset_id": r["asset_id"],
         "status": r["status"], "stage": r["stage"], "progress": r["progress"],
         "result": json.loads(r["result_json"]) if r["result_json"] else None,
         "error": ({"code": r["error_code"], "message": r["error_message"]} if r["error_code"] else None),
         "created_at": r["created_at"], "started_at": r["started_at"], "finished_at": r["finished_at"]}
    if with_params:
        d["params"] = json.loads(r["params_json"])
    return d


def get_job(job_id: str, with_params: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_job WHERE id=?", (job_id,)).fetchone()
    return _job_dict(r, with_params) if r else None


def list_jobs(project_id: Optional[str] = None, asset_id: Optional[str] = None, limit: int = 100) -> list[dict]:
    q, a = "SELECT * FROM vs_job", []
    w = []
    if project_id:
        w.append("project_id=?"), a.append(project_id)
    if asset_id:
        w.append("asset_id=?"), a.append(asset_id)
    if w:
        q += " WHERE " + " AND ".join(w)
    q += " ORDER BY created_at DESC, id LIMIT ?"
    with db._lock:
        rows = conn().execute(q, (*a, int(limit))).fetchall()
    return [_job_dict(r) for r in rows]


def _update(job_id: str, **f) -> None:
    sets = ", ".join(f"{k}=?" for k in f)
    with _tx() as c:
        c.execute(f"UPDATE vs_job SET {sets} WHERE id=?", (*f.values(), job_id))


# --- artifacts -------------------------------------------------------------------------------------------------
def add_artifact(project_id: str, asset_id: Optional[str], job_id: Optional[str], kind: str, name: str, path: Path,
                 sha256: str, nbytes: int, meta: Optional[dict] = None) -> dict:
    aid = store.new_id()
    with _tx() as c:
        c.execute("INSERT INTO vs_artifact (id, project_id, asset_id, job_id, kind, name, path, bytes, sha256,"
                  " meta_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (aid, project_id, asset_id, job_id, kind, name, str(path), int(nbytes), sha256,
                   json.dumps(meta or {}, sort_keys=True), store.now_iso()))
    return get_artifact(aid)  # type: ignore[return-value]


def get_artifact(artifact_id: str, include_path: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_artifact WHERE id=?", (artifact_id,)).fetchone()
    if r is None:
        return None
    d = {"id": r["id"], "project_id": r["project_id"], "asset_id": r["asset_id"], "job_id": r["job_id"],
         "kind": r["kind"], "name": r["name"], "bytes": r["bytes"], "sha256": r["sha256"],
         "meta": json.loads(r["meta_json"]), "created_at": r["created_at"]}
    if include_path:
        d["path"] = store.relocate_path(r["path"])
    return d


def latest_artifact(project_id: str, kind: str) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT id FROM vs_artifact WHERE project_id=? AND kind=? ORDER BY created_at DESC, rowid"
                           " DESC LIMIT 1", (project_id, kind)).fetchone()
    return get_artifact(r["id"], include_path=True) if r else None


# --- queue -----------------------------------------------------------------------------------------------------
_Handler = Callable[["JobCtx"], dict]
_handlers: dict[str, _Handler] = {}
_q: "queue.Queue[str]" = queue.Queue()
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
_submit_lock = threading.Lock()
_cancel: dict[str, threading.Event] = {}
_stop = threading.Event()
_stats = {"running": 0, "peak": 0}


def handler(jtype: str):
    def deco(fn: _Handler) -> _Handler:
        _handlers[jtype] = fn
        return fn
    return deco


class JobCtx:
    def __init__(self, job: dict, cancel: threading.Event):
        self.job, self.cancel = job, cancel
        self.id, self.type = job["id"], job["type"]
        self.project_id, self.asset_id = job["project_id"], job["asset_id"]
        self.params: dict = job.get("params") or {}

    def stage(self, name: str, progress: Optional[float] = None) -> None:
        if self.cancel.is_set():
            raise L23Error(ErrorCode.CANCELED, "job was cancelled")
        f: dict[str, Any] = {"stage": name}
        if progress is not None:
            f["progress"] = float(progress)
        _update(self.id, **f)


def _audit(action: str, job: dict, **extra) -> None:
    with _tx() as c:
        store.audit(c, "jobs", action, job["id"], {"job_id": job["id"], "type": job["type"],
                                                    "project_id": job["project_id"], "asset_id": job["asset_id"],
                                                    **extra})


def concurrency_stats() -> dict:
    return dict(_stats)


def _ensure_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is not None and _worker.is_alive():
            return
        _stop.clear()
        recover()
        _worker = threading.Thread(target=_run_loop, name="vs-job-worker", daemon=True)
        _worker.start()


def recover() -> None:
    """After a restart: running -> failed (interrupted, no silent re-run of GPU work); queued -> requeued."""
    with db._lock:
        rows = conn().execute("SELECT id, status FROM vs_job WHERE status IN ('running','queued')").fetchall()
    for r in rows:
        if r["status"] == "running":
            _update(r["id"], status="failed", error_code=ErrorCode.ENGINE_CRASH.value,
                    error_message="interrupted by a restart", finished_at=store.now_iso())
        else:
            _q.put(r["id"])


def shutdown(timeout: float = 5.0) -> None:
    """Stop the worker (tests, app shutdown). Queued jobs stay queued in the DB."""
    global _worker
    _stop.set()
    _q.put("")  # wake
    w = _worker
    if w is not None:
        w.join(timeout)
    _worker = None
    while not _q.empty():
        try:
            _q.get_nowait()
        except queue.Empty:
            break


def _run_loop() -> None:
    while not _stop.is_set():
        try:
            jid = _q.get(timeout=0.5)
        except queue.Empty:
            continue
        if not jid:
            continue
        try:
            _run_one(jid)
        except Exception:  # noqa: BLE001 - the worker must survive anything
            log.error("job worker error for %s", jid)


def _map_error(job_type: str, exc: BaseException) -> tuple[str, str]:
    from .media import MediaError
    if isinstance(exc, MediaError):
        if exc.reason in ("NOT_MEDIA", "CORRUPT", "NO_STREAMS", "NO_VIDEO", "EMPTY", "NO_AUDIO"):
            return ErrorCode.UNSUPPORTED_MEDIA.value, exc.message
        if job_type in ("vs.ingest", "vs.analyze_scenes", "vs.analyze_vlm"):
            return ErrorCode.ANALYSIS_FAILED.value, exc.message
        return exc.code.value, exc.message
    if isinstance(exc, L23Error):
        return exc.code.value, exc.message
    # never put the raw exception text in a response: it may hold a path
    return (ErrorCode.ANALYSIS_FAILED.value if job_type.startswith("vs.analyze") or job_type == "vs.ingest"
            else ErrorCode.ENGINE_CRASH.value), f"internal error ({exc.__class__.__name__})"


def _stretch_scope(project_id: Optional[str]):
    """Ambient Precision 8 % opt-in for the duration of a job (project setting `precision_extended_stretch`)."""
    from . import scoring_config as sc
    flag = False
    if project_id:
        p = store.get_project(project_id)
        if p is not None:
            flag = sc.extended_requested(p["mode"], p["settings"])
    return sc.extended_stretch(flag)


def _run_one(jid: str) -> None:
    job = get_job(jid, with_params=True)
    if job is None or job["status"] != "queued":
        return
    ev = _cancel.setdefault(jid, threading.Event())
    if ev.is_set():
        _update(jid, status="cancelled", finished_at=store.now_iso())
        return
    _update(jid, status="running", started_at=store.now_iso())
    _stats["running"] += 1
    _stats["peak"] = max(_stats["peak"], _stats["running"])
    _audit("vs.job.start", job)
    try:
        fn = _handlers.get(job["type"])
        if fn is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown job type")
        with _stretch_scope(job.get("project_id")):
            result = fn(JobCtx(job, ev)) or {}
        if ev.is_set():
            raise L23Error(ErrorCode.CANCELED, "job was cancelled")
        _update(jid, status="done", progress=1.0, stage="done", result_json=json.dumps(result),
                finished_at=store.now_iso())
        _audit("vs.job.done", job)
    except BaseException as exc:  # noqa: BLE001
        code, msg = _map_error(job["type"], exc)
        status = "cancelled" if code == ErrorCode.CANCELED.value else "failed"
        _update(jid, status=status, error_code=code, error_message=redact_text(msg), finished_at=store.now_iso())
        _audit("vs.job.cancelled" if status == "cancelled" else "vs.job.failed", job, error_code=code)
        log.info("job %s %s: %s", jid, status, code)
    finally:
        _stats["running"] -= 1
        _cancel.pop(jid, None)


def cancel(job_id: str) -> dict:
    job = get_job(job_id)
    if job is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown job id", status=404)
    if job["status"] == "queued":
        _update(job_id, status="cancelled", error_code=ErrorCode.CANCELED.value, error_message="cancelled",
                finished_at=store.now_iso())
        _audit("vs.job.cancelled", job, error_code=ErrorCode.CANCELED.value)
    elif job["status"] == "running":
        _cancel.setdefault(job_id, threading.Event()).set()
    return get_job(job_id)  # type: ignore[return-value]


def wait(job_id: str, timeout: float = 60.0) -> dict:
    """Block until the job is finished (tests / sync callers)."""
    end = time.time() + timeout
    while time.time() < end:
        j = get_job(job_id)
        if j and j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(0.02)
    raise TimeoutError(f"job {job_id} did not finish in {timeout}s")


# --- creation with idempotency ---------------------------------------------------------------------------------
def create_jobs(specs: list[tuple[str, dict]], *, project_id: Optional[str] = None, asset_id: Optional[str] = None,
                key: Optional[str] = None, route: str = "", extra_record: Optional[dict] = None,
                payload_extra: Optional[dict] = None) -> tuple[list[dict], dict, bool]:
    """Create queued jobs for `specs` [(type, params)]. Returns (jobs, extra, replayed).

    With an Idempotency-Key: same key + same payload returns the ORIGINAL jobs (replayed=True) and creates nothing;
    same key + other payload raises INVALID_INPUT. Payload = route, ids, specs and `payload_extra`."""
    for t, _ in specs:
        if t not in JOB_TYPES:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown job type")
    payload = {"route": route, "project_id": project_id, "asset_id": asset_id, "specs": specs,
               **(payload_extra or {})}
    with _submit_lock:
        if key is not None:
            rec = l23_store.check_idempotency(key, payload)
            if rec["status"] == "replay":
                if not rec["job_id"]:
                    raise L23Error(ErrorCode.INVALID_INPUT, "a request with this idempotency key is still being created")
                data = json.loads(rec["job_id"])
                return [get_job(j) for j in data["job_ids"]], data.get("extra", {}), True  # type: ignore[misc]
        ids = []
        with _tx() as c:
            for t, params in specs:
                jid = store.new_id()
                c.execute("INSERT INTO vs_job (id, type, project_id, asset_id, status, params_json, created_at)"
                          " VALUES (?,?,?,?, 'queued', ?, ?)",
                          (jid, t, project_id, asset_id, json.dumps(params, sort_keys=True), store.now_iso()))
                store.audit(c, "api", "vs.job.create", jid, {"job_id": jid, "type": t, "project_id": project_id,
                                                              "asset_id": asset_id})
                ids.append(jid)
        if key is not None:
            l23_store.record_idempotency(key, payload, json.dumps({"job_ids": ids, "extra": extra_record or {}}))
    _ensure_worker()
    for jid in ids:
        _q.put(jid)
    return [get_job(j) for j in ids], extra_record or {}, False  # type: ignore[misc]


def check_key(key: Optional[str], payload: dict) -> Optional[tuple[list[dict], dict]]:
    """Pre-check used by upload (the payload is known only after streaming)."""
    if key is None:
        return None
    rec = l23_store.check_idempotency(key, payload)
    if rec["status"] == "replay" and rec["job_id"]:
        data = json.loads(rec["job_id"])
        return [get_job(j) for j in data["job_ids"]], data.get("extra", {})  # type: ignore[misc]
    return None


# --- handlers --------------------------------------------------------------------------------------------------
def _asset_path(asset_id: str) -> Path:
    a = store.get_video_asset(asset_id, include_path=True)
    if a is None or a["status"] == "deleted":
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id")
    return Path(a["path"])


def scene_thumbs(asset_id: str) -> dict[str, str]:
    """scene id -> thumbnail path (server side only; store.list_scenes strips paths)."""
    with db._lock:
        rows = conn().execute("SELECT data_json FROM vs_scene_segment WHERE video_id=?", (asset_id,)).fetchall()
    out = {}
    for r in rows:
        d = json.loads(r["data_json"])
        if d.get("thumb_path"):
            out[d["id"]] = d["thumb_path"]
    return out


def _analysis_file(asset_id: str) -> Path:
    return asset_dir(asset_id) / "analysis.json"


def load_analysis(asset_id: str) -> dict:
    p = _analysis_file(asset_id)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_analysis(asset_id: str, **fields) -> dict:
    d = load_analysis(asset_id)
    d.update(fields)
    p = _analysis_file(asset_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")
    return d


@handler("vs.ingest")
def _h_ingest(ctx: JobCtx) -> dict:
    from fractions import Fraction
    from .analysis.probe import extract_audio, make_proxy, probe_media
    rights.check_video_attestation(ctx.asset_id, "analysis", "job")
    path, roots = _asset_path(ctx.asset_id), media_roots()
    store.update_video_asset(ctx.asset_id, status="ingesting")
    try:
        ctx.stage("probe", 0.1)
        pr = probe_media(path, roots=roots)
        if not pr.has_video:
            from .media import MediaError
            raise MediaError("NO_VIDEO", "the file has no video stream")
        fr = Fraction(pr.fps_nominal or pr.fps_avg or 25.0).limit_denominator(1001)
        dur = pr.video_duration_s or pr.duration_s
        a0 = pr.audio_streams[0] if pr.audio_streams else None
        store.update_video_asset(
            ctx.asset_id, container=pr.container[:60], video_codec=pr.codec or "", width=int(pr.width or 0),
            height=int(pr.height or 0), fps_num=fr.numerator, fps_den=fr.denominator,
            frame_count=int(pr.duration_frames or 0), duration_us=int(round(dur * 1e6)), vfr=bool(pr.is_vfr),
            audio_present=a0 is not None, audio_codec=(a0.codec if a0 else ""), sample_rate=(a0.sample_rate if a0 else 0),
            channels=(a0.channels if a0 else 0), rotation=int(pr.rotation_cw or 0) % 360)
        out = asset_dir(ctx.asset_id)
        warnings = []
        if config.ingest_proxy:
            ctx.stage("proxy", 0.4)
            try:
                px = make_proxy(path, out / "proxy.mp4", probe=pr, roots=roots)
                store.update_video_asset(ctx.asset_id, proxy_path=str(px))
            except L23Error as e:
                warnings.append(f"proxy unavailable: {getattr(e, 'reason', e.code.value)}")
        if a0 is not None:
            ctx.stage("audio", 0.7)
            try:
                extract_audio(path, out / "audio.wav", probe=pr, roots=roots, channels=1)
            except L23Error as e:
                warnings.append(f"audio extract unavailable: {getattr(e, 'reason', e.code.value)}")
        store.update_video_asset(ctx.asset_id, status="ready")
        return {"asset_id": ctx.asset_id, "warnings": warnings, "audio_present": a0 is not None}
    except BaseException:
        store.update_video_asset(ctx.asset_id, status="failed")
        raise


@handler("vs.analyze_scenes")
def _h_scenes(ctx: JobCtx) -> dict:
    from .analysis.audio_profile import analyze_audio
    from .analysis.intensity import visual_intensity
    from .analysis.motion import analyze_motion
    from .analysis.scenes import SceneConfig, detect_scenes
    from .models import IntensityCurve, SceneSegment
    rights.check_video_attestation(ctx.asset_id, "analysis", "job")
    path, roots = _asset_path(ctx.asset_id), media_roots()
    p = ctx.params
    cfg_kw = {}
    if p.get("scene_threshold") is not None:
        cfg_kw["cut_threshold"] = float(p["scene_threshold"])
    if p.get("min_scene_len_frames") is not None:
        cfg_kw["min_scene_len_frames"] = int(p["min_scene_len_frames"])
    if not p.get("confirm_overwrite_edits") and any(x.get("user_edited") for x in store.list_scenes(ctx.asset_id)):
        raise L23Error(ErrorCode.INVALID_INPUT, "hand-edited scene boundaries would be replaced",
                       hint="Confirm the overwrite explicitly.")        # VID-016 (defence in depth; the route checks too)
    ctx.stage("scenedetect", 0.1)
    # VID-008: the decode loops poll ctx.cancel every few frames; progress is reported inside each stage
    sc = detect_scenes(path, config=SceneConfig(**cfg_kw), roots=roots, cancel=ctx.cancel,
                       progress=lambda f: ctx.stage("scenedetect", 0.05 + 0.4 * f))
    ctx.stage("motion", 0.5)
    thumbs = asset_dir(ctx.asset_id) / "thumbs"
    new_thumbs = asset_dir(ctx.asset_id) / "thumbs.new"           # old thumbs stay valid until the new set is complete
    if new_thumbs.exists():
        shutil.rmtree(new_thumbs, ignore_errors=True)
    try:
        mo = analyze_motion(path, sc, thumb_dir=new_thumbs, roots=roots, cancel=ctx.cancel,
                            progress=lambda f: ctx.stage("motion", 0.5 + 0.3 * f))
    except BaseException:
        shutil.rmtree(new_thumbs, ignore_errors=True)               # cancelled/failed: no partial thumbs, old rows intact
        raise
    curve = visual_intensity(sc, mo)
    asset = store.get_video_asset(ctx.asset_id)
    dialogue: list[dict] = []
    profile: dict = {}
    if asset and asset["audio_present"]:
        ctx.stage("audio_profile", 0.8)
        wav = asset_dir(ctx.asset_id) / "audio.wav"
        try:
            ap = analyze_audio(wav if wav.exists() else path, roots=[*roots])
            profile = {k: v for k, v in ap.to_dict().items() if k not in ("dialogue_regions", "silence_regions")}
            dialogue = [r.to_dict() for r in ap.dialogue_regions]
        except L23Error:
            profile = {"unavailable": True}
    scenes = []
    by_idx = {m.idx: m for m in mo.scenes}
    for r in sc.scene_ranges():
        m = by_idx.get(r["idx"])
        scenes.append(SceneSegment(
            id=store.new_id(), video_id=ctx.asset_id, idx=r["idx"], start_frame=r["start_frame"],
            end_frame=r["end_frame"], start_us=int(round(r["start_s"] * 1e6)), end_us=int(round(r["end_s"] * 1e6)),
            boundary_type=r["boundary_type"], boundary_conf=min(1.0, max(0.0, float(r["boundary_conf"]))),
            thumb_path=(m.thumb_path.replace("thumbs.new", "thumbs") if (m and m.thumb_path) else None), motion_mean=(m.motion_mean if m else None),
            motion_peak=(m.motion_peak if m else None), brightness_mean=(m.brightness_mean if m else None),
            brightness_delta=(m.brightness_delta if m else None), vlm_model="none"))
    store.replace_scenes(ctx.asset_id, scenes)
    shutil.rmtree(thumbs, ignore_errors=True)                      # swap in the complete new thumbnail set
    os.replace(new_thumbs, thumbs)
    cid = store.new_id()
    store.save_curve(IntensityCurve(id=cid, video_id=ctx.asset_id, kind="visual", sample_hz=curve.sample_hz,
                                    values=list(curve.values)))
    save_analysis(ctx.asset_id, visual_curve_id=cid, dialogue_regions=dialogue, audio_profile=profile)
    with _tx() as c:
        store.audit(c, "job", "vs.analysis.scenes", ctx.asset_id, {"asset_id": ctx.asset_id, "scenes": len(scenes)})
    return {"scenes": len(scenes), "dialogue_regions": len(dialogue), "heuristic": True}


@handler("vs.analyze_vlm")
def _h_vlm(ctx: JobCtx) -> dict:
    from .analysis import vlm
    from .gpu import GpuGate
    rights.check_video_attestation(ctx.asset_id, "analysis", "job")
    scenes = store.list_scenes(ctx.asset_id)
    if not scenes:
        raise L23Error(ErrorCode.INVALID_INPUT, "run scene analysis first")
    n = max(1, min(3, int(ctx.params.get("vlm_frames_per_scene", 1))))
    items = []
    tdir = asset_dir(ctx.asset_id) / "thumbs"
    thumbs = scene_thumbs(ctx.asset_id)
    multi: dict[int, list[str]] = {}
    if n > 1:      # VID-021: distinct frames (not the same thumbnail n times)
        from .analysis.thumbs import extract_scene_frames
        vdir = asset_dir(ctx.asset_id) / "vlm_frames"
        shutil.rmtree(vdir, ignore_errors=True)
        multi = extract_scene_frames(_asset_path(ctx.asset_id), [{"idx": s["idx"], "start_frame": s["start_frame"],
                                     "end_frame": s["end_frame"]} for s in scenes], n, vdir, roots=media_roots(),
                                     cancel=ctx.cancel)
    for s in scenes:
        tp = thumbs.get(s["id"])
        if tp and Path(tp).is_file() and tdir.resolve() in Path(tp).resolve().parents:
            items.append({"scene_id": s["id"], "frames": multi.get(s["idx"]) or [tp] * n})
    if not items:
        raise L23Error(ErrorCode.ANALYSIS_FAILED, "no scene frames available for the VLM")
    ctx.stage("vlm", 0.2)
    gate = None if config.vlm_stub else GpuGate()
    res = vlm.analyze_scenes(items, model_dir=config.vlm_model_dir or os.environ.get("VS_VLM_MODEL_DIR"),
                             stub=config.vlm_stub, cancel=ctx.cancel, gate=gate, max_frames=n)
    from .models import SceneSegment
    by_id = {r["scene_id"]: r for r in res["scenes"]}
    upd = []
    for s in scenes:
        r = by_id.get(s["id"])
        if r and r.get("injection_flagged"):
            r = None            # the frame carried text aimed at the model: its numbers are untrusted -> heuristics only
        if r:
            s = {**s, "vlm_emotion": ",".join(r["mood"]) or None, "vlm_intensity": r["energy"],
                 "vlm_summary": r["summary"] or None, "vlm_model": ("STUB-NOT-AI" if res["stub"] else r["source"])}
        if s["id"] in thumbs:
            s = {**s, "thumb_path": thumbs[s["id"]]}
        upd.append(SceneSegment.model_validate(s))
    store.replace_scenes(ctx.asset_id, upd)
    with _tx() as c:
        store.audit(c, "job", "vs.analysis.vlm", ctx.asset_id, {"asset_id": ctx.asset_id, "scenes": len(by_id),
                                                                 "stub": bool(res["stub"])})
    return {"scenes": len(by_id), "rejected": len(res["rejected"]), "stub": bool(res["stub"]),
            "injection_flagged": sum(1 for r in res["scenes"] if r.get("injection_flagged")),
            "vram_peak_mb": res.get("vram_peak_mb")}


def _adapter():
    if config.adapter is not None:
        return config.adapter
    from .generate import default_adapter
    return default_adapter()          # harness by default; L23_ENGINE_ADAPTER=worker selects the persistent worker


def _caps():
    from .planner import load_capabilities
    return load_capabilities(config.capabilities_path or os.environ.get("VS_CAPABILITIES")) \
        if (config.capabilities_path or os.environ.get("VS_CAPABILITIES")) else None


def _repaint_caps():
    """WP-24: capabilities for the arranger's REPAINT step only (generation keeps _caps()). Explicit config /
    VS_CAPABILITIES first, then VS_CAPABILITY_PROBE, then the evidence default ONLY when present. Returns
    (Capabilities | None, log-safe source label)."""
    from .planner import load_capabilities, resolve_repaint_probe
    path, src = resolve_repaint_probe(config.capabilities_path or os.environ.get("VS_CAPABILITIES"))
    if path is None:
        return None, "none"
    caps = load_capabilities(path)
    return caps, (src if caps.source == "probe" else src + " (unreadable: repaint off)")


@handler("vs.generate_cue")
def _h_generate(ctx: JobCtx) -> dict:
    from . import generate
    p = ctx.params
    proj = store.get_project(ctx.project_id)
    if proj is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    rights.check_video_attestation(proj["video_id"], "generation", "job")  # re-check at use time
    ctx.stage("generate", 0.1)
    takes = project_dir(ctx.project_id, "takes")
    with generate.adapter_job(_adapter()) as adapter:      # a worker adapter lives for this job only
        # B040: base_seed from the request (validated by the route); default 12345 = the historical seed family
        common = dict(adapter=adapter, takes_dir=takes, capabilities=_caps(), actor="job", cancel=ctx.cancel,
                      base_seed=int(p.get("base_seed", 12345)))
        if p.get("cue_id") and p.get("regenerate"):
            rep = generate.regenerate_cue(ctx.project_id, p["cue_id"], task=p.get("task") or "text2music",
                                          prompt_override=p.get("prompt_override"), seed=p.get("seed"),
                                          force=bool(p.get("force")), **common)
        else:
            rep = generate.run_generation(ctx.project_id, scope=p.get("scope", "all"), cue_ids=p.get("cue_ids"),
                                          variants=int(p.get("variants", 1)), **common)
    if rep.get("status") == "failed":
        raise L23Error(ErrorCode(rep["error_code"]) if rep.get("error_code") in ErrorCode.__members__
                       else ErrorCode.ENGINE_CRASH, "generation failed for at least one cue")
    return {k: v for k, v in rep.items() if k != "notes"}


def load_takes(project_id: str, sheet) -> dict:
    """cue_id -> (audio, sr, bpm) for each cue that has a selected take."""
    import soundfile as sf
    out = {}
    for c in sheet.cues:
        if not c.take_id:
            continue
        t = store.get_take(c.take_id, include_path=True)
        if t is None or t["project_id"] != project_id:
            continue
        y, sr = sf.read(t["audio_path"], dtype="float64", always_2d=True)
        out[c.id] = (y, int(sr), t["params"].get("bpm_measured") or t["params"].get("bpm_requested"))
    return out


def render_project(project_id: str, *, preview: bool, actor: str = "job", progress: Optional[Callable] = None,
                   arrangement: Any = "auto", purpose: Optional[str] = None):
    """Render the current cue sheet to the video duration. Returns (ScoreRender, sheet, project, asset).

    arrangement (WP-21): "auto" = the arrangement verified on the current revision, if any (arranged takes joined at
    their exact cue starts, no re-warp, accent stem mixed); None = plain render; or an explicit RenderArrangement."""
    from . import revisions
    from .models import CueSheet, ProjectSettings
    from .render import render_cuesheet
    from .sync.render_plan import RenderSettings
    proj = store.get_project(project_id)
    if proj is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    rights.check_video_attestation(proj["video_id"], purpose or ("export" if not preview else "analysis"), actor)
    asset = store.get_video_asset(proj["video_id"])
    cur = revisions.current(project_id)
    sheet = CueSheet.model_validate(cur["cuesheet"])
    takes = load_takes(project_id, sheet)
    if not takes:
        raise L23Error(ErrorCode.INVALID_INPUT, "no take is selected for any cue", hint="Generate music first.")
    ps = ProjectSettings.model_validate(proj["settings"])
    dlg = [(r["start_us"] / 1e6, r["end_us"] / 1e6) for r in load_analysis(proj["video_id"]).get("dialogue_regions", [])]
    # VID-072: the user's edited target intensity curve (curve.update) shapes the render; none -> unchanged behaviour
    tc = revisions._target_curve(cur["revision_id"]) if sheet.target_curve_ref else None
    rs = RenderSettings.from_project(ps, proj["mode"], channels=2, fps=sheet.fps or "25/1",
                                     sample_rate=24000 if preview else 48000,
                                     render_kind="preview" if preview else "final",
                                     **({"intensity": list(tc["values"]), "intensity_hz": int(tc["sample_hz"])} if tc else {}))
    if progress:
        progress("sync", 0.3)
    if isinstance(arrangement, str) and arrangement == "auto":
        from .arrange.report import render_arrangement
        arrangement = render_arrangement(project_id)
    if arrangement is not None and arrangement.revision_id != cur["revision_id"]:
        arrangement = None                      # stale: never render an arrangement on another revision
    sr = render_cuesheet(sheet, takes, duration_s=(sheet.duration_us or asset["duration_us"]) / 1e6, settings=rs,
                         dialogue_regions=dlg, arrangement=arrangement)
    return sr, sheet, proj, asset


@handler("vs.sync_render")
def _h_render(ctx: JobCtx) -> dict:
    from .export import ExportMeta, export_audio
    preview = bool(ctx.params.get("preview", True))
    sr, sheet, proj, asset = render_project(ctx.project_id, preview=preview, progress=ctx.stage)
    ctx.stage("mixdown", 0.8)
    out = project_dir(ctx.project_id, "previews") / ctx.id
    name = "preview.wav"
    res = export_audio(sr.audio, sr.sample_rate, out, name, "wav", meta=ExportMeta(title="preview"))
    report = sr.report.to_dict()
    art = add_artifact(ctx.project_id, proj["video_id"], ctx.id, "preview" if preview else "render", name,
                       Path(res["path"]), res["sha256"], res["bytes"], {"sync_report": report,
                                                                          "sample_rate": sr.sample_rate,
                                                                          "preview": preview})
    with _tx() as c:
        store.audit(c, "job", "vs.render", art["id"], {"project_id": ctx.project_id, "preview": preview,
                                                        "hits_honoured": report.get("hits_honoured"),
                                                        "hits_total": report.get("hits_total")})
    return {"artifact_id": art["id"], "sync_report": {k: report[k] for k in (
        "hits_honoured", "hits_total", "max_abs_error_ms", "mean_abs_error_ms", "p95_abs_error_ms")},
        "fixture_takes_only": all(not (store.get_take(c.take_id) or {}).get("params", {}).get("ai_output")
                                  for c in sheet.cues if c.take_id)}


def _arrange(ctx: JobCtx, kind: str) -> dict:
    from .arrange import arranger
    proj = store.get_project(ctx.project_id)
    if proj is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
    rights.check_video_attestation(proj["video_id"], "generation", "job")  # re-check at use time
    p = dict(ctx.params)
    corr = None
    if kind == "correct":
        corr = {"hit_id": p.pop("hit_id"), "strategy": p.pop("strategy", "auto")}
    rcaps, rsrc = _repaint_caps()
    from .generate import adapter_job
    with adapter_job(_adapter()) as adapter:                # a worker adapter lives for this arrange job only
        res = arranger.run_project(ctx.project_id, params=p, adapter=adapter, takes_dir=project_dir(ctx.project_id,
                                   "takes"), arr_root=project_dir(ctx.project_id, "arrangements"), capabilities=_caps(),
                                   job_id=ctx.id, cancel=ctx.cancel, stage=ctx.stage, actor="job", kind=kind,
                                   correction=corr, repaint_capabilities=rcaps, repaint_probe_source=rsrc)
    if (res.get("gpu") or {}).get("exceeded"):     # typed outcome in the job result (the job itself completed)
        res["gpu"]["code"] = ErrorCode.GPU_BUDGET_EXCEEDED.value
        res.setdefault("warnings", []).append({"code": ErrorCode.GPU_BUDGET_EXCEEDED.value,
                                               "detail": "at least one engine call was refused by the GPU budget; "
                                                         "the affected hits carry GPU_BUDGET_EXHAUSTED / NO_TAKE"})
    return res


@handler("vs.arrange")
def _h_arrange(ctx: JobCtx) -> dict:
    return _arrange(ctx, "arrange")


@handler("vs.correct_hit")
def _h_correct(ctx: JobCtx) -> dict:
    return _arrange(ctx, "correct")


def export_gate_check(project_id: str, accept, *, actor: str, author: str = "") -> dict:
    """WP-21 export gate: unresolved mandatory hits block export unless every one is explicitly accepted
    (accept = True or a list of hit ids). Returns the gate dict (with "accepted") or raises ARRANGEMENT_CONFLICT
    (the API maps a blocked gate to 409 ARRANGEMENT_CONFLICT before the job is created; in the job a blocked gate
    raises L23Error ARRANGEMENT_CONFLICT, HTTP 409)."""
    from .arrange import report as RP
    gate = RP.export_gate(project_id)
    if not gate["blocked"]:
        return {**gate, "accepted": []}
    ids = [u["hit_id"] for u in gate["unresolved_mandatory"]]
    ok = accept is True or (isinstance(accept, (list, tuple)) and set(ids) <= set(accept))
    if not ok:
        raise L23Error(ErrorCode.ARRANGEMENT_CONFLICT, "unresolved mandatory hits block export",
                       hint="Correct the hits, or export with accept_unresolved (audited).")
    acc = RP.accept_unresolved(project_id, gate, actor=actor, author=author or actor)
    return {**gate, "accepted": acc["accepted"]}


@handler("vs.export")
def _h_export(ctx: JobCtx) -> dict:
    from . import export as X
    p = ctx.params
    ctx.stage("render", 0.1)
    gate_info = export_gate_check(ctx.project_id, p.get("accept_unresolved"), actor="job",
                                  author=str(p.get("author") or "user"))
    sr, sheet, proj, asset = render_project(ctx.project_id, preview=False, progress=ctx.stage)
    asset_id = proj["video_id"]
    out = project_dir(ctx.project_id, "exports") / ctx.id
    out.mkdir(parents=True, exist_ok=True)

    def gate(action: str) -> None:        # real rights gate, evaluated before each export step
        rights.check_video_attestation(asset_id, "export", "job")

    def audit_cb(info: dict) -> None:     # ids / counters only (no paths)
        safe = {k: v for k, v in info.items() if k in ("action", "format", "bytes", "mode", "count", "cues", "hits")}
        with _tx() as c:
            store.audit(c, "job", "vs.export", ctx.id, {"project_id": ctx.project_id, **safe})

    hooks = X.Hooks(gate=gate, audit=audit_cb)
    meta = X.ExportMeta(title=proj["name"], ai_tag=bool(p.get("ai_tag", True)))
    made: list[dict] = []

    def reg(kind: str, r: dict, **m) -> None:
        pth = Path(r["path"])
        sha = r.get("sha256") or X._sha256(pth)
        a = add_artifact(ctx.project_id, asset_id, ctx.id, kind, pth.name, pth, sha, pth.stat().st_size, m)
        made.append({"artifact_id": a["id"], "kind": kind, "name": a["name"], "bytes": a["bytes"], "sha256": a["sha256"]})

    # the sync report of THIS (final, export-rate) render: the preview report is a different 24 kHz render (B017)
    rep_path = out / "sync_report.json"
    rep_path.write_text(json.dumps(sr.report.to_dict(), sort_keys=True, indent=1), encoding="utf-8")
    reg("sync_report", {"path": str(rep_path)}, sync_report=sr.report.to_dict(), sample_rate=sr.sample_rate,
        preview=False)
    if sr.arrangement is not None or gate_info.get("applied"):
        arr_path = out / "arrangement_report.json"
        arr_rep = _export_arrangement_report(ctx.project_id, sr, sheet, gate_info)
        arr_path.write_text(json.dumps(arr_rep, sort_keys=True, indent=1), encoding="utf-8")
        reg("arrangement_report", {"path": str(arr_path)}, arrangement_report=arr_rep["summary"])
    for i, fmt in enumerate(p.get("formats") or []):
        ctx.stage(f"audio.{fmt}", 0.2 + 0.1 * i)
        reg(f"audio.{fmt}", X.export_audio(sr.audio, sr.sample_rate, out, f"score.{fmt}", fmt, meta=meta, hooks=hooks))
    if p.get("stems"):
        ctx.stage("stems", 0.5)
        st = X.export_stems(sr, out, fmt="wav", meta=meta, hooks=hooks)
        for s in st["stems"]:
            reg("stem", s)
        reg("stem.merged", st["merged"])
    v = p.get("video")
    if v:
        if v.get("mode") != "copy_video_replace_audio":
            raise L23Error(ErrorCode.UNSUPPORTED_TASK, "only copy_video_replace_audio is available",
                           hint="Re-encode export is deferred.")
        ctx.stage("video", 0.7)
        vp = _asset_path(asset_id)
        # verify=False + own verification: export.py checks the OUTPUT file against the default media roots, which
        # would reject the app-owned export dir (reported to the caller as an export.py issue).
        res = X.export_scored_video(vp, sr, out, "scored.mp4", mix_original=(v.get("mix") == "dialogue_plus_music"),
                                    meta=meta, hooks=hooks, video_roots=media_roots(), verify=False)
        a_sig, b_sig = X.video_signature(vp, roots=media_roots()), X.video_signature(res["path"], roots=[out])
        ident = {k: a_sig[k] == b_sig[k] for k in ("codec", "width", "height", "r_frame_rate", "frames")}
        ident["pts"] = a_sig["pts_ms"] == b_sig["pts_ms"]
        res["video_identical"] = ident
        res["av_sync"] = X.measure_av_sync(res["path"], roots=[out])
        reg("video", res, video_identical=ident, av_sync=res["av_sync"])
    inter = p.get("interchange") or []
    if inter:
        ctx.stage("interchange", 0.9)
    if "json" in inter or "csv" in inter:
        r = X.export_cuesheet(sheet, out, "cuesheet", hooks=hooks)
        if "json" in inter:
            reg("cuesheet.json", {"path": r["json"]})
        if "csv" in inter:
            reg("cuesheet.csv", {"path": r["csv"]})
    if "edl" in inter:
        reg("edl", X.export_edl(sheet, out, hooks=hooks))
    if "fcpxml" in inter:
        reg("fcpxml", X.export_fcpxml(sheet, out, hooks=hooks))
    if "otio" in inter:
        reg("otio", X.export_otio(sheet, out, hooks=hooks))
    with _tx() as c:
        store.audit(c, "job", "vs.export.done", ctx.id, {"project_id": ctx.project_id, "artifacts": len(made)})
    from . import scoring_config as _sc
    _pol = _sc.policy_for(proj["mode"])        # ambient scope = the project's opt-in (set by _run_one)
    return {"artifacts": made,
            "stretch_policy": {"mode": proj["mode"], "stretch_limit": _pol.stretch_limit, "slew_limit": _pol.slew_limit,
                               "precision_extended_stretch": bool(_pol.extended), "status": _pol.stretch_limit_status,
                               "max_stretch_deviation": (sr.report.policy or {}).get("max_stretch_deviation")}}


def _export_arrangement_report(project_id: str, sr, sheet, gate: dict) -> dict:
    """Every hit re-measured on THIS export's render buffer (48 kHz, the exact samples written to the files)."""
    from .arrange import arranger as AR, report as RP
    from .sync.duration import parse_fps
    proj = store.get_project(project_id)
    fps = float(parse_fps(sheet.fps)) if sheet.fps else 25.0
    specs = []
    for c in sheet.cues:
        specs += AR.hit_specs([h for h in sheet.hit_points if h.cue_id == c.id], c.start_us, proj["mode"], fps)
    rec = RP.current_record(project_id)
    prev = {r["hit_id"]: r for r in (rec["report"].get("hits", []) if rec else [])}
    cue_out = {k: {"step_status": v["step"]["status"], "method": v["step"]["method"] or v.get("method"),
                   "reason_code": v.get("reason_code"), "attempts": v.get("attempts", [])} for k, v in prev.items()}
    rows = RP.final_hits(sr.audio, sr.sample_rate, specs, cue_out, mode=proj["mode"], fps=fps, baseline={},
                         alternatives={}, cue_start_us={c.id: c.start_us for c in sheet.cues},
                         missing_cues=[c.id for c in sheet.cues if not c.take_id])
    acc = set(gate.get("accepted") or [])
    for r in rows:
        if r["hit_id"] in acc and r["status"] != AR.HONOURED:
            r["status"] = AR.USER_ACCEPTED_UNRESOLVED
    agg = RP.aggregates(rows, proj["mode"])
    return {"schema_version": RP.REPORT_SCHEMA_VERSION, "measured_on": "export_render_buffer",
            "sample_rate": int(sr.sample_rate), "arrangement_id": None if rec is None else rec["id"],
            "arranged_render": sr.arrangement is not None, "hits": rows, "aggregates": agg,
            "accepted_unresolved": sorted(acc), "config_hash": RP.sc.config_hash(),
            "summary": {k: agg[k] for k in ("mandatory_total", "mandatory_honoured", "eligible_total",
                                            "eligible_honoured", "median_abs_error_ms")}}
