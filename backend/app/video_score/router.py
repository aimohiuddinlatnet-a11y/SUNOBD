"""REST API of the Cinematic Score Studio under /api/video-score (WP-08; docs/VID_ARCHITECTURE.md section 5).

Rules enforced here:
* Errors are L23Error (typed code in {schema_version, error:{code,message,hint}}); request bodies are read as JSON and
  validated by `_parse` so a bad body is INVALID_INPUT (400), never a framework 422.
* No client-supplied filesystem path anywhere. Media comes in by multipart upload (streamed to an app-owned directory,
  hard size cap, 413 before the disk fills) or by (root_index, relative_path) inside a server-configured VS_MEDIA_ROOTS
  root. Files go out only from app-owned artifact rows, never by path. Ids are 32 hex characters.
* Every job-creating POST honours `Idempotency-Key`; a replay answers 200 with `Idempotent-Replay: true`.
* The video rights attestation gate runs before a job is queued (nothing is queued on RIGHTS_REQUIRED) and again when the
  job starts (jobs.py). Export and downloads re-check it, so a revoked attestation blocks both.
* Audit rows hold ids and counters only: no paths, prompts, VLM summaries, dialogue.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Literal, Optional, Union

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from ..l23.errors import HTTP_STATUS, SCHEMA_VERSION, ErrorCode, L23Error
from . import export as vs_export
from . import cleanup, cue_llm, generate, gpu, jobs, revisions, rights, store
from .ingest import empty_upload_error, validate_video_file
from .cuesheet import apply_cuesheet, draft_cuesheet
from .models import Attestation, ProjectSettings, SceneSegment

router = APIRouter(prefix="/api/video-score", tags=["video-score"])
_ID = re.compile(r"^[0-9a-f]{32}$")
_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg"}
MAX_FORM_FIELD = 64 * 1024
_upload_lock = threading.Lock()


# --- helpers ---------------------------------------------------------------------------------------------------
def _w(**data: Any) -> dict:
    return {"schema_version": SCHEMA_VERSION, **data}


def _bad(msg: str, hint: Optional[str] = None, status: Optional[int] = None) -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, msg, hint=hint, status=status)


def _nf(what: str) -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, f"unknown {what}", hint="Check the id.", status=404)


def _id(x: str, what: str = "id") -> str:
    if not isinstance(x, str) or not _ID.match(x):
        raise _bad(f"malformed {what}")
    return x


async def json_body(request: Request) -> dict:
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        raise _bad("request body is not valid JSON") from None
    if not isinstance(data, dict):
        raise _bad("request body must be a JSON object")
    return data


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _parse(model: type, body: dict):
    try:
        return model.model_validate(body)
    except ValidationError as e:
        fields = ", ".join(".".join(str(p) for p in err["loc"]) or "body" for err in e.errors())
        raise _bad(f"invalid fields: {fields}") from None


def _asset_or_404(asset_id: str, include_path: bool = False) -> dict:
    a = store.get_video_asset(_id(asset_id, "asset id"), include_path=include_path)
    if a is None or a["status"] == "deleted":
        raise _nf("asset")
    return a


def _project_or_404(project_id: str) -> dict:
    p = store.get_project(_id(project_id, "project id"))
    if p is None:
        raise _nf("project")
    return p


def _job_out(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "params"}


def _jobs_response(js: list[dict], replayed: bool, extra: Optional[dict] = None, single: bool = False,
                   status: int = 202):
    body = _w(job_ids=[j["id"] for j in js], jobs=[_job_out(j) for j in js], replayed=replayed, **(extra or {}))
    if single:
        body["job_id"] = js[0]["id"]
    return JSONResponse(body, status_code=200 if replayed else status,
                        headers={"Idempotent-Replay": "true"} if replayed else {})


def _scene_out(s: dict, thumbs: Optional[dict] = None) -> dict:
    d = {k: v for k, v in s.items() if k != "thumb_path"}
    d["has_thumb"] = bool(thumbs and thumbs.get(s["id"]))
    return d


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _file(path: Path, root: Path, *, media_type: Optional[str] = None, filename: Optional[str] = None):
    if not path.is_file() or not _within(path, root):
        raise _nf("file")
    return FileResponse(path, media_type=media_type, filename=filename)


# --- status ----------------------------------------------------------------------------------------------------
def _vlm_weights() -> dict:
    import os
    from .analysis import vlm as _vlm
    return _vlm.weights_status(jobs.config.vlm_model_dir or _vlm.default_model_dir())


@router.get("/status")
def status():
    pid, holder = gpu.read_lock(gpu.DEFAULT_LOCK) if gpu.DEFAULT_LOCK.exists() else (0, "")
    adapter = jobs.config.adapter
    return _w(
        schema_version_db=store.schema_version(),
        gpu_gate={"held": bool(pid and gpu.pid_alive(pid)), "holder": holder if pid and gpu.pid_alive(pid) else ""},
        generation={"adapter": getattr(adapter, "label", "ace-step-harness"),
                    "real": bool(getattr(adapter, "is_real", True))},
        vlm={"stub": jobs.config.vlm_stub, "model_configured": bool(jobs.config.vlm_model_dir),
             "weights": _vlm_weights()},
        pending_deletions=len(cleanup.pending()), queue=jobs.concurrency_stats(), ffmpeg=vs_export.export_capabilities(),
        media_roots=len(jobs.media_roots()) - 1, network_egress=False)


@router.get("/scoring-config")
def scoring_config_route():
    """Read-only central scoring configuration (stretch / slew policy per mode) + its config_hash (WP-15)."""
    from . import scoring_config as sc
    return _w(config=sc.CONFIG.to_dict(), config_hash=sc.config_hash(),
              pending_owner_approval=[],
              precision_opt_in={"setting": "precision_extended_stretch", "stretch_limit": sc.PRECISION_STRETCH_LIMIT,
                                "default_stretch_limit": sc.PRECISION_DEFAULT_STRETCH_LIMIT,
                                "status": sc.PRECISION_STRETCH_LIMIT_STATUS, "listening_approval": None})


@router.get("/media-roots")
def media_roots():
    """Server-configured read roots as indexes only (no paths are disclosed)."""
    from . import media
    return _w(roots=[{"index": i} for i, _ in enumerate(media.approved_roots())])


# --- attestations (rights gate) --------------------------------------------------------------------------------
def _require_ui(request: Request) -> None:
    """An attestation is a statement by the person at the desktop UI (WP09): the per-session secret is required and
    MCP (X-L23-Actor: mcp, which strips the secret) or a bare API client is refused with RIGHTS_REQUIRED 403."""
    from ..l23 import source_rights
    from ..l23 import store as l23_store
    if not source_rights.is_trusted_request(request.headers):
        l23_store.append_audit(source_rights.actor_of(request.headers), "source.blocked", "video-score attestation",
                               {"kind": "vs_attestation", "reason": "not the trusted UI session"})
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "a video rights attestation can only be made from the trusted desktop UI",
                       hint="Use the desktop app; it sends the per-session X-L23-UI-Session header.", status=403)


@router.post("/attestations", status_code=201)
def create_attestation(request: Request, body: dict = Depends(json_body)):
    _require_ui(request)
    att = rights.record_attestation(body, actor="ui")
    return _w(attestation=att)


@router.get("/attestations/{attestation_id}")
def get_attestation(attestation_id: str):
    a = rights.get_attestation(_id(attestation_id))
    if a is None:
        raise _nf("attestation")
    return _w(attestation=a)


@router.post("/attestations/{attestation_id}/revoke")
def revoke_attestation(attestation_id: str):
    _id(attestation_id)
    return _w(attestation=rights.revoke_attestation(attestation_id, actor="ui"))


# --- upload ----------------------------------------------------------------------------------------------------
def _too_large(max_bytes: int) -> L23Error:
    return L23Error(ErrorCode.INVALID_INPUT, "the upload exceeds the size limit", status=413,
                    hint=f"Maximum upload size is {max_bytes // (1024 * 1024)} MiB.")


async def _stream_upload(request: Request, asset_id: str, max_bytes: int) -> dict:
    """Parse multipart incrementally from the request stream. The `attestation` part must come BEFORE `file`; the
    attestation is validated (owns_or_licensed) before the first byte of the file is written."""
    from python_multipart.multipart import MultipartParser, parse_options_header
    import hashlib
    mt, opts = parse_options_header(request.headers.get("content-type", ""))
    if mt != b"multipart/form-data" or b"boundary" not in opts:
        raise _bad("upload must be multipart/form-data with fields attestation and file")
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > max_bytes + (1 << 20):
        raise _too_large(max_bytes)
    adir = jobs.asset_dir(asset_id)
    st: dict[str, Any] = {"hdr": {}, "cur_f": b"", "cur_v": b"", "name": None, "fh": None, "buf": bytearray(),
                          "att": None, "ext": ".bin", "size": 0, "sha": hashlib.sha256(), "file_done": False}

    def on_part_begin():
        st["hdr"], st["name"], st["buf"] = {}, None, bytearray()

    def on_hf(d, s, e):
        st["cur_f"] += d[s:e]

    def on_hv(d, s, e):
        st["cur_v"] += d[s:e]

    def on_he():
        st["hdr"][st["cur_f"].lower()] = st["cur_v"]
        st["cur_f"] = st["cur_v"] = b""

    def on_hdone():
        _, o = parse_options_header(st["hdr"].get(b"content-disposition", b""))
        st["name"] = (o.get(b"name") or b"").decode("utf-8", "replace")
        if st["name"] == "file":
            if st["file_done"]:
                raise _bad("only one file is accepted")
            if st["att"] is None:
                raise L23Error(ErrorCode.RIGHTS_REQUIRED, "send the attestation field before the file",
                               hint="The rights attestation is checked before any upload bytes are stored.")
            fn = (o.get(b"filename") or b"").decode("utf-8", "replace")
            ext = Path(fn.replace("\\", "/").split("/")[-1]).suffix.lower()
            st["ext"] = ext if ext in _VIDEO_EXT else ".bin"
            adir.mkdir(parents=True, exist_ok=True)
            st["fh"] = open(adir / "source.part", "wb")

    def on_data(d, s, e):
        n = e - s
        if st["name"] == "file" and st["fh"] is not None:
            st["size"] += n
            if st["size"] > max_bytes:
                raise _too_large(max_bytes)
            st["sha"].update(d[s:e])
            st["fh"].write(d[s:e])
        elif st["name"] == "attestation":
            st["buf"] += d[s:e]
            if len(st["buf"]) > MAX_FORM_FIELD:
                raise _bad("attestation field is too large")

    def on_part_end():
        if st["name"] == "attestation":
            try:
                data = json.loads(bytes(st["buf"]))
            except ValueError:
                raise _bad("attestation is not valid JSON") from None
            try:
                att = Attestation.model_validate(data)
            except ValidationError:
                raise _bad("attestation fields are invalid",
                           hint="Send owns_or_licensed, third_party_music_present, allow_reference_audio as booleans."
                           ) from None
            if not att.owns_or_licensed:
                with store.transaction() as c:
                    store.audit(c, "ui", "vs.upload.denied", asset_id, {"reason": "ownership not attested"})
                raise L23Error(ErrorCode.RIGHTS_REQUIRED, "ownership or a licence must be attested before upload",
                               hint="Confirm you own or are licensed to use the video and its audio.")
            st["att"] = att
        elif st["name"] == "file" and st["fh"] is not None:
            st["fh"].close()
            st["fh"] = None
            st["file_done"] = True

    parser = MultipartParser(opts[b"boundary"], {
        "on_part_begin": on_part_begin, "on_header_field": on_hf, "on_header_value": on_hv, "on_header_end": on_he,
        "on_headers_finished": on_hdone, "on_part_data": on_data, "on_part_end": on_part_end})
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes + (1 << 20):
                raise _too_large(max_bytes)
            parser.write(chunk)
        parser.finalize()
    except OSError as e:
        import errno
        if e.errno == errno.ENOSPC:
            raise L23Error(ErrorCode.DISK_FULL, "no space left for the upload") from None
        raise
    except BaseException:
        if st["fh"] is not None:
            st["fh"].close()
            st["fh"] = None
        shutil.rmtree(adir, ignore_errors=True)
        raise
    if st["att"] is None or not st["file_done"] or st["size"] == 0:
        shutil.rmtree(adir, ignore_errors=True)
        if st["att"] is None:
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "attestation is required")
        if st["file_done"] and st["size"] == 0:
            raise empty_upload_error()                         # VID-002: zero-byte file -> 415 UNSUPPORTED_MEDIA
        raise _bad("the upload has no file part", hint="Send the video as the multipart field named file.")
    return {"att": st["att"], "size": st["size"], "sha256": st["sha"].hexdigest(), "ext": st["ext"]}


def _register_asset(asset_id: str, path: Path, sha256: str, att: Attestation) -> dict:
    from .models import VideoAsset
    a = rights.record_attestation(att, actor="ui")
    store.insert_video_asset(VideoAsset(id=asset_id, created_at=store.now_iso(), path=str(path), sha256=sha256, duration_us=0,
                                        rights_attestation_id=a["id"], status="pending"))
    rights.bind_attestation(a["id"], asset_id, actor="ui")
    with store.transaction() as c:
        store.audit(c, "ui", "vs.asset.create", asset_id, {"asset_id": asset_id, "attestation_id": a["id"]})
    return a


@router.post("/assets")
async def upload_asset(request: Request, idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    if idempotency_key is not None and not idempotency_key.strip():
        raise _bad("idempotency key must be a non-empty string")
    _require_ui(request)
    asset_id = store.new_id()
    info = await _stream_upload(request, asset_id, jobs.config.max_upload_bytes)
    adir = jobs.asset_dir(asset_id)
    try:   # VID-002: judge the CONTENT (magic bytes + ffprobe) before any asset row or job exists
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(validate_video_file, adir / "source.part", roots=jobs.media_roots())
    except BaseException:
        shutil.rmtree(adir, ignore_errors=True)
        raise
    payload = {"route": "POST /assets", "sha256": info["sha256"], "size": info["size"],
               "attestation": info["att"].model_dump()}
    try:
        with _upload_lock:
            rep = jobs.check_key(idempotency_key, payload)
            if rep is not None:
                shutil.rmtree(adir, ignore_errors=True)
                js, extra = rep
                return _jobs_response(js, True, {"asset_id": extra.get("asset_id")}, single=True)
            final = adir / f"source{info['ext']}"
            (adir / "source.part").replace(final)
            _register_asset(asset_id, final, info["sha256"], info["att"])
            js, _, _ = jobs.create_jobs([("vs.ingest", {})], asset_id=asset_id, route="POST /assets")
            if idempotency_key is not None:
                from ..l23 import store as l23
                l23.record_idempotency(idempotency_key, payload, json.dumps({"job_ids": [js[0]["id"]],
                                                                             "extra": {"asset_id": asset_id}}))
    except BaseException:
        if store.get_video_asset(asset_id) is None:
            shutil.rmtree(adir, ignore_errors=True)
        raise
    out = _jobs_response(js, False, {"asset_id": asset_id}, single=True, status=201)
    return out


class _FromRoot(_In):
    root_index: int = Field(ge=0)
    relative_path: str = Field(min_length=1, max_length=512)
    attestation: dict


@router.post("/assets/from-root")
def asset_from_root(request: Request, body: dict = Depends(json_body),
                    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    """Reference a file inside a server-configured media root (VS_MEDIA_ROOTS). The client names root INDEX plus a
    relative path; absolute paths, drive letters, '..' and URLs are refused. The file is not copied."""
    from . import media
    _require_ui(request)
    b = _parse(_FromRoot, body)
    roots = media.approved_roots()
    if b.root_index >= len(roots):
        raise _bad("unknown media root index")
    rel = b.relative_path
    if re.match(r"^([A-Za-z]:|[\\/])", rel) or ".." in re.split(r"[\\/]", rel) or "\x00" in rel:
        raise _bad("relative_path must be a plain relative path inside the root")
    path = media.confine(roots[b.root_index] / rel, roots=[roots[b.root_index]])  # symlink/escape safe
    if not path.is_file():
        raise _nf("media file")
    validate_video_file(path, roots=[roots[b.root_index]])        # VID-002: 415 UNSUPPORTED_MEDIA, nothing registered
    att = Attestation.model_validate(b.attestation) if _valid_att(b.attestation) else None
    if att is None:
        raise _bad("attestation fields are invalid")
    if not att.owns_or_licensed:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "ownership or a licence must be attested")
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    payload = {"route": "POST /assets/from-root", "sha256": h.hexdigest(), "attestation": att.model_dump()}
    asset_id = store.new_id()
    with _upload_lock:
        rep = jobs.check_key(idempotency_key, payload)
        if rep is not None:
            return _jobs_response(rep[0], True, {"asset_id": rep[1].get("asset_id")}, single=True)
        _register_asset(asset_id, path, h.hexdigest(), att)
        js, _, _ = jobs.create_jobs([("vs.ingest", {})], asset_id=asset_id, route="POST /assets/from-root")
        if idempotency_key is not None:
            from ..l23 import store as l23
            l23.record_idempotency(idempotency_key, payload, json.dumps({"job_ids": [js[0]["id"]],
                                                                         "extra": {"asset_id": asset_id}}))
    return _jobs_response(js, False, {"asset_id": asset_id}, single=True, status=201)


def _valid_att(d: Any) -> bool:
    try:
        Attestation.model_validate(d)
        return True
    except ValidationError:
        return False


# --- assets ----------------------------------------------------------------------------------------------------
def _asset_view(a: dict) -> dict:
    d = {k: v for k, v in a.items()}
    d["has_proxy"] = (jobs.asset_dir(a["id"]) / "proxy.mp4").is_file()
    d["has_audio_extract"] = (jobs.asset_dir(a["id"]) / "audio.wav").is_file()
    return d


@router.get("/assets")
def list_assets():
    with store.transaction() as c:
        rows = c.execute("SELECT id FROM vs_video_asset WHERE status != 'deleted' ORDER BY created_at, id").fetchall()
    return _w(items=[_asset_view(store.get_video_asset(r["id"])) for r in rows])  # type: ignore[arg-type]


@router.get("/assets/{asset_id}")
def get_asset(asset_id: str):
    return _w(asset=_asset_view(_asset_or_404(asset_id)))


@router.delete("/assets/{asset_id}")
def delete_asset(asset_id: str):
    a = _asset_or_404(asset_id, include_path=True)
    with store.transaction() as c:
        n = c.execute("SELECT COUNT(*) FROM vs_score_project WHERE video_id=? AND deleted=0", (asset_id,)).fetchone()[0]
    if n:
        raise L23Error(ErrorCode.INVALID_INPUT, "the asset is used by a project", status=409,
                       hint="Delete the projects that use this asset first.")
    adir = jobs.asset_dir(asset_id)
    cleanup.sweep()
    gone = cleanup.remove_tree(adir)  # managed copy, proxy, thumbs, audio; a referenced root file is never touched
    store.update_video_asset(asset_id, status="deleted", proxy_path=None, thumbs_dir=None)
    with store.transaction() as c:
        store.audit(c, "ui", "vs.asset.delete", asset_id, {"asset_id": asset_id, "pending_files": gone["pending"]})
    return _w(deleted=True)


@router.get("/assets/{asset_id}/proxy")
def asset_proxy(asset_id: str):
    _asset_or_404(asset_id)
    root = jobs.data_root() / "assets"
    return _file(jobs.asset_dir(asset_id) / "proxy.mp4", root, media_type="video/mp4")


@router.get("/assets/{asset_id}/thumbs/{scene_id}")
def asset_thumb(asset_id: str, scene_id: str):
    _asset_or_404(asset_id)
    tp = jobs.scene_thumbs(asset_id).get(_id(scene_id, "scene id"))
    if not tp:
        raise _nf("thumbnail")
    return _file(Path(tp), jobs.asset_dir(asset_id), media_type="image/jpeg")


@router.get("/assets/{asset_id}/waveform")
def asset_waveform(asset_id: str, bins: int = Query(800, ge=16, le=4000)):
    import numpy as np
    import soundfile as sf
    _asset_or_404(asset_id)
    wav = jobs.asset_dir(asset_id) / "audio.wav"
    if not wav.is_file():
        raise _bad("this asset has no extracted audio", status=404)
    with sf.SoundFile(str(wav)) as f:
        n, sr = len(f), f.samplerate
        per = max(1, n // bins)
        peaks: list[float] = []
        for blk in f.blocks(blocksize=per * 64, dtype="float32", always_2d=True):
            m = np.abs(blk).max(axis=1)
            k = len(m) // per
            if k:
                peaks += np.abs(m[:k * per]).reshape(k, per).max(axis=1).tolist()
            if len(m) % per:
                peaks.append(float(m[k * per:].max()))
    return _w(sample_rate=sr, samples=n, bins=len(peaks), peaks=[round(p, 4) for p in peaks[:bins * 2]])


# --- analysis --------------------------------------------------------------------------------------------------
class _Analyze(_In):
    scene_threshold: Optional[float] = Field(default=None, gt=0, le=255)
    min_scene_len_frames: Optional[int] = Field(default=None, ge=1, le=1000)
    vlm: bool = False
    vlm_frames_per_scene: int = Field(default=1, ge=1, le=3)
    confirm_overwrite_edits: bool = False   # VID-016: re-analysis replaces hand-edited scene boundaries only if True


@router.post("/assets/{asset_id}/analyze")
def analyze_asset(asset_id: str, body: dict = Depends(json_body),
                  idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    a = _asset_or_404(asset_id)
    b = _parse(_Analyze, body)
    if a["status"] != "ready":
        raise L23Error(ErrorCode.INVALID_INPUT, "the asset is not ingested yet", status=409,
                       hint="Wait for the ingest job to finish.")
    rights.check_video_attestation(asset_id, "analysis", "api")
    if not b.confirm_overwrite_edits and any(x.get("user_edited") for x in store.list_scenes(asset_id)):
        raise L23Error(ErrorCode.INVALID_INPUT, "this video has hand-edited scene boundaries", status=409,
                       hint="Re-analysis would replace your edits. Send confirm_overwrite_edits=true to proceed.")
    specs = [("vs.analyze_scenes", {"scene_threshold": b.scene_threshold,
                                    "min_scene_len_frames": b.min_scene_len_frames,
                                    "confirm_overwrite_edits": b.confirm_overwrite_edits})]
    if b.vlm:
        specs.append(("vs.analyze_vlm", {"vlm_frames_per_scene": b.vlm_frames_per_scene}))
    js, extra, rep = jobs.create_jobs(specs, asset_id=asset_id, key=idempotency_key, route="POST /analyze")
    return _jobs_response(js, rep)


@router.get("/assets/{asset_id}/scenes")
def get_scenes(asset_id: str):
    _asset_or_404(asset_id)
    an = jobs.load_analysis(asset_id)
    curve = store.get_curve(an["visual_curve_id"]) if an.get("visual_curve_id") else None
    th = jobs.scene_thumbs(asset_id)
    return _w(scenes=[_scene_out(s, th) for s in store.list_scenes(asset_id)],
              visual_curve=({"sample_hz": curve.sample_hz, "values": curve.values} if curve else None),
              dialogue_regions=an.get("dialogue_regions", []), heuristic=True)


class _Scenes(_In):
    scenes: list[dict] = Field(min_length=1, max_length=2000)


_EDITABLE = {"id", "start_us", "end_us", "start_frame", "end_frame", "boundary_type"}


@router.put("/assets/{asset_id}/scenes")
def put_scenes(asset_id: str, body: dict = Depends(json_body)):
    a = _asset_or_404(asset_id)
    b = _parse(_Scenes, body)
    cur = {s["id"]: s for s in store.list_scenes(asset_id)}
    th = jobs.scene_thumbs(asset_id)
    rate = (a["fps_num"] / a["fps_den"]) if a["fps_num"] else 25.0
    items = []
    for raw in b.scenes:
        if set(raw) - _EDITABLE:
            raise _bad("scene fields not editable: " + ", ".join(sorted(set(raw) - _EDITABLE)))
        sid = raw.get("id")
        if sid is not None:
            _id(sid, "scene id")
            if sid not in cur:
                raise _nf("scene")
        base = dict(cur[sid]) if sid else {"id": store.new_id(), "schema_version": 1, "boundary_conf": 1.0,
                                           "vlm_model": "none"}
        base.update(raw)
        base.setdefault("boundary_type", "cut")
        if "start_frame" not in raw:
            base["start_frame"] = int(round(base["start_us"] * rate / 1e6))
        if "end_frame" not in raw:
            base["end_frame"] = int(round(base["end_us"] * rate / 1e6))
        base.update({"video_id": asset_id, "user_edited": True})
        if sid and sid in th:
            base["thumb_path"] = th[sid]
        items.append(base)
    items.sort(key=lambda s: s.get("start_us", 0))
    scenes = []
    prev_end = 0
    for i, s in enumerate(items):
        s["idx"] = i
        try:
            seg = SceneSegment.model_validate(s)
        except ValidationError:
            raise _bad("a scene is invalid (check start_us < end_us and integer fields)") from None
        if seg.start_us < prev_end or (a["duration_us"] and seg.end_us > a["duration_us"]):
            raise _bad("scenes must not overlap and must lie inside the video")
        prev_end = seg.end_us
        scenes.append(seg)
    out = store.replace_scenes(asset_id, scenes)
    with store.transaction() as c:
        store.audit(c, "ui", "vs.scenes.edit", asset_id, {"asset_id": asset_id, "scenes": len(out)})
    return _w(scenes=[_scene_out(s, jobs.scene_thumbs(asset_id)) for s in out])


# --- projects --------------------------------------------------------------------------------------------------
class _NewProject(_In):
    asset_id: str
    name: str = Field(min_length=1, max_length=200)
    mode: str = "emotional"
    settings: dict = Field(default_factory=dict)


def _project_view(p: dict) -> dict:
    cur = revisions.current(p["id"])
    return {**p, "revision_id": cur["revision_id"], "seq": cur["seq"], "cuesheet": cur["cuesheet"],
            "can_undo": cur["can_undo"], "can_redo": cur["can_redo"], "target_curve": cur["target_curve"]}


def _rev_out(v: dict, **extra: Any) -> dict:
    """Answer of every call that moves the revision pointer: the new revision, its cue sheet and the history flags."""
    return _w(revision_id=v["revision_id"], cuesheet=v["cuesheet"], seq=v["seq"], can_undo=v["can_undo"],
              can_redo=v["can_redo"], target_curve=v["target_curve"], **extra)


@router.post("/projects", status_code=201)
def create_project(body: dict = Depends(json_body)):
    b = _parse(_NewProject, body)
    if b.mode not in ("emotional", "scene_sync", "precision"):
        raise _bad("mode must be emotional, scene_sync or precision")
    _asset_or_404(b.asset_id)
    try:
        settings = ProjectSettings.model_validate(b.settings)
    except ValidationError:
        raise _bad("invalid fields: settings") from None
    p = revisions.create_project(b.asset_id, b.name, b.mode, settings, actor="ui")  # type: ignore[arg-type]
    return _w(project=_project_view(p))


@router.get("/projects")
def list_projects():
    return _w(items=store.list_projects())


@router.get("/projects/{project_id}")
def get_project(project_id: str):
    return _w(project=_project_view(_project_or_404(project_id)))


class _PatchProject(_In):
    mode: str


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, body: dict = Depends(json_body)):
    _project_or_404(project_id)
    b = _parse(_PatchProject, body)
    if b.mode not in ("emotional", "scene_sync", "precision"):
        raise _bad("mode must be emotional, scene_sync or precision")
    p = revisions.set_mode(project_id, b.mode, "ui")  # type: ignore[arg-type]
    return _w(project=_project_view(p))


@router.delete("/projects/{project_id}")
def delete_project(project_id: str):
    _project_or_404(project_id)
    store.soft_delete_project(project_id, "ui")
    cleanup.sweep()
    pending = 0
    for sub in ("takes", "previews", "exports", "arrangements"):  # managed outputs; revisions stay (immutable history)
        pending += cleanup.remove_tree(jobs.project_dir(project_id, sub))["pending"]
    return _w(deleted=True, pending_files=pending)


@router.get("/projects/{project_id}/cuesheet")
def get_cuesheet(project_id: str):
    _project_or_404(project_id)
    return _w(**revisions.current(project_id))


class _Draft(_In):
    prompt: str = Field(default="", max_length=2000)
    use_llm: bool = False


@router.post("/projects/{project_id}/cuesheet/draft")
async def draft(project_id: str, body: dict = Depends(json_body)):
    p = _project_or_404(project_id)
    b = _parse(_Draft, body)
    llm, llm_info = None, {}
    if b.use_llm:
        # VID-034: the app's own local prompt assistant. Rights first (nothing is started for a refused request); a missing
        # assistant / model is a typed error, never a silent deterministic draft.
        _asset_or_404(p["video_id"])
        rights.check_video_attestation(p["video_id"], "analysis", "api")
        await cue_llm.ensure_ready()
        llm = cue_llm.make_llm(b.prompt, llm_info)
    return await asyncio.to_thread(_draft_sync, project_id, p, b, llm, llm_info)


def _draft_sync(project_id: str, p: dict, b: "_Draft", llm, llm_info: dict):
    asset = _asset_or_404(p["video_id"])
    rights.check_video_attestation(p["video_id"], "analysis", "api")
    scenes = store.list_scenes(p["video_id"])
    if not scenes:
        raise _bad("analyze the asset first", hint="Run POST /assets/{id}/analyze and wait for it.")
    an = jobs.load_analysis(p["video_id"])
    curve = store.get_curve(an["visual_curve_id"]) if an.get("visual_curve_id") else None
    cur = revisions.current(project_id)
    fps = f"{asset['fps_num']}/{asset['fps_den']}" if asset["fps_num"] else ""
    sheet, report = draft_cuesheet(p["video_id"], asset["duration_us"], fps, scenes,
                                   ProjectSettings.model_validate(p["settings"]), p["mode"],
                                   curve=(curve.values if curve else ()), curve_hz=(curve.sample_hz if curve else 10),
                                   prompt=b.prompt, previous=_previous_sheet(cur), llm=llm)
    view = apply_cuesheet(project_id, cur["revision_id"], json.loads(sheet.to_json()), author="system",
                          scenes=scenes, actor="ui")
    out_report = {k: report[k] for k in ("mode", "cues", "hits", "scene_sources", "unmapped_scenes", "warnings", "llm")}
    if llm is not None:
        out_report["llm_detail"] = dict(llm_info)  # model / device / tokens / ms of the reply; empty when the call failed (fallback)
    return _rev_out(view, report=out_report)


def _previous_sheet(cur: dict):
    """The sheet being replaced by a redraft, so user-set hit classes and manual markers carry over (WP-16)."""
    from .models import CueSheet
    try:
        sheet = CueSheet.model_validate(cur.get("cuesheet") or {})
    except Exception:  # an unreadable previous sheet must not block drafting; the draft is then fresh
        return None
    return sheet if sheet.cues else None


class _Edit(_In):
    base_revision_id: str
    ops: list[dict] = Field(min_length=1, max_length=500)


@router.put("/projects/{project_id}/cuesheet")
def edit_cuesheet(project_id: str, body: dict = Depends(json_body)):
    _project_or_404(project_id)
    b = _parse(_Edit, body)
    v = revisions.edit(project_id, b.base_revision_id, b.ops, author="user", actor="ui")
    return _rev_out(v)


@router.post("/projects/{project_id}/undo")
def undo(project_id: str):
    _project_or_404(project_id)
    return _rev_out(revisions.undo(project_id, "ui"))


@router.post("/projects/{project_id}/redo")
def redo(project_id: str):
    _project_or_404(project_id)
    return _rev_out(revisions.redo(project_id, "ui"))


@router.get("/projects/{project_id}/revisions")
def list_revisions(project_id: str):
    _project_or_404(project_id)
    return _w(items=[{k: r[k] for k in ("id", "seq", "op", "author", "created_at", "parent_id")}
                     for r in store.list_revisions(project_id)], branches=revisions.branches(project_id))


@router.post("/projects/{project_id}/revisions/{revision_id}/checkout")
def checkout(project_id: str, revision_id: str):
    _project_or_404(project_id)
    return _rev_out(revisions.checkout(project_id, _id(revision_id, "revision id"), "ui"))


# --- generation ------------------------------------------------------------------------------------------------
class _Generate(_In):
    cue_ids: Optional[list[str]] = None
    scope: str = "all"
    variants: int = Field(default=1, ge=1, le=4)
    # B040: seed family of the base takes (planner.stable_seed). Default 12345 = the historical behaviour.
    base_seed: StrictInt = Field(default=12345, ge=0, le=2 ** 31 - 1)


def _gen_gate(p: dict) -> None:
    rights.check_video_attestation(p["video_id"], "generation", "api")


@router.post("/projects/{project_id}/generate")
def generate_route(project_id: str, body: dict = Depends(json_body),
                   idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    p = _project_or_404(project_id)
    b = _parse(_Generate, body)
    if b.scope not in ("all", "stale", "cues"):
        raise _bad("scope must be all, stale or cues")
    if b.scope == "cues" and not b.cue_ids:
        raise _bad("scope cues needs cue_ids")
    cue_ids = {c["id"] for c in revisions.current(project_id)["cuesheet"]["cues"]}
    if not cue_ids:
        raise _bad("the cue sheet has no cues", hint="Draft a cue sheet first.")
    if b.cue_ids and set(b.cue_ids) - cue_ids:
        raise _bad("unknown cue id")
    _gen_gate(p)
    js, _, rep = jobs.create_jobs([("vs.generate_cue", {"scope": b.scope, "cue_ids": b.cue_ids,
                                                         "variants": b.variants, "base_seed": b.base_seed})],
                                  project_id=project_id, asset_id=p["video_id"], key=idempotency_key,
                                  route="POST /generate")
    return _jobs_response(js, rep)


class _Regen(_In):
    prompt_override: Optional[str] = Field(default=None, max_length=480)
    seed: Optional[int] = Field(default=None, ge=0, le=2 ** 31 - 1)
    task: str = "text2music"
    force: bool = False


@router.post("/projects/{project_id}/cues/{cue_id}/regenerate")
def regenerate(project_id: str, cue_id: str, body: dict = Depends(json_body),
               idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    p = _project_or_404(project_id)
    b = _parse(_Regen, body)
    if b.task not in ("text2music", "repaint", "cover"):
        raise _bad("task must be text2music, repaint or cover")
    if not re.match(r"^[A-Za-z0-9_.\-]{1,64}$", cue_id) or cue_id not in {
            c["id"] for c in revisions.current(project_id)["cuesheet"]["cues"]}:
        raise _nf("cue")
    _gen_gate(p)
    js, _, rep = jobs.create_jobs([("vs.generate_cue", {"regenerate": True, "cue_id": cue_id,
                                                         "prompt_override": b.prompt_override, "seed": b.seed,
                                                         "task": b.task, "force": b.force})],
                                  project_id=project_id, asset_id=p["video_id"], key=idempotency_key,
                                  route=f"POST /cues/{cue_id}/regenerate")
    return _jobs_response(js, rep, single=True)


class _Select(_In):
    cue_id: str


@router.post("/projects/{project_id}/takes/{take_id}/select")
def select_take(project_id: str, take_id: str, body: dict = Depends(json_body)):
    _project_or_404(project_id)
    b = _parse(_Select, body)
    v = generate.select_take(project_id, b.cue_id, _id(take_id, "take id"), "ui")
    return _rev_out(v)


@router.get("/projects/{project_id}/takes")
def list_takes(project_id: str, cue_id: Optional[str] = None):
    _project_or_404(project_id)
    return _w(items=store.list_takes(project_id, cue_id))


@router.get("/projects/{project_id}/takes/{take_id}/audio")
def take_audio(project_id: str, take_id: str):
    """Take audio for the audition. Only a take row of THIS project is served, only its app-owned file (inside the
    video-score data root, a .wav), by id and never by path. Range requests are answered by FileResponse (206)."""
    p = _project_or_404(project_id)
    t = store.get_take(_id(take_id, "take id"), include_path=True)
    if t is None or t["project_id"] != project_id:
        raise _nf("take")
    rights.check_video_attestation(p["video_id"], "analysis", "api")
    path = Path(t["audio_path"])
    if path.suffix.lower() != ".wav":
        raise _nf("file")
    return _file(path, jobs.data_root(), media_type="audio/wav")


# --- render / export -------------------------------------------------------------------------------------------
class _Render(_In):
    preview: bool = True
    quality: str = "standard"


@router.post("/projects/{project_id}/render")
def render_route(project_id: str, body: dict = Depends(json_body),
                 idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    p = _project_or_404(project_id)
    b = _parse(_Render, body)
    if b.quality not in ("draft", "standard", "high"):
        raise _bad("quality must be draft, standard or high")
    rights.check_video_attestation(p["video_id"], "analysis" if b.preview else "export", "api")
    js, _, rep = jobs.create_jobs([("vs.sync_render", {"preview": b.preview, "quality": b.quality})],
                                  project_id=project_id, asset_id=p["video_id"], key=idempotency_key,
                                  route="POST /render")
    return _jobs_response(js, rep, single=True)


@router.get("/projects/{project_id}/sync-report")
def sync_report(project_id: str):
    _project_or_404(project_id)
    # newest report wins; the export's final-render report (kind sync_report) and full renders are preferred over a
    # preview of the same age. report.render says which buffer it was measured on (final | preview).
    cands = [a for a in (jobs.latest_artifact(project_id, k) for k in ("sync_report", "render", "preview")) if a]
    if not cands:
        raise _bad("no render yet", hint="Run POST /projects/{id}/render.", status=404)
    a = max(cands, key=lambda x: x["created_at"])
    return _w(artifact_id=a["id"], report=a["meta"]["sync_report"])


@router.get("/projects/{project_id}/preview")
def preview(project_id: str):
    p = _project_or_404(project_id)
    rights.check_video_attestation(p["video_id"], "analysis", "api")
    a = jobs.latest_artifact(project_id, "preview")
    if a is None:
        raise _bad("no preview yet", status=404)
    return _file(Path(a["path"]), jobs.data_root(), media_type="audio/wav")


_FORMATS = ("wav", "flac", "mp3")
_INTERCHANGE = ("json", "csv", "edl", "fcpxml", "otio")


class _Video(_In):
    mode: str = "copy_video_replace_audio"
    mix: str = "music_only"


class _Export(_In):
    formats: list[str] = Field(default_factory=list, max_length=3)
    stems: bool = False
    video: Optional[_Video] = None
    interchange: list[str] = Field(default_factory=list, max_length=5)
    ai_tag: bool = True
    accept_unresolved: Union[bool, list[str]] = False      # WP-21: explicit, audited acceptance of unresolved hits
    author: Optional[str] = Field(default=None, max_length=80)


def _arrangement_conflict(gate: dict) -> JSONResponse:
    """409 ARRANGEMENT_CONFLICT (docs/VID_ARRANGEMENT_API.md section 5). Same envelope as L23Error plus the list."""
    return JSONResponse(_w(error={"code": ErrorCode.ARRANGEMENT_CONFLICT.value,
                                  "message": "unresolved mandatory hits block export",
                                  "hint": "Correct the hits (POST /projects/{id}/hits/{hit_id}/correct), re-arrange, "
                                          "or export with accept_unresolved (audited)."},
                           arrangement_id=gate.get("arrangement_id"),
                           unresolved_mandatory=gate["unresolved_mandatory"]),
                        status_code=HTTP_STATUS[ErrorCode.ARRANGEMENT_CONFLICT])


@router.post("/projects/{project_id}/export")
def export_route(project_id: str, body: dict = Depends(json_body),
                 idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    p = _project_or_404(project_id)
    b = _parse(_Export, body)
    if set(b.formats) - set(_FORMATS) or set(b.interchange) - set(_INTERCHANGE):
        raise _bad(f"formats must be in {_FORMATS}; interchange in {_INTERCHANGE}")
    if b.video and (b.video.mode not in ("copy_video_replace_audio", "reencode")
                    or b.video.mix not in ("music_only", "dialogue_plus_music")):
        raise _bad("invalid video options")
    if not (b.formats or b.stems or b.video or b.interchange):
        raise _bad("nothing to export")
    if b.video and b.video.mode == "reencode":
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, "re-encode export is deferred in this build",
                       hint="Use copy_video_replace_audio.")
    rights.check_video_attestation(p["video_id"], "export", "api")  # RIGHTS_REQUIRED -> nothing queued
    from .arrange import report as arr_report
    gate = arr_report.export_gate(project_id)
    if gate["blocked"]:
        ids = {u["hit_id"] for u in gate["unresolved_mandatory"]}
        acc = b.accept_unresolved
        if not (acc is True or (isinstance(acc, list) and ids <= set(acc))):
            return _arrangement_conflict(gate)      # nothing queued
    js, _, rep = jobs.create_jobs([("vs.export", b.model_dump())], project_id=project_id, asset_id=p["video_id"],
                                  key=idempotency_key, route="POST /export")
    return _jobs_response(js, rep, single=True)


# --- arrangement (WP-19/21, docs/VID_ARRANGEMENT_API.md) --------------------------------------------------------
class _GpuBudget(_In):
    max_calls: Optional[int] = Field(default=None, ge=0, le=200)
    max_wall_s: Optional[float] = Field(default=None, ge=0, le=7200)


class _Arrange(_In):
    generate: str = "missing"            # missing | all | none
    accents: bool = False                # Scene Sync accent toggle (Precision: always on; Emotional: never)
    ai_accents: bool = False             # AI-sliced accent one-shots before synthetic (explicit opt-in, 1 GPU call)
    repaint: bool = False                # Scene Sync: allow REPAINT (Precision: always in the ladder)
    require_feasible: bool = False       # 409 when preflight has blocking conflicts (nothing queued)
    seed: int = Field(default=12345, ge=0, le=2 ** 31 - 1)   # repaint/accent seed base (unchanged)
    base_seed: StrictInt = Field(default=12345, ge=0, le=2 ** 31 - 1)  # B040: base takes' seed family
    gpu_budget: Optional[_GpuBudget] = None
    # owner dense-cut treatment per cluster id (arrange/cluster.py); unknown ids are reported, never applied
    cluster_treatments: Optional[dict[str, Literal["INDIVIDUAL_ACCENTS", "CONTINUOUS_PHRASE"]]] = None


def _preflight(p: dict) -> dict:
    from .arrange.arranger import _fps_of, preflight_project
    from .models import CueSheet
    sheet = CueSheet.model_validate(revisions.current(p["id"])["cuesheet"])
    if not sheet.cues:
        raise _bad("the cue sheet has no cues", hint="Draft a cue sheet first.")
    asset = store.get_video_asset(p["video_id"])
    from . import scoring_config as sc
    with sc.extended_stretch(sc.extended_requested(p["mode"], p["settings"])):
        pre = preflight_project(sheet, ProjectSettings.model_validate(p["settings"]), p["mode"], _fps_of(sheet, asset),
                                store.list_scenes(p["video_id"]))
    return {"ok_for_gpu": pre["ok_for_gpu"], "cues": pre["cues"], "blocking_conflicts": pre["blocking_conflicts"],
            "conflicts": pre["conflicts"]}


@router.post("/projects/{project_id}/arrangement/plan")
def arrangement_plan(project_id: str):
    """CPU-only preflight (grid plans + typed conflicts with alternatives). No job, no GPU."""
    p = _project_or_404(project_id)
    return _w(preflight=_preflight(p))


@router.post("/projects/{project_id}/arrange")
def arrange_route(project_id: str, body: dict = Depends(json_body),
                  idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    p = _project_or_404(project_id)
    b = _parse(_Arrange, body)
    if b.generate not in ("missing", "all", "none"):
        raise _bad("generate must be missing, all or none")
    _gen_gate(p)                                          # RIGHTS_REQUIRED -> nothing queued
    pre = _preflight(p)
    if b.require_feasible and not pre["ok_for_gpu"]:
        return JSONResponse(_w(error={"code": ErrorCode.ARRANGEMENT_CONFLICT.value,
                                      "message": "preflight has blocking conflicts",
                                      "hint": "Apply an alternative or clear require_feasible."},
                               preflight=pre), status_code=HTTP_STATUS[ErrorCode.ARRANGEMENT_CONFLICT])
    params = b.model_dump()
    params["gpu_budget"] = {k: v for k, v in (params.get("gpu_budget") or {}).items() if v is not None}
    js, _, rep = jobs.create_jobs([("vs.arrange", params)], project_id=project_id, asset_id=p["video_id"],
                                  key=idempotency_key, route="POST /arrange")
    return _jobs_response(js, rep, single=True, extra={"preflight": pre})


@router.get("/projects/{project_id}/arrangement")
def get_arrangement(project_id: str, arrangement_id: Optional[str] = None):
    _project_or_404(project_id)
    from .arrange import report as arr_report
    if arrangement_id:
        rec = arr_report.get_record(_id(arrangement_id, "arrangement id"))
        if rec is None or rec["project_id"] != project_id:
            raise _nf("arrangement")
    else:
        rec = arr_report.latest_record(project_id)
    if rec is None:
        raise _bad("no arrangement yet", hint="Run POST /projects/{id}/arrange.", status=404)
    return _w(arrangement=arr_report.api_view(rec), export_gate=arr_report.export_gate(project_id))


@router.get("/projects/{project_id}/arrangement/accents/audio")
def arrangement_accents_audio(project_id: str):
    """The accent stem (labelled layer) of the current arrangement, by id, never by path."""
    p = _project_or_404(project_id)
    from .arrange import report as arr_report
    rec = arr_report.current_record(project_id, include_dir=True)
    if rec is None:
        raise _bad("no current arrangement", status=404)
    rights.check_video_attestation(p["video_id"], "analysis", "api")
    path = Path(rec["dir"]) / "accents.wav"
    if not path.is_file():
        raise _nf("accent stem")
    return _file(path, jobs.data_root(), media_type="audio/wav")


class _Correct(_In):
    strategy: str = "auto"               # auto | warp | bar_edit | accent | repaint


@router.post("/projects/{project_id}/hits/{hit_id}/correct")
def correct_hit(project_id: str, hit_id: str, body: dict = Depends(json_body),
                idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    from .arrange import report as arr_report
    from .arrange.arranger import STRATEGIES
    p = _project_or_404(project_id)
    b = _parse(_Correct, body)
    if b.strategy not in STRATEGIES:
        raise _bad(f"strategy must be one of {STRATEGIES}")
    if not re.match(r"^[A-Za-z0-9_.\-]{1,64}$", hit_id):
        raise _nf("hit")
    hits = {h["id"]: h for h in revisions.current(project_id)["cuesheet"]["hit_points"]}
    if hit_id not in hits:
        raise _nf("hit")
    if p["mode"] == "emotional" and b.strategy not in ("auto", "warp"):
        raise _bad("Emotional mode allows only warp (arc targeting); accents, bar edits and repaint are disabled",
                   hint="Switch to Scene Sync or Precision.")
    _gen_gate(p)
    if arr_report.current_record(project_id) is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "no arrangement verified on the current revision", status=409,
                       hint="Run POST /projects/{id}/arrange first.")
    js, _, rep = jobs.create_jobs([("vs.correct_hit", {"hit_id": hit_id, "strategy": b.strategy})],
                                  project_id=project_id, asset_id=p["video_id"], key=idempotency_key,
                                  route=f"POST /hits/{hit_id}/correct")
    return _jobs_response(js, rep, single=True)


@router.get("/exports/{artifact_id}/download")
def download_export(artifact_id: str):
    a = jobs.get_artifact(_id(artifact_id, "artifact id"), include_path=True)
    if a is None or a["kind"] in ("preview",):
        raise _nf("artifact")
    if a["asset_id"]:
        rights.check_video_attestation(a["asset_id"], "export", "api")
    return _file(Path(a["path"]), jobs.data_root(), filename=re.sub(r"[^A-Za-z0-9._-]", "_", a["name"]))


# --- jobs ------------------------------------------------------------------------------------------------------
@router.get("/jobs")
def list_jobs(project_id: Optional[str] = None, asset_id: Optional[str] = None,
              limit: int = Query(100, ge=1, le=500)):
    if project_id:
        _id(project_id)
    if asset_id:
        _id(asset_id)
    return _w(items=[_job_out(j) for j in jobs.list_jobs(project_id, asset_id, limit)])


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    j = jobs.get_job(_id(job_id, "job id"))
    if j is None:
        raise _nf("job")
    return _w(job=_job_out(j))


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return _w(job=_job_out(jobs.cancel(_id(job_id, "job id"))))
