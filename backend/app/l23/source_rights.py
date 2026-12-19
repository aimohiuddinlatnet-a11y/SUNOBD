"""Source-rights attestation for audio the user brings in (audit D-002/REF-010, E-06).

A job that takes uploaded or external source audio (reference, cover, repaint, lego, complete, extract, a Continue
from an uploaded track), and stems/exports of a non-generated track, need a rights record:

* ``{"basis": "own_generated", "track_id": N}``: N is a track this app generated. Verified server-side; recorded as
  'own_generated'. A track that was uploaded cannot claim this.
* ``{"basis": "attested", "attested": true, "holder": "<who holds the rights>"}``: the user states they hold the
  rights or a licence to use the audio for this purpose. Recorded with the audio sha256 in the audit log. This is a
  self-attestation (the app cannot verify a third party's rights); it is logged, hash-chained and enforced.

Jobs carry the declaration in ``request["source_rights"]`` (stripped before the engine call, like voice_profile_id).
Tracks are attested once through POST /api/l23/source-rights {track_id, holder, attested: true[, expires_at]}; stems and
downloads of a non-generated track then pass and are audit-logged.

WP-03 additions (docs/AUTHORIZATION_ENFORCEMENT.md): attestations may expire (``expires_at``) and be revoked
(``revoke_track``); both are re-checked at submit AND at job start; a revoke cancels dependent queued/running jobs
(router). A declaration for track A cannot cover source track B (mismatch). Path-in-body audio inputs are refused.
Routes that are not jobs call ``require_source_rights`` / ``require_for_request`` (one reusable gate, audited).
Error codes (stable): RIGHTS_REQUIRED = missing / not trusted / mismatch / path-in-body, CONSENT_REVOKED = revoked or
expired (same convention as voice consents). Both are HTTP 403.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from .. import db
from . import store, trust
from .errors import ErrorCode, L23Error

SOURCE_TASKS = frozenset({"cover", "repaint", "lego", "complete", "extract"})
BASES = ("own_generated", "attested")
DECL_HEADER = "X-L23-Source-Rights"  # JSON declaration for routes that are not jobs (same shape as request.source_rights)
ACTOR_HEADER = "X-L23-Actor"  # 'mcp' = the MCP server; it can never attest (even if it somehow held the session secret)
MAX_DECL_BYTES = 4000
# Audio inputs given as a server-side path / URL / file name in a request body are refused: the only audio inputs are
# uploaded bytes (checked, hashed, declared) and library track ids (looked up server-side).
PATH_KEYS = frozenset({
    "src_audio_path", "reference_audio_path", "ref_audio_path", "ctx_audio_path", "context_audio_path", "audio_path",
    "audio_file", "audio_url", "init_audio", "init_audio_path", "source_audio", "source_audio_path", "input_audio",
    "input_audio_path", "reference_audio", "ref_audio", "src_audio", "ctx_audio", "context_audio", "guide_audio_path",
    "vocal_path", "voice_path", "reference_url", "source_path", "input_path", "file_path", "wav_path", "audio_dir",
    "dataset_path"})
SOURCE_MODES = frozenset({"a2a", "inpaint", "audio2audio", "cover", "repaint", "extract", "lego", "complete"})
_tbl_for: Optional[int] = None


def _conn():
    global _tbl_for
    c = store.conn()
    if _tbl_for != id(c) or c.execute("SELECT 1 FROM sqlite_master WHERE name='source_rights'").fetchone() is None:
        with db._lock:
            c.execute("""CREATE TABLE IF NOT EXISTS source_rights (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, basis TEXT NOT NULL,
                track_id INTEGER, job_id INTEGER, sha256 TEXT, holder TEXT, action TEXT NOT NULL, expires_at TEXT)""")
            if "expires_at" not in {r[1] for r in c.execute("PRAGMA table_info(source_rights)")}:  # older databases
                c.execute("ALTER TABLE source_rights ADD COLUMN expires_at TEXT")
            c.execute("CREATE INDEX IF NOT EXISTS idx_source_rights_track ON source_rights(track_id)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_source_rights_sha ON source_rights(sha256)")
            c.commit()
        _tbl_for = id(c)
    return c


def track_origin(row) -> str:
    """'own_generated' for engine output, 'external' for an uploaded file, 'project_mix' for editor exports."""
    model = row["model"]
    if model == "upload":
        return "external"
    if model == "editor":
        return "project_mix"
    return "own_generated"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _int(v: Any) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def source_track_ids(request: dict, save: Optional[dict] = None) -> list[int]:
    """Library tracks a job builds on: continue_from, cover_of (request or save) and retake.track_id."""
    out: list[int] = []
    for v in (request.get("continue_from"), request.get("cover_of"), (save or {}).get("cover_of"),
              (request.get("retake") or {}).get("track_id") if isinstance(request.get("retake"), dict) else None):
        try:
            t = _int(v) if _int(v) is not None else (int(str(v).strip()) if isinstance(v, str) and v.strip().isdigit() else None)
        except (TypeError, ValueError):
            t = None
        if t is not None and t not in out:
            out.append(t)
    return out


def needs_source_rights(request: dict, has_audio: bool, save: Optional[dict] = None) -> bool:
    task = str(request.get("task_type") or "").lower()
    mode = str(request.get("task") or request.get("mode") or "").lower()
    return bool(has_audio or task in SOURCE_TASKS or mode in SOURCE_MODES or request.get("continue_from") is not None
                or source_track_ids(request, save))


def _bad(msg: str, code: ErrorCode = ErrorCode.RIGHTS_REQUIRED) -> L23Error:
    return L23Error(code, msg, hint='Add request.source_rights: {"basis":"own_generated","track_id":N} for a track '
                    'made in this app, or {"basis":"attested","attested":true,"holder":"..."} for audio you hold '
                    "the rights to.", status=403 if code in (ErrorCode.RIGHTS_REQUIRED, ErrorCode.CONSENT_REVOKED)
                    else 400)


def _revoked(msg: str) -> L23Error:
    return L23Error(ErrorCode.CONSENT_REVOKED, msg, hint="The rights attestation was revoked or has expired; attest "
                    "the audio again from the desktop app.", status=403)


def reject_path_inputs(obj: Any, where: str = "request", depth: int = 0) -> None:
    """Raise RIGHTS_REQUIRED when a body names a server path / URL for audio (path-in-body bypass)."""
    if depth > 5:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in PATH_KEYS and v not in (None, "", False, [], {}):
                raise _bad(f"{where}.{k}: audio cannot be given as a path or URL; upload it or use a library track id")
            reject_path_inputs(v, f"{where}.{k}", depth + 1)
    elif isinstance(obj, list):
        for v in obj[:200]:
            reject_path_inputs(v, where, depth + 1)


def _expiry(value: Any, what: str = "expires_at") -> Optional[datetime]:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise _bad(f"{what} must be an ISO-8601 time", ErrorCode.INVALID_INPUT)
    try:
        dt = store.parse_ts(value.strip())
    except ValueError:
        raise _bad(f"{what} must be an ISO-8601 time", ErrorCode.INVALID_INPUT) from None
    return dt


def _state_of(col: str, value: Any, now: Optional[datetime] = None) -> dict:
    """Latest attestation record for a track id (col='track_id') or an audio sha256 (col='sha256'):
    state = none | valid | expired | revoked. The newest record wins, so a later attestation re-enables."""
    with db._lock:
        # rows derived from a track's own record ("(track attestation)") only log a use; they never attest
        r = _conn().execute(f"SELECT * FROM source_rights WHERE {col}=? AND basis IN ('attested','revoked') "
                            "AND COALESCE(holder,'')<>'(track attestation)' ORDER BY id DESC LIMIT 1", (value,)).fetchone()
    if r is None:
        return {"state": "none"}
    if r["basis"] == "revoked":
        return {"state": "revoked", "at": r["created_at"], "holder": r["holder"]}
    exp = store.parse_ts(r["expires_at"]) if r["expires_at"] else None
    if exp is not None and exp <= (now or _now()):
        return {"state": "expired", "expires_at": r["expires_at"], "holder": r["holder"]}
    return {"state": "valid", "holder": r["holder"], "expires_at": r["expires_at"], "id": r["id"]}


def revoked_since(sha256: str, since_iso: Optional[str]) -> bool:
    """True when a revocation of this audio hash (POST /api/l23/source-rights/revoke {sha256}) was recorded AFTER
    ``since_iso`` (an attestation's creation time). Lets other attestation stores (video score, style profiles) honour
    the shared revocation without one asset's revocation touching another's later attestation."""
    if not sha256 or not since_iso:
        return False
    with db._lock:
        r = _conn().execute("SELECT created_at FROM source_rights WHERE sha256=? AND basis='revoked' "
                            "ORDER BY id DESC LIMIT 1", (sha256,)).fetchone()
    if r is None:
        return False
    return store.parse_ts(r["created_at"]) > store.parse_ts(since_iso)


def track_state(track_id: int, now: Optional[datetime] = None) -> dict:
    return _state_of("track_id", track_id, now)


def sha_state(sha256: str, now: Optional[datetime] = None) -> dict:
    return _state_of("sha256", sha256, now)


def _track_attested(track_id: int) -> bool:
    return track_state(track_id)["state"] == "valid"


def _require_track_usable(row, now: Optional[datetime] = None) -> str:
    """Own-generated and editor tracks pass; an uploaded track needs a valid (not missing / expired / revoked)
    attestation. Returns the basis ('own_generated' | 'project_mix' | 'attested'). Raises, never audits."""
    origin = track_origin(row)
    if origin != "external":
        return "own_generated" if origin == "own_generated" else "project_mix"
    st = track_state(int(row["id"]), now)
    if st["state"] == "valid":
        return "attested"
    if st["state"] in ("revoked", "expired"):
        raise _revoked(f"the rights attestation for track {row['id']} was {st['state']}")
    raise _bad(f"track {row['id']} is an uploaded file with no source-rights attestation")


def require_track_usable_dry(row, now: Optional[datetime] = None) -> str:
    """Public, side-effect-free form of the library-track rights check (no audit record): for dry runs such as export-check."""
    return _require_track_usable(row, now)


def _validate_attested(decl: dict, trusted: bool, now: datetime, expected_holder: Optional[str] = None) -> dict:
    if not trusted:  # an attestation is a statement by the person at the desktop UI; MCP / bare API clients cannot make it
        raise _bad("a rights attestation can only be made from the trusted desktop UI (per-session header missing)")
    holder = decl.get("holder")
    if decl.get("attested") is not True or not isinstance(holder, str) or not holder.strip() or len(holder) > 200:
        raise _bad("an attestation needs attested=true and a non-empty holder (who holds the rights)")
    exp = _expiry(decl.get("expires_at"))
    if exp is not None and exp <= now:
        raise _revoked("the rights attestation has expired")
    if expected_holder is not None and holder.strip().casefold() != expected_holder.strip().casefold():
        raise _bad("the declared rights holder does not match the holder on record")
    tid = decl.get("track_id")
    tid = tid if isinstance(tid, int) and not isinstance(tid, bool) else None
    if tid is not None:  # an attestation tied to a track is void once that track's attestation was revoked / expired
        st = track_state(tid, now)
        if st["state"] in ("revoked", "expired"):
            raise _revoked(f"the rights attestation for track {tid} was {st['state']}")
    return {"basis": "attested", "holder": holder.strip(), "track_id": tid,
            "expires_at": exp.isoformat() if exp is not None else None}


def _validate_decl(decl: Any, trusted: bool, sources: list[int], now: datetime,
                   expected_holder: Optional[str] = None) -> dict:
    if not isinstance(decl, dict) or decl.get("basis") not in BASES:
        raise _bad(f"source_rights.basis must be one of {list(BASES)}", ErrorCode.INVALID_INPUT)
    tid = decl.get("track_id")
    tid = tid if isinstance(tid, int) and not isinstance(tid, bool) else None
    if sources and tid is not None and tid not in sources:  # a declaration for track A cannot cover source track B
        raise _bad(f"the declaration is for track {tid} but the job uses track {sources[0]} (rights mismatch)")
    if decl["basis"] == "own_generated":
        if tid is None:
            raise _bad("source_rights.track_id (a track made in this app) is required", ErrorCode.INVALID_INPUT)
        row = db.get_track(tid)
        if row is None:
            raise _bad(f"track {tid} does not exist", ErrorCode.INVALID_INPUT)
        if track_origin(row) != "own_generated":
            raise _bad(f"track {tid} is an uploaded/external file; it cannot be declared own_generated")
        for s in sources:  # own_generated covers exactly its own track: other (uploaded) source tracks need their own proof
            if s != tid:
                srow = db.get_track(s)
                if srow is not None:
                    _require_track_usable(srow, now)
        return {"basis": "own_generated", "track_id": tid}
    return _validate_attested(decl, trusted, now, expected_holder)


_EXT_HASH_CACHE: dict[tuple, str] = {}


def _file_sha256(path: str) -> Optional[str]:
    import hashlib
    import os
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_size, int(st.st_mtime_ns))
    if key not in _EXT_HASH_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _EXT_HASH_CACHE[key] = h.hexdigest()
    return _EXT_HASH_CACHE[key]


_PCM_CACHE: dict[tuple, Optional[str]] = {}


def _pcm_sha256(src: Any) -> Optional[str]:
    """sha256 of the decoded 16-bit samples (container-independent); None when it cannot be decoded. Lossy re-encodes
    (mp3) change the samples and are NOT detected - documented limit."""
    import hashlib
    import io
    import os
    try:
        import numpy as np
        import soundfile as sf
        if isinstance(src, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(bytes(src)), dtype="int16", always_2d=True)
            key = None
        else:
            st = os.stat(src)
            key = (str(src), st.st_size, int(st.st_mtime_ns))
            if key in _PCM_CACHE:
                return _PCM_CACHE[key]
            data, sr = sf.read(str(src), dtype="int16", always_2d=True)
        val = hashlib.sha256(np.ascontiguousarray(data).tobytes() + str(sr).encode()).hexdigest()
    except Exception:  # noqa: BLE001 - undecodable input: fall back to the byte check only
        val, key = None, (None if isinstance(src, (bytes, bytearray)) else locals().get("key"))
    if key is not None:
        _PCM_CACHE[key] = val
    return val


def refuse_own_claim_on_library_upload(decl: Any, audio: Optional[bytes]) -> None:
    """Risk 3 (partial hardening). A job that sends an audio blob together with ``own_generated`` cannot be byte-verified
    (the UI may send a trimmed / re-encoded render). What IS checked: a blob that is byte-identical to a file the user
    UPLOADED into the library (an external track) can never claim to be own-generated. Novel foreign audio that is not in
    the library still cannot be detected here (documented residual risk)."""
    if not audio or not isinstance(decl, dict) or decl.get("basis") != "own_generated":
        return
    import hashlib
    sha = hashlib.sha256(audio).hexdigest()
    pcm = _pcm_sha256(audio)  # WP8: a re-encoded copy (WAV <-> FLAC, other header) carries the same decoded samples
    with db._lock:
        rows = db.get_db().execute("SELECT id, audio_path FROM tracks WHERE model = 'upload'").fetchall()
    for r in rows:
        if r["audio_path"] and (_file_sha256(r["audio_path"]) == sha or (pcm and _pcm_sha256(r["audio_path"]) == pcm)):
            raise _bad(f"this audio is the uploaded library file of track {r['id']}; it cannot be declared own_generated "
                       "(attest it instead)")
    # SYS-007: a lossy re-encode (mp3 / ogg) or trim of an uploaded file has other samples; a perceptual fingerprint still matches it
    from . import audio_fp
    for r in rows:
        if not r["audio_path"]:
            continue
        ber = audio_fp.best_match(audio, r["audio_path"])
        if ber is not None and ber <= audio_fp.MATCH_BER:
            raise _bad(f"this audio matches the uploaded library file of track {r['id']} (perceptual match, bit-error {ber:.2f}); "
                       "it cannot be declared own_generated (attest it instead)")


def resolve(request: dict, has_audio: bool, trusted: bool = True, save: Optional[dict] = None,
            now: Optional[datetime] = None) -> Optional[dict]:
    """Validate the declaration of a source-taking job. None when the job takes no source. Raises L23Error.
    Used at submit (trusted = the UI-session header) and again at job start (expiry / revocation re-checked)."""
    now = now or _now()
    reject_path_inputs(request)
    if not needs_source_rights(request, has_audio, save):
        return None
    decl = request.get("source_rights")
    sources = source_track_ids(request, save)
    if decl is None and sources and not has_audio:  # derive from the records of the library track(s)
        rec: Optional[dict] = None
        for tid in sources:
            row = db.get_track(tid)
            if row is None:
                continue  # unknown track: the engine runner fails the job with its own clear message
            basis = _require_track_usable(row, now)
            if rec is None:
                rec = ({"basis": "own_generated", "track_id": tid} if basis in ("own_generated", "project_mix") else
                       {"basis": "attested", "holder": "(track attestation)", "track_id": tid})
        return rec  # None when none of the tracks exists
    if decl is None:
        raise _bad("this job uses source audio: a source-rights declaration is required")
    return _validate_decl(decl, trusted, sources, now)


def record(rec: dict, action: str, job_id: Optional[int] = None, sha256: Optional[str] = None,
           actor: str = "queue") -> int:
    """Persist the rights record and append it to the audit chain. Returns the audit event id."""
    with db._lock:
        c = _conn()
        c.execute("INSERT INTO source_rights (created_at, basis, track_id, job_id, sha256, holder, action, expires_at) "
                  "VALUES (?,?,?,?,?,?,?,?)", (store.now_iso(), rec["basis"], rec.get("track_id"), job_id, sha256,
                                               rec.get("holder"), action, rec.get("expires_at")))
        c.commit()
    details = {"basis": rec["basis"], "track_id": rec.get("track_id"), "job_id": job_id, "sha256": sha256,
               "holder": rec.get("holder"), "action": action, "expires_at": rec.get("expires_at")}
    return store.append_audit(actor, "source.rights_recorded", f"track:{rec.get('track_id')}" if rec.get("track_id")
                              else f"job:{job_id}", details)


def job_recorded(job_id: int) -> bool:
    with db._lock:
        return _conn().execute("SELECT 1 FROM source_rights WHERE job_id=? LIMIT 1", (job_id,)).fetchone() is not None


def attest_track(track_id: int, holder: str, actor: str = "ui", expires_at: Optional[str] = None) -> dict:
    row = db.get_track(track_id)
    if row is None:
        raise L23Error(ErrorCode.INVALID_INPUT, f"track {track_id} not found", status=404)
    if not isinstance(holder, str) or not holder.strip() or len(holder) > 200:
        raise _bad("holder (who holds the rights) is required")
    exp = _expiry(expires_at)
    if exp is not None and exp <= _now():
        raise _bad("expires_at must be in the future", ErrorCode.INVALID_INPUT)
    rec = {"basis": "attested", "holder": holder.strip(), "track_id": track_id,
           "expires_at": exp.isoformat() if exp is not None else None}
    record(rec, "attest_track", actor=actor)
    return {"track_id": track_id, "basis": "attested", "origin": track_origin(row), "expires_at": rec["expires_at"]}


def _dependent_job_ids(track_id: int) -> list[int]:
    t = int(track_id)
    with db._lock:
        c = db.get_db()
        rows = c.execute(
            "SELECT id FROM jobs WHERE status IN ('queued','running') AND ("
            " json_extract(request_json,'$.continue_from')=? OR json_extract(request_json,'$.cover_of')=? OR"
            " json_extract(request_json,'$.retake.track_id')=? OR json_extract(request_json,'$.source_rights.track_id')=? OR"
            " json_extract(save_json,'$.cover_of')=?) ORDER BY id", (t, t, t, t, t)).fetchall()
    return [int(r["id"]) for r in rows]


def revoke_track(track_id: int, actor: str = "ui") -> dict:
    """Revoke the attestation of an uploaded track. Later stems / downloads / jobs / starts are refused at once;
    returns the queued/running generation jobs that depend on it (the router cancels them). Audited."""
    row = db.get_track(track_id)
    if row is None:
        raise L23Error(ErrorCode.INVALID_INPUT, f"track {track_id} not found", status=404)
    if track_origin(row) != "external":
        raise L23Error(ErrorCode.INVALID_INPUT, "only the attestation of an uploaded track can be revoked", status=400)
    jobs = _dependent_job_ids(track_id)
    record({"basis": "revoked", "track_id": track_id, "holder": None}, "revoke_track", actor=actor)
    store.append_audit(actor, "source.revoked", f"track:{track_id}", {"track_id": track_id, "jobs_to_cancel": jobs})
    return {"track_id": track_id, "revoked": True, "jobs_to_cancel": jobs}


def revoke_audio(sha256: str, actor: str = "ui") -> dict:
    """Revoke the attestation of an uploaded file known only by its sha256 (a proxy upload, a voice guide recording)."""
    if not isinstance(sha256, str) or len(sha256) != 64 or any(ch not in "0123456789abcdef" for ch in sha256.lower()):
        raise L23Error(ErrorCode.INVALID_INPUT, "sha256 must be 64 hex characters", status=400)
    record({"basis": "revoked", "holder": None}, "revoke_audio", sha256=sha256.lower(), actor=actor)
    store.append_audit(actor, "source.revoked", f"sha256:{sha256.lower()[:16]}", {"sha256": sha256.lower()})
    return {"sha256": sha256.lower(), "revoked": True}


def gate_track(row, action: str, actor: str = "ui", now: Optional[datetime] = None) -> dict:
    """Stems / export of a track. Generated tracks pass (recorded 'own_generated'); an uploaded track needs a valid
    attestation first (POST /api/l23/source-rights): missing -> RIGHTS_REQUIRED, expired / revoked -> CONSENT_REVOKED
    (HTTP 403 both); editor mixes are recorded as 'project_mix'. Denials and passes are audited."""
    tid = int(row["id"])
    try:
        basis = _require_track_usable(row, now)
    except L23Error as exc:
        store.append_audit(actor, "source.blocked", f"track:{tid}", {"action": action, "origin": track_origin(row),
                                                                      "code": exc.code.value, "reason": exc.message})
        raise
    store.append_audit(actor, "source.gate_passed", f"track:{tid}", {"action": action, "basis": basis})
    return {"track_id": tid, "basis": basis}


# ---------------------------------------------------------------- reusable gate for routes that are not jobs
def file_sha256(fileobj) -> str:
    """sha256 of an uploaded file object (position restored); for the audit record of an upload."""
    import hashlib
    h = hashlib.sha256()
    pos = fileobj.tell()
    fileobj.seek(0)
    for chunk in iter(lambda: fileobj.read(1 << 20), b""):
        h.update(chunk)
    fileobj.seek(pos)
    return h.hexdigest()


def actor_of(headers) -> str:
    return "mcp" if (headers.get(ACTOR_HEADER) or headers.get(ACTOR_HEADER.lower()) or "").strip().lower() == "mcp" else "ui"


def is_trusted_request(headers) -> bool:
    """The per-session UI secret AND not the MCP actor (the MCP server can never attest, whatever it sends)."""
    secret = headers.get(trust.UI_SESSION_HEADER) or headers.get(trust.UI_SESSION_HEADER.lower())
    return actor_of(headers) != "mcp" and trust.is_trusted(secret)


def refuse_mcp(actor_header: Optional[str], what: str) -> None:
    """MCP may not bring audio into the library (it could not attest it, and a saved track counts as generated)."""
    if (actor_header or "").strip().lower() == "mcp":
        store.append_audit("mcp", "source.blocked", what, {"kind": what, "reason": "mcp actor"})
        raise _bad(f"{what} is not available over MCP: audio can only be brought in from the desktop app")


def declaration_from_headers(headers) -> Optional[dict]:
    raw = headers.get(DECL_HEADER) or headers.get(DECL_HEADER.lower())
    if raw is None or not raw.strip():
        return None
    if len(raw) > MAX_DECL_BYTES:
        raise _bad(f"{DECL_HEADER} is too large", ErrorCode.INVALID_INPUT)
    try:
        d = json.loads(raw)
    except ValueError:
        raise _bad(f"{DECL_HEADER} must be a JSON object", ErrorCode.INVALID_INPUT) from None
    if not isinstance(d, dict):
        raise _bad(f"{DECL_HEADER} must be a JSON object", ErrorCode.INVALID_INPUT)
    return d


def require_source_rights(decl: Any, *, kind: str, trusted: bool, actor: str = "ui", track_id: Optional[int] = None,
                          sha256: Optional[str] = None, expected_holder: Optional[str] = None,
                          now: Optional[datetime] = None, record_it: bool = True) -> dict:
    """The one reusable gate (mashup, voice, proxy routes, ...). `decl` is a source_rights declaration (or None),
    `kind` names the use ('stable_audio_context', 'mashup', ...) for the audit, `track_id` the library track the
    audio comes from (a declaration for another track is a mismatch), `trusted` whether the caller holds the
    UI-session secret. Returns the validated record (and persists + audits it when record_it). Raises L23Error 403:
    RIGHTS_REQUIRED (missing / untrusted / mismatch / path) or CONSENT_REVOKED (expired / revoked). Denials are audited."""
    now = now or _now()
    try:
        sources = [track_id] if track_id is not None else []
        if decl is None and track_id is not None:
            row = db.get_track(track_id)
            if row is None:
                raise _bad(f"track {track_id} does not exist", ErrorCode.INVALID_INPUT)
            basis = _require_track_usable(row, now)
            rec = ({"basis": "own_generated", "track_id": track_id} if basis != "attested" else
                   {"basis": "attested", "holder": "(track attestation)", "track_id": track_id})
        elif decl is None:
            raise _bad(f"{kind}: a source-rights declaration is required ({DECL_HEADER} header)")
        else:
            rec = _validate_decl(decl, trusted, sources, now, expected_holder)
        if sha256:
            st = sha_state(sha256, now)
            if st["state"] in ("revoked", "expired"):
                raise _revoked(f"the rights attestation for this audio was {st['state']}")
    except L23Error as exc:
        store.append_audit(actor, "source.blocked", f"{kind}", {"kind": kind, "track_id": track_id, "code": exc.code.value,
                                                                "reason": exc.message, "sha256": sha256})
        raise
    if record_it:
        record(rec, kind, sha256=sha256, actor=actor)
    return rec


def require_for_request(request, *, kind: str, track_id: Optional[int] = None, sha256: Optional[str] = None,
                        decl: Any = None, expected_holder: Optional[str] = None, record_it: bool = True) -> dict:
    """require_source_rights for a Starlette/FastAPI Request: reads the declaration from the X-L23-Source-Rights
    header (unless `decl` is given), trust from X-L23-UI-Session and the actor from X-L23-Actor."""
    h = request.headers
    actor = actor_of(h)
    try:
        d = decl if decl is not None else declaration_from_headers(h)
        reject_path_inputs(d or {}, "declaration")
    except L23Error as exc:
        store.append_audit(actor, "source.blocked", kind, {"kind": kind, "code": exc.code.value, "reason": exc.message})
        raise
    return require_source_rights(d, kind=kind, trusted=is_trusted_request(h), actor=actor, track_id=track_id,
                                 sha256=sha256, expected_holder=expected_holder, record_it=record_it)
