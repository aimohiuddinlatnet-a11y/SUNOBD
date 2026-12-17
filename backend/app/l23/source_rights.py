"""Source-rights attestation for audio the user brings in (audit D-002/REF-010, E-06).

A job that takes uploaded or external source audio (reference, cover, repaint, lego, complete, extract, a Continue
from an uploaded track), and stems/exports of a non-generated track, need a rights record:

* ``{"basis": "own_generated", "track_id": N}``: N is a track this app generated. Verified server-side; recorded as
  'own_generated'. A track that was uploaded cannot claim this.
* ``{"basis": "attested", "attested": true, "holder": "<who holds the rights>"}``: the user states they hold the
  rights or a licence to use the audio for this purpose. Recorded with the audio sha256 in the audit log. This is a
  self-attestation (the app cannot verify a third party's rights); it is logged, hash-chained and enforced.

Jobs carry the declaration in ``request["source_rights"]`` (stripped before the engine call, like voice_profile_id).
Tracks are attested once through POST /api/l23/source-rights {track_id, holder, attested: true}; stems and
downloads of a non-generated track then pass and are audit-logged.
"""
from __future__ import annotations

from typing import Any, Optional

from .. import db
from . import store
from .errors import ErrorCode, L23Error

SOURCE_TASKS = frozenset({"cover", "repaint", "lego", "complete", "extract"})
BASES = ("own_generated", "attested")
_tbl_for: Optional[int] = None


def _conn():
    global _tbl_for
    c = store.conn()
    if _tbl_for != id(c) or c.execute("SELECT 1 FROM sqlite_master WHERE name='source_rights'").fetchone() is None:
        with db._lock:
            c.execute("""CREATE TABLE IF NOT EXISTS source_rights (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, basis TEXT NOT NULL,
                track_id INTEGER, job_id INTEGER, sha256 TEXT, holder TEXT, action TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_source_rights_track ON source_rights(track_id)")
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


def needs_source_rights(request: dict, has_audio: bool) -> bool:
    task = str(request.get("task_type") or "").lower()
    return bool(has_audio or task in SOURCE_TASKS or request.get("continue_from") is not None)


def _bad(msg: str, code: ErrorCode = ErrorCode.RIGHTS_REQUIRED) -> L23Error:
    return L23Error(code, msg, hint='Add request.source_rights: {"basis":"own_generated","track_id":N} for a track '
                    'made in this app, or {"basis":"attested","attested":true,"holder":"..."} for audio you hold '
                    "the rights to.", status=403 if code == ErrorCode.RIGHTS_REQUIRED else 400)


def _track_attested(track_id: int) -> bool:
    with db._lock:
        return _conn().execute("SELECT 1 FROM source_rights WHERE track_id=? AND basis='attested' LIMIT 1",
                               (track_id,)).fetchone() is not None


def resolve(request: dict, has_audio: bool, trusted: bool = True) -> Optional[dict]:
    """Validate the declaration of a source-taking job. None when the job takes no source. Raises L23Error."""
    if not needs_source_rights(request, has_audio):
        return None
    decl = request.get("source_rights")
    cont = request.get("continue_from")
    if decl is None and isinstance(cont, int) and not isinstance(cont, bool) and not has_audio:
        decl = {"basis": "own_generated", "track_id": cont}
        row = db.get_track(cont)
        if row is None:
            return None  # unknown track: the engine runner fails the job with its own clear message
        if row is not None and track_origin(row) != "own_generated" and _track_attested(cont):
            decl = {"basis": "attested", "attested": True, "holder": "(track attestation)", "track_id": cont}
    if decl is None:
        raise _bad("this job uses source audio: a source-rights declaration is required")
    if not isinstance(decl, dict) or decl.get("basis") not in BASES:
        raise _bad(f"source_rights.basis must be one of {list(BASES)}", ErrorCode.INVALID_INPUT)
    basis = decl["basis"]
    if basis == "own_generated":
        tid = decl.get("track_id")
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise _bad("source_rights.track_id (a track made in this app) is required", ErrorCode.INVALID_INPUT)
        row = db.get_track(tid)
        if row is None:
            raise _bad(f"track {tid} does not exist", ErrorCode.INVALID_INPUT)
        if track_origin(row) != "own_generated":
            raise _bad(f"track {tid} is an uploaded/external file; it cannot be declared own_generated")
        return {"basis": "own_generated", "track_id": tid}
    if not trusted:  # an attestation is a statement by the person at the desktop UI; MCP / bare API clients cannot make it
        raise _bad("a rights attestation can only be made from the trusted desktop UI (per-session header missing)")
    holder = decl.get("holder")
    if decl.get("attested") is not True or not isinstance(holder, str) or not holder.strip() or len(holder) > 200:
        raise _bad("an attestation needs attested=true and a non-empty holder (who holds the rights)")
    tid = decl.get("track_id")
    return {"basis": "attested", "holder": holder.strip(),
            "track_id": tid if isinstance(tid, int) and not isinstance(tid, bool) else None}


def record(rec: dict, action: str, job_id: Optional[int] = None, sha256: Optional[str] = None,
           actor: str = "queue") -> int:
    """Persist the rights record and append it to the audit chain. Returns the audit event id."""
    with db._lock:
        c = _conn()
        c.execute("INSERT INTO source_rights (created_at, basis, track_id, job_id, sha256, holder, action) "
                  "VALUES (?,?,?,?,?,?,?)", (store.now_iso(), rec["basis"], rec.get("track_id"), job_id, sha256,
                                             rec.get("holder"), action))
        c.commit()
    details = {"basis": rec["basis"], "track_id": rec.get("track_id"), "job_id": job_id, "sha256": sha256,
               "holder": rec.get("holder"), "action": action}
    return store.append_audit(actor, "source.rights_recorded", f"track:{rec.get('track_id')}" if rec.get("track_id")
                              else f"job:{job_id}", details)


def job_recorded(job_id: int) -> bool:
    with db._lock:
        return _conn().execute("SELECT 1 FROM source_rights WHERE job_id=? LIMIT 1", (job_id,)).fetchone() is not None


def attest_track(track_id: int, holder: str, actor: str = "ui") -> dict:
    row = db.get_track(track_id)
    if row is None:
        raise L23Error(ErrorCode.INVALID_INPUT, f"track {track_id} not found", status=404)
    if not isinstance(holder, str) or not holder.strip() or len(holder) > 200:
        raise _bad("holder (who holds the rights) is required")
    rec = {"basis": "attested", "holder": holder.strip(), "track_id": track_id}
    record(rec, "attest_track", actor=actor)
    return {"track_id": track_id, "basis": "attested", "origin": track_origin(row)}


def gate_track(row, action: str, actor: str = "ui") -> dict:
    """Stems / export of a track. Generated tracks pass (recorded 'own_generated'); an uploaded track needs an
    attestation first (POST /api/l23/source-rights); editor mixes are recorded as 'project_mix'. Raises RIGHTS_REQUIRED."""
    origin = track_origin(row)
    tid = int(row["id"])
    if origin == "external" and not _track_attested(tid):
        store.append_audit(actor, "source.blocked", f"track:{tid}", {"action": action, "origin": origin})
        raise _bad(f"track {tid} is an uploaded file with no source-rights attestation; {action} is blocked")
    basis = "attested" if origin == "external" else ("own_generated" if origin == "own_generated" else "project_mix")
    store.append_audit(actor, "source.gate_passed", f"track:{tid}", {"action": action, "basis": basis})
    return {"track_id": tid, "basis": basis}
