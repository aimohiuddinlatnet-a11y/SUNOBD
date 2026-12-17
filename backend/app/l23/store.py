"""L23 persistence: consent, voice profiles, hash-chained audit log and idempotency keys.

Uses the project's own connection and global RLock from app/db.py, with create-if-not-exists migrations recorded
in the l23_schema table. Every public function holds db._lock for its whole read-modify-write.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from .. import db
from .errors import ErrorCode, L23Error, redact

SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
CONSENT_KINDS = ("self", "collaborator", "licensed_dataset")
CONSENT_STATUSES = ("pending", "approved", "rejected", "revoked")

_MIGRATIONS: dict[int, list[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS consent_record (
            id TEXT PRIMARY KEY,
            subject_name TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('self','collaborator','licensed_dataset')),
            allowed_purposes TEXT NOT NULL DEFAULT '[]',
            allowed_projects TEXT NOT NULL DEFAULT '[]',
            commercial INTEGER NOT NULL DEFAULT 0,
            granted_at TEXT,
            expires_at TEXT,
            revoked_at TEXT,
            reviewer TEXT,
            document_ref TEXT,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','approved','rejected','revoked')),
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS voice_profile (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            owner TEXT NOT NULL,
            consent_id TEXT NOT NULL REFERENCES consent_record(id),
            model_version TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','revoked','disabled')),
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS audit_event (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            subject TEXT NOT NULL,
            details TEXT NOT NULL DEFAULT '{}',
            prev_hash TEXT NOT NULL,
            hash TEXT NOT NULL
        )""",
        """CREATE TRIGGER IF NOT EXISTS audit_event_no_update BEFORE UPDATE ON audit_event
           BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END""",
        """CREATE TRIGGER IF NOT EXISTS audit_event_no_delete BEFORE DELETE ON audit_event
           BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END""",
        """CREATE TABLE IF NOT EXISTS idempotency_key (
            key TEXT PRIMARY KEY,
            request_hash TEXT NOT NULL,
            job_id TEXT,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_l23_voice_consent ON voice_profile(consent_id)",
    ],
    # v2: voice module (app/l23/voice.py, docs/VOICE_STATUS.md). Audio files live under DATA_DIR/l23_voice/<profile>/
    # named by sha256; no table stores a path. Rows are never removed so the audit chain keeps its subjects.
    2: [
        "ALTER TABLE voice_profile ADD COLUMN enrollment TEXT NOT NULL DEFAULT 'legacy'",
        "ALTER TABLE voice_profile ADD COLUMN consent_revision INTEGER NOT NULL DEFAULT 1",
        "ALTER TABLE voice_profile ADD COLUMN pitch_shift INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE voice_profile ADD COLUMN range_low_midi INTEGER",
        "ALTER TABLE voice_profile ADD COLUMN range_high_midi INTEGER",
        "ALTER TABLE voice_profile ADD COLUMN deleted_at TEXT",
        """CREATE TABLE IF NOT EXISTS voice_challenge (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES voice_profile(id),
            phrase TEXT NOT NULL,
            language TEXT NOT NULL,
            issued_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            asset_id TEXT,
            status TEXT NOT NULL DEFAULT 'issued'
                CHECK (status IN ('issued','recorded','verified','rejected','expired')),
            verified_by TEXT,
            verified_at TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS voice_asset (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES voice_profile(id),
            role TEXT NOT NULL CHECK (role IN ('challenge','sample','reference','train','holdout')),
            source TEXT NOT NULL CHECK (source IN ('mic','upload','library')),
            take_id TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            duration_s REAL NOT NULL,
            provenance TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','quarantined','deleted')),
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS voice_model (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES voice_profile(id),
            runtime TEXT NOT NULL,
            job_id TEXT,
            model_sha256 TEXT,
            index_sha256 TEXT,
            hyperparams TEXT NOT NULL DEFAULT '{}',
            validation TEXT NOT NULL DEFAULT '{}',
            consent_id TEXT NOT NULL,
            consent_revision INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending_approval'
                CHECK (status IN ('pending_approval','approved','rejected','quarantined','deleted')),
            approved_by TEXT,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS voice_job (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('voice_convert','voice_train','voice_infer')),
            runtime TEXT NOT NULL,
            profile_id TEXT NOT NULL REFERENCES voice_profile(id),
            consent_id TEXT NOT NULL,
            consent_revision INTEGER NOT NULL,
            purpose TEXT NOT NULL,
            project_id TEXT,
            commercial INTEGER NOT NULL DEFAULT 0,
            params TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN
                ('queued','running','cancel_requested','canceled','failed','succeeded')),
            error_code TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS voice_output (
            id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES voice_profile(id),
            job_id TEXT NOT NULL,
            consent_id TEXT NOT NULL,
            consent_revision INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'unpublished'
                CHECK (status IN ('unpublished','exported','quarantined','deleted')),
            created_at TEXT NOT NULL,
            exported_at TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS idx_l23_vasset_profile ON voice_asset(profile_id)",
        "CREATE INDEX IF NOT EXISTS idx_l23_vjob_profile ON voice_job(profile_id)",
        "CREATE INDEX IF NOT EXISTS idx_l23_vout_profile ON voice_output(profile_id)",
    ],
}

_ready_for: Optional[int] = None  # id() of the connection the migrations were applied on


def now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()


def parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def conn() -> sqlite3.Connection:
    """The shared connection with the L23 schema applied. Call only while holding db._lock (re-entrant)."""
    global _ready_for
    c = db.get_db()
    if _ready_for != id(c):
        with db._lock:
            c.execute("CREATE TABLE IF NOT EXISTS l23_schema (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            have = c.execute("SELECT COALESCE(MAX(version), 0) FROM l23_schema").fetchone()[0]
            for v in sorted(_MIGRATIONS):
                if v > have:
                    for stmt in _MIGRATIONS[v]:
                        c.execute(stmt)
                    c.execute("INSERT INTO l23_schema (version, applied_at) VALUES (?, ?)", (v, now_iso()))
            c.commit()
        _ready_for = id(c)
    return c


def schema_version() -> int:
    with db._lock:
        return conn().execute("SELECT COALESCE(MAX(version), 0) FROM l23_schema").fetchone()[0]


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


# --- audit -----------------------------------------------------------------------------------------------------
def _event_hash(prev_hash: str, ts: str, actor: str, action: str, subject: str, details_json: str) -> str:
    return hashlib.sha256(_canon([prev_hash, ts, actor, action, subject, details_json]).encode()).hexdigest()


def _append_audit(c: sqlite3.Connection, actor: str, action: str, subject: str, details: Optional[dict] = None) -> int:
    """Append inside the caller's transaction (db._lock must be held)."""
    row = c.execute("SELECT hash FROM audit_event ORDER BY id DESC LIMIT 1").fetchone()
    prev = row["hash"] if row else GENESIS_HASH
    ts = now_iso()
    details_json = _canon(redact(details or {}))
    h = _event_hash(prev, ts, actor, action, subject, details_json)
    cur = c.execute(
        "INSERT INTO audit_event (ts, actor, action, subject, details, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
        (ts, actor, action, subject, details_json, prev, h))
    return int(cur.lastrowid)


def append_audit(actor: str, action: str, subject: str, details: Optional[dict] = None) -> int:
    with db._lock:
        c = conn()
        eid = _append_audit(c, actor, action, subject, details)
        c.commit()
        return eid


def verify_audit_chain() -> dict:
    """Recompute every hash. Returns {ok, count, first_bad_id}; detects edits, deletions and reordering."""
    with db._lock:
        rows = conn().execute("SELECT * FROM audit_event ORDER BY id").fetchall()
    prev = GENESIS_HASH
    for r in rows:
        if r["prev_hash"] != prev or r["hash"] != _event_hash(
                r["prev_hash"], r["ts"], r["actor"], r["action"], r["subject"], r["details"]):
            return {"ok": False, "count": len(rows), "first_bad_id": r["id"]}
        prev = r["hash"]
    return {"ok": True, "count": len(rows), "first_bad_id": None}


def list_audit(limit: int = 50, after_id: int = 0) -> dict:
    limit = max(1, min(int(limit), 500))
    with db._lock:
        rows = conn().execute(
            "SELECT * FROM audit_event WHERE id > ? ORDER BY id LIMIT ?", (int(after_id), limit + 1)).fetchall()
    more = len(rows) > limit
    rows = rows[:limit]
    items = [{"id": r["id"], "ts": r["ts"], "actor": r["actor"], "action": r["action"], "subject": r["subject"],
              "details": json.loads(r["details"]), "prev_hash": r["prev_hash"], "hash": r["hash"]} for r in rows]
    return {"items": items, "next_after_id": items[-1]["id"] if more and items else None}


# --- consent ---------------------------------------------------------------------------------------------------
def _consent_dict(r: sqlite3.Row) -> dict:
    return {"id": r["id"], "subject_name": r["subject_name"], "kind": r["kind"],
            "allowed_purposes": json.loads(r["allowed_purposes"]), "allowed_projects": json.loads(r["allowed_projects"]),
            "commercial": bool(r["commercial"]), "granted_at": r["granted_at"], "expires_at": r["expires_at"],
            "revoked_at": r["revoked_at"], "reviewer": r["reviewer"], "document_ref": r["document_ref"],
            "status": r["status"], "created_at": r["created_at"]}


def _str_list(name: str, v: Any) -> list[str]:
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, (str, int)) and str(x).strip() for x in v):
        raise L23Error(ErrorCode.INVALID_INPUT, f"{name} must be a list of non-empty values")
    return [str(x) for x in v]


def create_consent(subject_name: str, kind: str, allowed_purposes: list, allowed_projects: list,
                   commercial: bool = False, expires_at: Optional[str] = None,
                   document_ref: Optional[str] = None, actor: str = "ui") -> dict:
    """Create a consent in status 'pending'. It grants nothing until review_consent approves it."""
    if not isinstance(subject_name, str) or not subject_name.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "subject_name is required")
    if kind not in CONSENT_KINDS:
        raise L23Error(ErrorCode.INVALID_INPUT, f"kind must be one of {', '.join(CONSENT_KINDS)}")
    purposes, projects = _str_list("allowed_purposes", allowed_purposes), _str_list("allowed_projects", allowed_projects)
    if expires_at:
        try:
            parse_ts(expires_at)
        except ValueError:
            raise L23Error(ErrorCode.INVALID_INPUT, "expires_at must be an ISO-8601 timestamp") from None
    cid = uuid.uuid4().hex
    with db._lock:
        c = conn()
        c.execute(
            "INSERT INTO consent_record (id, subject_name, kind, allowed_purposes, allowed_projects, commercial,"
            " expires_at, document_ref, status, created_at) VALUES (?,?,?,?,?,?,?,?, 'pending', ?)",
            (cid, subject_name.strip(), kind, _canon(purposes), _canon(projects), int(bool(commercial)),
             expires_at or None, document_ref, now_iso()))
        _append_audit(c, actor, "consent.create", cid, {"kind": kind, "purposes": purposes, "projects": projects,
                                                        "commercial": bool(commercial)})
        c.commit()
    return get_consent(cid)  # type: ignore[return-value]


def get_consent(consent_id: str) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM consent_record WHERE id = ?", (consent_id,)).fetchone()
    return _consent_dict(r) if r else None


def review_consent(consent_id: str, decision: str, reviewer: str, document_ref: Optional[str] = None,
                   now: Optional[datetime] = None) -> dict:
    """The ONLY way a consent becomes 'approved': a named reviewer decides on a pending record."""
    if decision not in ("approve", "reject"):
        raise L23Error(ErrorCode.INVALID_INPUT, "decision must be approve or reject")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "reviewer is required")
    with db._lock:
        c = conn()
        r = c.execute("SELECT * FROM consent_record WHERE id = ?", (consent_id,)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown consent id")
        if r["status"] != "pending":
            raise L23Error(ErrorCode.INVALID_INPUT, f"consent is {r['status']}, only pending consents can be reviewed")
        doc = document_ref or r["document_ref"]
        if decision == "approve":
            if r["kind"] != "self" and not (doc and str(doc).strip()):
                raise L23Error(ErrorCode.INVALID_INPUT, "document_ref is required to approve this kind of consent",
                               hint="Attach the reference of the signed permission or dataset license.")
            c.execute("UPDATE consent_record SET status='approved', reviewer=?, document_ref=?, granted_at=?"
                      " WHERE id=?", (reviewer.strip(), doc, now_iso(now), consent_id))
        else:
            c.execute("UPDATE consent_record SET status='rejected', reviewer=?, document_ref=? WHERE id=?",
                      (reviewer.strip(), doc, consent_id))
        _append_audit(c, reviewer.strip(), f"consent.{decision}", consent_id, {"document_ref": doc})
        c.commit()
    return get_consent(consent_id)  # type: ignore[return-value]


# --- voice profiles --------------------------------------------------------------------------------------------
def create_voice_profile(name: str, owner: str, consent_id: str, model_version: str = "",
                         actor: str = "ui") -> dict:
    """Register a profile bound to a consent. Whether it may be used is decided at use time by rights.check_voice_use."""
    if not name or not owner:
        raise L23Error(ErrorCode.INVALID_INPUT, "name and owner are required")
    pid = uuid.uuid4().hex
    with db._lock:
        c = conn()
        if c.execute("SELECT 1 FROM consent_record WHERE id=?", (consent_id,)).fetchone() is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown consent id")
        c.execute("INSERT INTO voice_profile (id, name, owner, consent_id, model_version, status, created_at)"
                  " VALUES (?,?,?,?,?, 'active', ?)", (pid, name, owner, consent_id, model_version, now_iso()))
        _append_audit(c, actor, "voice_profile.create", pid, {"consent_id": consent_id})
        c.commit()
    return get_voice_profile(pid)  # type: ignore[return-value]


def get_voice_profile(profile_id: str) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM voice_profile WHERE id=?", (profile_id,)).fetchone()
    return dict(r) if r else None


def list_voice_profiles() -> list[dict]:
    """Safe metadata only. The table has no audio paths; keep it that way."""
    with db._lock:
        rows = conn().execute("SELECT id, name, owner, consent_id, model_version, status, created_at, enrollment,"
                              " consent_revision, pitch_shift, range_low_midi, range_high_midi, deleted_at"
                              " FROM voice_profile ORDER BY created_at, id").fetchall()
    return [dict(r) for r in rows]


# --- idempotency -----------------------------------------------------------------------------------------------
def request_hash(request: dict) -> str:
    return hashlib.sha256(_canon(request).encode()).hexdigest()


def _idem_lookup(c: sqlite3.Connection, key: str, rhash: str) -> Optional[dict]:
    r = c.execute("SELECT * FROM idempotency_key WHERE key=?", (key,)).fetchone()
    if r is None:
        return None
    if r["request_hash"] != rhash:
        raise L23Error(ErrorCode.INVALID_INPUT, "idempotency key was already used with a different request",
                       hint="Use a new idempotency key for a different request.")
    return {"status": "replay", "job_id": r["job_id"], "created_at": r["created_at"]}


def check_idempotency(key: str, request: dict) -> dict:
    """Read-only. {'status':'new'} or {'status':'replay','job_id':..}; a different payload raises INVALID_INPUT."""
    if not isinstance(key, str) or not key.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "idempotency key must be a non-empty string")
    with db._lock:
        return _idem_lookup(conn(), key, request_hash(request)) or {"status": "new", "job_id": None}


def record_idempotency(key: str, request: dict, job_id: Optional[str] = None) -> dict:
    """Atomically claim the key. Same key + same hash returns the original record; different hash raises."""
    if not isinstance(key, str) or not key.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "idempotency key must be a non-empty string")
    rh = request_hash(request)
    with db._lock:
        c = conn()
        found = _idem_lookup(c, key, rh)
        if found:
            return found
        c.execute("INSERT INTO idempotency_key (key, request_hash, job_id, created_at) VALUES (?,?,?,?)",
                  (key, rh, job_id, now_iso()))
        c.commit()
        return {"status": "new", "job_id": job_id}


def set_idempotency_job(key: str, job_id: str) -> None:
    with db._lock:
        c = conn()
        c.execute("UPDATE idempotency_key SET job_id=? WHERE key=? AND job_id IS NULL", (str(job_id), key))
        c.commit()
