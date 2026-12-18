"""Persistence for the Cinematic Score Studio: tables `vs_*` in the shared SQLite DB (app/db.py).

Same pattern as app/l23/store.py: create-if-not-exists migrations recorded in the `vs_schema` table, every public
function holds db._lock for its whole read-modify-write, parameter binding only. Revisions, cue-sheet snapshots and
their cue / hit-point projections are immutable (UPDATE and DELETE are aborted by triggers); only the project
pointer (current revision + redo stack) moves. Times are integer microseconds / samples.

Paths are stored here but never returned by the default getters (include_path=True is for server-side use).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import uuid
from typing import Any, Iterator, Optional

from .. import db
from ..l23 import store as l23_store
from ..l23.errors import ErrorCode, L23Error
from .models import (CueSheet, IntensityCurve, ProjectSettings, SceneSegment, Take, VideoAsset)

SCHEMA_VERSION = 1

_IMMUTABLE = ("vs_score_revision", "vs_cue_sheet", "vs_cue", "vs_hit_point")

_MIGRATIONS: dict[int, list[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS vs_attestation (
            id TEXT PRIMARY KEY,
            asset_id TEXT,
            owns_or_licensed INTEGER NOT NULL,
            third_party_music_present INTEGER NOT NULL,
            allow_reference_audio INTEGER NOT NULL,
            third_party_music_licensed INTEGER NOT NULL DEFAULT 0,
            actor TEXT NOT NULL,
            created_at TEXT NOT NULL,
            revoked_at TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS vs_video_asset (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            container TEXT NOT NULL DEFAULT '',
            video_codec TEXT NOT NULL DEFAULT '',
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            fps_num INTEGER NOT NULL DEFAULT 0,
            fps_den INTEGER NOT NULL DEFAULT 1,
            frame_count INTEGER NOT NULL DEFAULT 0,
            duration_us INTEGER NOT NULL DEFAULT 0,
            vfr INTEGER NOT NULL DEFAULT 0,
            audio_present INTEGER NOT NULL DEFAULT 0,
            audio_codec TEXT NOT NULL DEFAULT '',
            sample_rate INTEGER NOT NULL DEFAULT 0,
            channels INTEGER NOT NULL DEFAULT 0,
            rotation INTEGER NOT NULL DEFAULT 0 CHECK (rotation IN (0,90,180,270)),
            rights_attestation_id TEXT REFERENCES vs_attestation(id),
            proxy_path TEXT,
            thumbs_dir TEXT,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','ingesting','ready','failed','deleted'))
        )""",
        """CREATE TABLE IF NOT EXISTS vs_scene_segment (
            id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL REFERENCES vs_video_asset(id),
            idx INTEGER NOT NULL,
            start_us INTEGER NOT NULL,
            end_us INTEGER NOT NULL,
            user_edited INTEGER NOT NULL DEFAULT 0,
            data_json TEXT NOT NULL,
            UNIQUE (video_id, idx)
        )""",
        """CREATE TABLE IF NOT EXISTS vs_intensity_curve (
            id TEXT PRIMARY KEY,
            video_id TEXT REFERENCES vs_video_asset(id),
            project_id TEXT,
            kind TEXT NOT NULL CHECK (kind IN ('visual','target','music')),
            sample_hz INTEGER NOT NULL,
            values_json TEXT NOT NULL,
            CHECK ((video_id IS NULL) <> (project_id IS NULL))
        )""",
        """CREATE TABLE IF NOT EXISTS vs_score_project (
            id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL REFERENCES vs_video_asset(id),
            name TEXT NOT NULL,
            mode TEXT NOT NULL CHECK (mode IN ('emotional','scene_sync','precision')),
            current_revision_id TEXT,
            redo_json TEXT NOT NULL DEFAULT '[]',
            settings_json TEXT NOT NULL,
            rights_flags_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            deleted INTEGER NOT NULL DEFAULT 0
        )""",
        """CREATE TABLE IF NOT EXISTS vs_cue_sheet (
            revision_id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            snapshot_json TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS vs_score_revision (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES vs_score_project(id),
            parent_id TEXT REFERENCES vs_score_revision(id),
            seq INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            author TEXT NOT NULL CHECK (author IN ('user','system','mcp')),
            op TEXT NOT NULL,
            op_payload_json TEXT NOT NULL DEFAULT '{}',
            cuesheet_sha256 TEXT NOT NULL,
            UNIQUE (project_id, seq)
        )""",
        """CREATE TABLE IF NOT EXISTS vs_cue (
            revision_id TEXT NOT NULL,
            cue_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            start_us INTEGER NOT NULL,
            end_us INTEGER NOT NULL,
            role TEXT NOT NULL,
            gen_status TEXT NOT NULL,
            take_id TEXT,
            locked INTEGER NOT NULL DEFAULT 0,
            data_json TEXT NOT NULL,
            PRIMARY KEY (revision_id, cue_id)
        )""",
        """CREATE TABLE IF NOT EXISTS vs_hit_point (
            revision_id TEXT NOT NULL,
            hit_id TEXT NOT NULL,
            cue_id TEXT NOT NULL,
            target_us INTEGER NOT NULL,
            kind TEXT NOT NULL,
            weight REAL NOT NULL,
            data_json TEXT NOT NULL,
            PRIMARY KEY (revision_id, hit_id)
        )""",
        """CREATE TABLE IF NOT EXISTS vs_take (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES vs_score_project(id),
            cue_id TEXT NOT NULL,
            audio_path TEXT NOT NULL,
            sample_rate INTEGER NOT NULL,
            duration_samples INTEGER NOT NULL,
            ace_task TEXT NOT NULL,
            ace_model TEXT NOT NULL DEFAULT '',
            params_json TEXT NOT NULL DEFAULT '{}',
            seed INTEGER,
            onsets_json TEXT NOT NULL DEFAULT '[]',
            beats_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_vs_scene_video ON vs_scene_segment(video_id, idx)",
        "CREATE INDEX IF NOT EXISTS idx_vs_rev_project ON vs_score_revision(project_id, seq)",
        "CREATE INDEX IF NOT EXISTS idx_vs_take_cue ON vs_take(project_id, cue_id)",
    ] + [
        stmt for t in _IMMUTABLE for stmt in (
            f"CREATE TRIGGER IF NOT EXISTS {t}_no_update BEFORE UPDATE ON {t} "
            f"BEGIN SELECT RAISE(ABORT, '{t} is immutable'); END",
            f"CREATE TRIGGER IF NOT EXISTS {t}_no_delete BEFORE DELETE ON {t} "
            f"BEGIN SELECT RAISE(ABORT, '{t} is immutable'); END")
    ],
}

_ready_for: Optional[int] = None  # id() of the connection the migrations were applied on


def now_iso() -> str:
    return l23_store.now_iso()


def new_id() -> str:
    return uuid.uuid4().hex


def conn() -> sqlite3.Connection:
    """The shared connection with the vs_* schema applied. Call only while holding db._lock (re-entrant)."""
    global _ready_for
    c = db.get_db()
    if _ready_for != id(c):
        with db._lock:
            l23_store.conn()  # the audit chain lives in the l23 schema; create it before any transaction of ours
            c.execute("CREATE TABLE IF NOT EXISTS vs_schema (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            have = c.execute("SELECT COALESCE(MAX(version), 0) FROM vs_schema").fetchone()[0]
            for v in sorted(_MIGRATIONS):
                if v > have:
                    for stmt in _MIGRATIONS[v]:
                        c.execute(stmt)
                    c.execute("INSERT INTO vs_schema (version, applied_at) VALUES (?, ?)", (v, now_iso()))
            if "expires_at" not in {r[1] for r in c.execute("PRAGMA table_info(vs_attestation)")}:  # WP09: attestation expiry
                c.execute("ALTER TABLE vs_attestation ADD COLUMN expires_at TEXT")
            c.commit()
        _ready_for = id(c)
    return c


def schema_version() -> int:
    with db._lock:
        return conn().execute("SELECT COALESCE(MAX(version), 0) FROM vs_schema").fetchone()[0]


@contextlib.contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """Hold db._lock; commit on success, roll back on any exception (so audit rows and data land together)."""
    with db._lock:
        c = conn()
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise


def audit(c: sqlite3.Connection, actor: str, action: str, subject: str, details: Optional[dict] = None) -> int:
    """Append to the L23 hash chain inside the caller's transaction. Callers pass ids and flags only."""
    l23_store.conn()  # make sure the l23 schema exists (same connection)
    return l23_store._append_audit(c, actor, action, subject, details)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- video assets ----------------------------------------------------------------------------------------------
_ASSET_COLS = ("id", "created_at", "path", "sha256", "container", "video_codec", "width", "height", "fps_num",
               "fps_den", "frame_count", "duration_us", "vfr", "audio_present", "audio_codec", "sample_rate",
               "channels", "rotation", "rights_attestation_id", "proxy_path", "thumbs_dir", "status")
_PATH_COLS = ("path", "proxy_path", "thumbs_dir")


_RELOC_SUBS = ("assets", "takes", "arrangements", "exports", "previews")


def relocate_path(p: Optional[str]) -> Optional[str]:
    """Return ``p`` unchanged if it exists. If the app-owned data root was moved (storage role migrate/relink) and ``p`` has
    the app layout ``<sub>/<32 hex id>/...`` it is re-based onto the current data root when that file exists there."""
    if not p or os.path.exists(p):
        return p
    try:
        from pathlib import PurePath
        from . import jobs
        parts = PurePath(p).parts
        hexid = set("0123456789abcdef")
        for i in range(len(parts) - 2, -1, -1):
            nxt = parts[i + 1]
            if parts[i] in _RELOC_SUBS and len(nxt) == 32 and set(nxt) <= hexid:
                cand = jobs.data_root().joinpath(*parts[i:])
                return str(cand) if cand.exists() else p
    except (OSError, ValueError):
        pass
    return p


def _asset_dict(r: sqlite3.Row, include_path: bool) -> dict:
    d = {k: (relocate_path(r[k]) if include_path and k in _PATH_COLS else r[k]) for k in _ASSET_COLS}
    d["vfr"], d["audio_present"] = bool(d["vfr"]), bool(d["audio_present"])
    d["schema_version"] = SCHEMA_VERSION
    if not include_path:
        for k in _PATH_COLS:
            d.pop(k)
    return d


def insert_video_asset(asset: VideoAsset) -> dict:
    """Store an asset. rights_attestation_id, if given, must exist (the attestation is bound by rights.py)."""
    row = asset.model_dump()
    row.pop("schema_version")
    row["vfr"], row["audio_present"] = int(row["vfr"]), int(row["audio_present"])
    with transaction() as c:
        att = row["rights_attestation_id"]
        if att is not None and c.execute("SELECT 1 FROM vs_attestation WHERE id=?", (att,)).fetchone() is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown attestation id")
        c.execute(f"INSERT INTO vs_video_asset ({', '.join(_ASSET_COLS)}) VALUES ({', '.join('?' * len(_ASSET_COLS))})",
                  tuple(row[k] for k in _ASSET_COLS))
    return get_video_asset(asset.id)  # type: ignore[return-value]


def get_video_asset(asset_id: str, include_path: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_video_asset WHERE id=?", (asset_id,)).fetchone()
    return _asset_dict(r, include_path) if r else None


def update_video_asset(asset_id: str, **fields: Any) -> dict:
    """Update mutable analysis/ingest fields (probe results, proxy, status). id and attestation are not editable."""
    allowed = set(_ASSET_COLS) - {"id", "created_at", "sha256", "rights_attestation_id"}
    bad = set(fields) - allowed
    if bad:
        raise L23Error(ErrorCode.INVALID_INPUT, f"fields not editable: {', '.join(sorted(bad))}")
    with transaction() as c:
        cur = c.execute("SELECT * FROM vs_video_asset WHERE id=?", (asset_id,)).fetchone()
        if cur is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id")
        merged = {k: cur[k] for k in _ASSET_COLS}
        merged.update({k: (int(v) if isinstance(v, bool) else v) for k, v in fields.items()})
        VideoAsset.model_validate({**merged, "vfr": bool(merged["vfr"]), "audio_present": bool(merged["audio_present"])})
        if fields:
            sets = ", ".join(f"{k}=?" for k in fields)
            c.execute(f"UPDATE vs_video_asset SET {sets} WHERE id=?",
                      (*[merged[k] for k in fields], asset_id))
    return get_video_asset(asset_id)  # type: ignore[return-value]


# --- scenes and curves -----------------------------------------------------------------------------------------
def replace_scenes(video_id: str, scenes: list[SceneSegment]) -> list[dict]:
    """Replace the scene list of a video (analysis re-run or user edit)."""
    with transaction() as c:
        if c.execute("SELECT 1 FROM vs_video_asset WHERE id=?", (video_id,)).fetchone() is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id")
        if any(s.video_id != video_id for s in scenes):
            raise L23Error(ErrorCode.INVALID_INPUT, "scene belongs to another video")
        c.execute("DELETE FROM vs_scene_segment WHERE video_id=?", (video_id,))
        for s in sorted(scenes, key=lambda s: s.idx):
            c.execute("INSERT INTO vs_scene_segment (id, video_id, idx, start_us, end_us, user_edited, data_json)"
                      " VALUES (?,?,?,?,?,?,?)", (s.id, video_id, s.idx, s.start_us, s.end_us, int(s.user_edited),
                                                  s.to_json()))
    return list_scenes(video_id)


def list_scenes(video_id: str) -> list[dict]:
    with db._lock:
        rows = conn().execute("SELECT data_json FROM vs_scene_segment WHERE video_id=? ORDER BY idx",
                              (video_id,)).fetchall()
    out = []
    for r in rows:
        d = json.loads(r["data_json"])
        d.pop("thumb_path", None)
        out.append(d)
    return out


def save_curve(curve: IntensityCurve) -> None:
    with transaction() as c:
        c.execute("INSERT OR REPLACE INTO vs_intensity_curve (id, video_id, project_id, kind, sample_hz, values_json)"
                  " VALUES (?,?,?,?,?,?)", (curve.id, curve.video_id, curve.project_id, curve.kind, curve.sample_hz,
                                            json.dumps(curve.values)))


def get_curve(curve_id: str) -> Optional[IntensityCurve]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_intensity_curve WHERE id=?", (curve_id,)).fetchone()
    if r is None:
        return None
    return IntensityCurve(id=r["id"], video_id=r["video_id"], project_id=r["project_id"], kind=r["kind"],
                          sample_hz=r["sample_hz"], values=json.loads(r["values_json"]))


# --- revision rows (used by revisions.py inside a transaction) -------------------------------------------------
def insert_revision(c: sqlite3.Connection, project_id: str, parent_id: Optional[str], author: str, op: str,
                    payload: dict, sheet: CueSheet) -> dict:
    """Write one immutable revision with its cue-sheet snapshot and cue / hit-point projections. No commit."""
    seq = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM vs_score_revision WHERE project_id=?",
                    (project_id,)).fetchone()[0]
    rid, ts = new_id(), now_iso()
    snap = sheet.to_json()
    digest = sha256_text(snap)
    c.execute("INSERT INTO vs_cue_sheet (revision_id, sha256, snapshot_json) VALUES (?,?,?)", (rid, digest, snap))
    c.execute("INSERT INTO vs_score_revision (id, project_id, parent_id, seq, created_at, author, op,"
              " op_payload_json, cuesheet_sha256) VALUES (?,?,?,?,?,?,?,?,?)",
              (rid, project_id, parent_id, seq, ts, author, op,
               json.dumps(payload, sort_keys=True, separators=(",", ":")), digest))
    for cue in sheet.cues:
        c.execute("INSERT INTO vs_cue (revision_id, cue_id, idx, start_us, end_us, role, gen_status, take_id,"
                  " locked, data_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (rid, cue.id, cue.idx, cue.start_us, cue.end_us, cue.role, cue.gen_status, cue.take_id,
                   int(cue.locked), cue.to_json()))
    for h in sheet.hit_points:
        c.execute("INSERT INTO vs_hit_point (revision_id, hit_id, cue_id, target_us, kind, weight, data_json)"
                  " VALUES (?,?,?,?,?,?,?)", (rid, h.id, h.cue_id, h.target_us, h.kind, h.weight, h.to_json()))
    return {"id": rid, "project_id": project_id, "parent_id": parent_id, "seq": seq, "created_at": ts,
            "author": author, "op": op, "cuesheet_sha256": digest}


def _revision_dict(r: sqlite3.Row) -> dict:
    return {"schema_version": SCHEMA_VERSION, "id": r["id"], "project_id": r["project_id"],
            "parent_id": r["parent_id"], "seq": r["seq"], "created_at": r["created_at"], "author": r["author"],
            "op": r["op"], "op_payload": json.loads(r["op_payload_json"]), "cuesheet_sha256": r["cuesheet_sha256"]}


def get_revision(revision_id: str) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_score_revision WHERE id=?", (revision_id,)).fetchone()
    return _revision_dict(r) if r else None


def list_revisions(project_id: str) -> list[dict]:
    with db._lock:
        rows = conn().execute("SELECT * FROM vs_score_revision WHERE project_id=? ORDER BY seq",
                              (project_id,)).fetchall()
    return [_revision_dict(r) for r in rows]


def get_cuesheet(revision_id: str) -> Optional[CueSheet]:
    with db._lock:
        r = conn().execute("SELECT sha256, snapshot_json FROM vs_cue_sheet WHERE revision_id=?",
                           (revision_id,)).fetchone()
    if r is None:
        return None
    if sha256_text(r["snapshot_json"]) != r["sha256"]:
        raise L23Error(ErrorCode.INVALID_INPUT, "stored cue sheet failed its integrity check")
    return CueSheet.model_validate_json(r["snapshot_json"])


def raw_revision_bytes(revision_id: str) -> Optional[bytes]:
    """Every stored byte of one revision (row + snapshot + projections), for byte-for-byte immutability checks."""
    with db._lock:
        c = conn()
        parts = [c.execute("SELECT * FROM vs_score_revision WHERE id=?", (revision_id,)).fetchone(),
                 c.execute("SELECT * FROM vs_cue_sheet WHERE revision_id=?", (revision_id,)).fetchone()]
        parts += c.execute("SELECT * FROM vs_cue WHERE revision_id=? ORDER BY cue_id", (revision_id,)).fetchall()
        parts += c.execute("SELECT * FROM vs_hit_point WHERE revision_id=? ORDER BY hit_id", (revision_id,)).fetchall()
    if parts[0] is None:
        return None
    return json.dumps([list(p) if p is not None else None for p in parts], default=str).encode()


# --- projects --------------------------------------------------------------------------------------------------
def _project_dict(r: sqlite3.Row) -> dict:
    return {"schema_version": SCHEMA_VERSION, "id": r["id"], "video_id": r["video_id"], "name": r["name"],
            "mode": r["mode"], "current_revision_id": r["current_revision_id"],
            "settings": json.loads(r["settings_json"]), "rights_flags": json.loads(r["rights_flags_json"]),
            "created_at": r["created_at"]}


def get_project(project_id: str, include_deleted: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_score_project WHERE id=?", (project_id,)).fetchone()
    if r is None or (r["deleted"] and not include_deleted):
        return None
    return _project_dict(r)


def list_projects() -> list[dict]:
    with db._lock:
        rows = conn().execute("SELECT * FROM vs_score_project WHERE deleted=0 ORDER BY created_at, id").fetchall()
    return [_project_dict(r) for r in rows]


def get_redo_stack(project_id: str) -> list[str]:
    with db._lock:
        r = conn().execute("SELECT redo_json FROM vs_score_project WHERE id=?", (project_id,)).fetchone()
    return json.loads(r["redo_json"]) if r else []


def set_settings(project_id: str, settings: ProjectSettings) -> None:
    with transaction() as c:
        c.execute("UPDATE vs_score_project SET settings_json=? WHERE id=?", (settings.to_json(), project_id))


def soft_delete_project(project_id: str, actor: str = "ui") -> bool:
    """Hide a project. Revisions are immutable and stay on disk; this only flags the project row."""
    with transaction() as c:
        cur = c.execute("UPDATE vs_score_project SET deleted=1 WHERE id=? AND deleted=0", (project_id,))
        if cur.rowcount:
            audit(c, actor, "vs.project.delete", project_id, {"project_id": project_id})
        return bool(cur.rowcount)


# --- takes -----------------------------------------------------------------------------------------------------
def insert_take(take: Take) -> dict:
    with transaction() as c:
        if c.execute("SELECT 1 FROM vs_score_project WHERE id=?", (take.project_id,)).fetchone() is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown project id")
        c.execute("INSERT INTO vs_take (id, project_id, cue_id, audio_path, sample_rate, duration_samples, ace_task,"
                  " ace_model, params_json, seed, onsets_json, beats_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (take.id, take.project_id, take.cue_id, take.audio_path, take.sample_rate, take.duration_samples,
                   take.ace_task, take.ace_model, json.dumps(take.params, sort_keys=True), take.seed,
                   json.dumps(take.onsets), json.dumps(take.beats), take.created_at or now_iso()))
    return get_take(take.id)  # type: ignore[return-value]


def get_take(take_id: str, include_path: bool = False) -> Optional[dict]:
    with db._lock:
        r = conn().execute("SELECT * FROM vs_take WHERE id=?", (take_id,)).fetchone()
    if r is None:
        return None
    d = {"schema_version": SCHEMA_VERSION, "id": r["id"], "project_id": r["project_id"], "cue_id": r["cue_id"],
         "sample_rate": r["sample_rate"], "duration_samples": r["duration_samples"], "ace_task": r["ace_task"],
         "ace_model": r["ace_model"], "params": json.loads(r["params_json"]), "seed": r["seed"],
         "onsets": json.loads(r["onsets_json"]), "beats": json.loads(r["beats_json"]), "created_at": r["created_at"]}
    if include_path:
        d["audio_path"] = relocate_path(r["audio_path"])
    return d


def list_takes(project_id: str, cue_id: Optional[str] = None) -> list[dict]:
    with db._lock:
        if cue_id is None:
            rows = conn().execute("SELECT id FROM vs_take WHERE project_id=? ORDER BY created_at, id",
                                  (project_id,)).fetchall()
        else:
            rows = conn().execute("SELECT id FROM vs_take WHERE project_id=? AND cue_id=? ORDER BY created_at, id",
                                  (project_id, cue_id)).fetchall()
    return [get_take(r["id"]) for r in rows]  # type: ignore[misc]
