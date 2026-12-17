"""Rights and attestation for video scoring (docs/VID_ARCHITECTURE.md section 12; wraps app/l23).

A checkbox is not a licence, but the architecture asks for an explicit, audited attestation: the user owns or is
licensed for the video and its audio. Nothing is analysed, generated or exported for an asset without one
(RIGHTS_REQUIRED), and the audio track of the video may be used as a generation reference only when the attestation
says so explicitly and any third-party music in it is absent or separately licensed. Default is off.

Audit events use the l23 hash chain. Details hold ids and boolean flags only: never a video path, a prompt or
dialogue text. Re-check at use time (right before the engine call), not only at submit time, so a revoke between
the two is honoured.
"""
from __future__ import annotations

from typing import Optional

from .. import db
from ..l23 import source_rights
from ..l23.errors import ErrorCode, L23Error
from . import store
from .models import Attestation

PURPOSES = ("analysis", "generation", "export")
_FLAGS = ("owns_or_licensed", "third_party_music_present", "allow_reference_audio", "third_party_music_licensed")


def _row_dict(r) -> dict:
    d = {"id": r["id"], "asset_id": r["asset_id"], "actor": r["actor"], "created_at": r["created_at"],
         "revoked_at": r["revoked_at"], "expires_at": r["expires_at"] if "expires_at" in r.keys() else None}
    d.update({k: bool(r[k]) for k in _FLAGS})
    return d


def record_attestation(attestation: dict | Attestation, actor: str = "ui") -> dict:
    """Record an attestation (before or together with an upload). owns_or_licensed must be true, else RIGHTS_REQUIRED.
    Unknown or mistyped fields raise INVALID_INPUT."""
    try:
        att = attestation if isinstance(attestation, Attestation) else Attestation.model_validate(attestation)
    except Exception:
        raise L23Error(ErrorCode.INVALID_INPUT, "attestation fields are invalid",
                       hint="Send owns_or_licensed, third_party_music_present and allow_reference_audio as booleans."
                       ) from None
    if not att.owns_or_licensed:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "ownership or a licence for the video and its audio must be attested",
                       hint="Confirm you own or are licensed to use the video and its audio.")
    exp = source_rights._expiry(att.expires_at)  # INVALID_INPUT when not ISO-8601
    if exp is not None and exp <= source_rights._now():
        raise L23Error(ErrorCode.CONSENT_REVOKED, "the rights attestation has already expired",
                       hint="Use an expires_at in the future, or omit it for no expiry.")
    aid = store.new_id()
    with store.transaction() as c:
        c.execute("INSERT INTO vs_attestation (id, asset_id, owns_or_licensed, third_party_music_present,"
                  " allow_reference_audio, third_party_music_licensed, actor, created_at, expires_at)"
                  " VALUES (?,?,?,?,?,?,?,?,?)",
                  (aid, None, 1, int(att.third_party_music_present), int(att.allow_reference_audio),
                   int(att.third_party_music_licensed), actor, store.now_iso(), exp.isoformat() if exp else None))
        store.audit(c, actor, "vs.attestation.record", aid, {
            "third_party_music_present": att.third_party_music_present,
            "allow_reference_audio": att.allow_reference_audio,
            "third_party_music_licensed": att.third_party_music_licensed,
            "expires_at": exp.isoformat() if exp else None})
    return get_attestation(aid)  # type: ignore[return-value]


def get_attestation(attestation_id: str) -> Optional[dict]:
    with db._lock:
        r = store.conn().execute("SELECT * FROM vs_attestation WHERE id=?", (attestation_id,)).fetchone()
    return _row_dict(r) if r else None


def bind_attestation(attestation_id: str, asset_id: str, actor: str = "ui") -> dict:
    """Bind an unbound attestation to an asset (one attestation covers exactly one asset)."""
    with store.transaction() as c:
        a = c.execute("SELECT * FROM vs_attestation WHERE id=?", (attestation_id,)).fetchone()
        if a is None:
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "no attestation recorded")
        if a["asset_id"] not in (None, asset_id):
            raise L23Error(ErrorCode.INVALID_INPUT, "attestation already belongs to another asset")
        if c.execute("SELECT 1 FROM vs_video_asset WHERE id=?", (asset_id,)).fetchone() is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id")
        c.execute("UPDATE vs_attestation SET asset_id=? WHERE id=?", (asset_id, attestation_id))
        store.audit(c, actor, "vs.attestation.bind", attestation_id, {"asset_id": asset_id})
    return get_attestation(attestation_id)  # type: ignore[return-value]


def revoke_attestation(attestation_id: str, actor: str = "ui") -> dict:
    with store.transaction() as c:
        a = c.execute("SELECT * FROM vs_attestation WHERE id=?", (attestation_id,)).fetchone()
        if a is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown attestation id")
        if a["revoked_at"] is None:
            c.execute("UPDATE vs_attestation SET revoked_at=? WHERE id=?", (store.now_iso(), attestation_id))
            store.audit(c, actor, "vs.attestation.revoke", attestation_id, {"asset_id": a["asset_id"]})
    return get_attestation(attestation_id)  # type: ignore[return-value]


def _deny(c, actor: str, action: str, asset_id: str, reason: str, purpose: str) -> L23Error:
    store.audit(c, actor, action, asset_id or "-", {"asset_id": asset_id, "purpose": purpose, "reason": reason})
    return L23Error(ErrorCode.RIGHTS_REQUIRED, f"video rights attestation: {reason}",
                    hint="Attest that you own or are licensed for this video and its audio, then retry.")


def _lookup(c, asset_id: str):
    return c.execute("SELECT a.*, v.sha256 AS asset_sha256 FROM vs_video_asset v"
                     " JOIN vs_attestation a ON a.id = v.rights_attestation_id WHERE v.id=?", (asset_id,)).fetchone()


def _expired(a) -> bool:
    exp = source_rights._expiry(a["expires_at"]) if "expires_at" in a.keys() else None
    return exp is not None and exp <= source_rights._now()


def check_video_attestation(asset_id: str, purpose: str, actor: str = "system") -> dict:
    """Required before analysis, generation and export. Returns the attestation or raises RIGHTS_REQUIRED."""
    if not isinstance(asset_id, str) or not asset_id or purpose not in PURPOSES:
        raise L23Error(ErrorCode.INVALID_INPUT, f"asset_id and a purpose in {', '.join(PURPOSES)} are required")
    with store.transaction() as c:
        a = _lookup(c, asset_id)
        if a is None:
            # denial is audited in the same transaction, then the error is raised after commit
            err = _deny(c, actor, "vs.rights.denied", asset_id, "no attestation for this asset", purpose)
        elif a["revoked_at"] is not None:
            err = _deny(c, actor, "vs.rights.denied", asset_id, "attestation was revoked", purpose)
        elif not a["owns_or_licensed"]:
            err = _deny(c, actor, "vs.rights.denied", asset_id, "ownership not attested", purpose)
        else:
            if source_rights.revoked_since(a["asset_sha256"], a["created_at"]):  # POST /api/l23/source-rights/revoke {sha256}
                err = _deny(c, actor, "vs.rights.denied", asset_id, "attestation was revoked", purpose)
            elif _expired(a):
                err = _deny(c, actor, "vs.rights.denied", asset_id, "attestation has expired", purpose)
                err = L23Error(ErrorCode.CONSENT_REVOKED, err.message, hint=err.hint, status=403)
            else:
                return _row_dict(a)
    raise err


def check_reference_audio(asset_id: str, actor: str = "system") -> dict:
    """Gate for using the video's own soundtrack as generation reference (src_audio / cover). Needs a valid
    attestation with allow_reference_audio true and third-party music absent or separately licensed."""
    att = check_video_attestation(asset_id, "generation", actor)
    reason = None
    if not att["allow_reference_audio"]:
        reason = "reference use of the video's audio was not attested"
    elif att["third_party_music_present"] and not att["third_party_music_licensed"]:
        reason = "the soundtrack contains third-party music that is not separately licensed"
    if reason:
        with store.transaction() as c:
            err = _deny(c, actor, "vs.reference_audio.denied", asset_id, reason, "reference_audio")
        raise err
    with store.transaction() as c:
        store.audit(c, actor, "vs.reference_audio.allowed", asset_id, {"asset_id": asset_id})
    return att
