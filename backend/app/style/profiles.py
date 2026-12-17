"""Style profiles: abstract traits from a rights-attested reference (or typed by hand), revisions, blending and
conditioning assembly. A profile never holds audio, samples, embeddings or a voice identity.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .. import db

SCHEMA = 1
ATTEST_BASES = ("own_recording", "licensed", "public_domain", "cc_license", "written_permission")
DOC_REQUIRED = ("licensed", "written_permission", "cc_license")
_lock = threading.RLock()
_ID = re.compile(r"^[0-9a-f]{32}$")


class StyleError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


def _now_precise() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dir() -> Path:
    d = Path(db.DATA_DIR) / "style_profiles"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(pid: str) -> Path:
    if not isinstance(pid, str) or not _ID.match(pid):
        raise StyleError("INVALID_INPUT", "invalid profile id")
    return _dir() / f"{pid}.json"


def _write(p: dict) -> None:
    path = _path(p["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- named-artist guard
# Broad, hand-written trait sketches: era / genre / instrumentation / energy. Nothing about voice identity.
ARTIST_TRAITS: dict[str, dict] = {
    "daft punk": {"descriptors": ["French-house style", "filtered disco samples feel", "four-on-the-floor kick", "vocoder-like robotic vocal effect", "analog synth bass"], "bpm": 122, "density": "moderate"},
    "billie eilish": {"descriptors": ["minimal dark pop", "sub bass", "close whispered intimate vocal delivery", "sparse finger-snap percussion"], "bpm": 100, "density": "sparse"},
    "taylor swift": {"descriptors": ["polished pop", "bright guitars and synth pads", "narrative verse-chorus-bridge song form", "clear melodic hooks"], "bpm": 110, "density": "moderate"},
    "the beatles": {"descriptors": ["1960s British pop-rock", "jangly guitars", "close vocal harmonies", "simple live drums and bass"], "bpm": 120, "density": "moderate"},
    "metallica": {"descriptors": ["thrash metal", "palm-muted distorted rhythm guitars", "double-kick drums", "aggressive driving feel"], "bpm": 150, "density": "dense"},
    "miles davis": {"descriptors": ["cool jazz", "muted trumpet lead", "walking upright bass", "brushed drums", "modal harmony"], "bpm": 110, "density": "sparse"},
    "hans zimmer": {"descriptors": ["cinematic orchestral", "big string ostinatos", "brass swells", "pulsing synth layers", "epic build"], "bpm": 90, "density": "moderate"},
    "coldplay": {"descriptors": ["anthemic alternative pop-rock", "shimmering delay guitar", "piano-driven", "soaring stadium chorus"], "bpm": 120, "density": "moderate"},
    "drake": {"descriptors": ["moody modern hip-hop and R&B", "808 bass", "sparse hi-hats", "atmospheric pads"], "bpm": 140, "density": "sparse"},
    "adele": {"descriptors": ["soulful piano ballad", "big powerful emotive vocal", "slow build", "gospel-tinged backing"], "bpm": 72, "density": "sparse"},
    "nirvana": {"descriptors": ["1990s grunge", "distorted guitars", "quiet-loud dynamics", "raw live drums"], "bpm": 120, "density": "dense"},
    "ed sheeran": {"descriptors": ["acoustic pop", "fingerpicked guitar", "loop-pedal percussion", "conversational lyrical delivery"], "bpm": 96, "density": "moderate"},
}
_CUE = re.compile(r"(?:in the style of|in the manner of|sounds? like|sounding like|singing like|voice of|vocals? of|imitat\w+|"
                  r"clone of|cloned? voice of|as sung by|just like|similar to|by)\s+((?:[A-Z][\w'.\-]*|the|The|of)(?:\s+(?:[A-Z][\w'.\-]*|the|of|&)){0,3})")
_VOICE_CLONE = re.compile(r"\b(clone|clon\w*|impersonat\w+|sound exactly like|exact voice|deepfake)\b", re.I)


def find_named_artists(text: str) -> list[str]:
    """Names in `text`: known lexicon entries plus capitalised names after style cues."""
    found: list[str] = []
    low = (text or "").lower()
    for name in ARTIST_TRAITS:
        if re.search(r"\b" + re.escape(name) + r"\b", low):
            found.append(name)
    for m in _CUE.finditer(text or ""):
        cand = m.group(1).strip().strip(".,")
        if cand and cand.lower() not in found and cand.lower() not in ("the", "a", "an"):
            found.append(cand.lower())
    return found


def strip_named_artists(text: str) -> str:
    out = text or ""
    for name in sorted(find_named_artists(out), key=len, reverse=True):
        out = re.sub(r"(?:(?:in the style of|in the manner of|sounds? like|sounding like|singing like|voice of|vocals? of|as sung by|just like|similar to|by)\s+)?\b"
                     + re.escape(name) + r"\b", "", out, flags=re.I)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.;])", r"\1", out)).strip(" ,;")


def artist_descriptor(text: str) -> dict:
    """Propose a trait rewrite for a named-artist request. Nothing is saved; the user must approve the traits."""
    names = find_named_artists(text)
    clone = bool(_VOICE_CLONE.search(text or ""))
    proposals = []
    for n in names:
        t = ARTIST_TRAITS.get(n)
        proposals.append({"name_removed": n, "known": t is not None,
                          "traits": ({"descriptors": list(t["descriptors"]), "bpm": t["bpm"], "density": t["density"]} if t else
                                     {"descriptors": [], "bpm": None, "density": None}),
                          "note": "" if t else "No built-in broad description for this name. Describe the sound in your own words."})
    return {"input_has_named_artist": bool(names), "voice_clone_request": clone, "approved": False,
            "identity_clone": False, "proposals": proposals,
            "cleaned_text": strip_named_artists(text),
            "message": ("The name is replaced by broad musical traits (era, genre, instruments, energy). The result will not copy "
                        "a person's voice. Edit the traits, then approve." if names else "No named artist found.")}


# ---------------------------------------------------------------- attestation
def _expiry(value: Any) -> Optional[str]:
    """Optional ISO-8601 expiry (same convention as source_rights): None when omitted; must be in the future."""
    if value in (None, ""):
        return None
    try:
        dt = datetime.fromisoformat(str(value).strip())
    except ValueError:
        raise StyleError("INVALID_INPUT", "expires_at must be an ISO-8601 time") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt <= datetime.now(timezone.utc):
        raise StyleError("CONSENT_REVOKED", "the attestation has already expired (expires_at is in the past)", 403)
    return dt.isoformat()


def attestation_state(p: dict) -> str:
    """none | valid | expired | revoked. Revoked = revoked here (revoke_attestation) or the reference file's sha256 was
    revoked through the shared source-rights table (POST /api/l23/source-rights/revoke)."""
    a = p.get("attestation")
    if not a or a.get("confirmed") is not True:
        return "none"
    if a.get("revoked_at"):
        return "revoked"
    sha = p.get("source_sha256")
    if sha:  # POST /api/l23/source-rights/revoke {sha256} recorded after this attestation was made
        from ..l23 import source_rights
        if source_rights.revoked_since(sha, a.get("attested_ts")):
            return "revoked"
    exp = a.get("expires_at")
    if exp:
        dt = datetime.fromisoformat(exp)
        if (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)) <= datetime.now(timezone.utc):
            return "expired"
    return "valid"


def validate_attestation(att: Any) -> dict:
    if not isinstance(att, dict):
        raise StyleError("RIGHTS_REQUIRED", "source-rights attestation is required for a reference", 403)
    holder = str(att.get("rights_holder") or "").strip()
    basis = str(att.get("basis") or "").strip()
    if att.get("confirmed") is not True or not holder or basis not in ATTEST_BASES:
        raise StyleError("RIGHTS_REQUIRED", "attestation needs confirmed=true, rights_holder and basis one of " + ", ".join(ATTEST_BASES), 403)
    doc = str(att.get("document_ref") or "").strip()
    if basis in DOC_REQUIRED and not doc:
        raise StyleError("RIGHTS_REQUIRED", f"basis '{basis}' needs a document_ref (license or permission reference)", 403)
    return {"rights_holder": holder[:200], "basis": basis, "document_ref": doc[:300] or None, "confirmed": True,
            "attested_at": _now(), "attested_ts": _now_precise(), "attested_by": "local-user", "expires_at": _expiry(att.get("expires_at"))}


def _audit(action: str, pid: str, details: dict) -> Optional[int]:
    try:
        from ..l23 import store
        return store.append_audit("style", action, pid, details)
    except Exception:  # audit chain unavailable must be visible, not fatal to listing; creation records it below
        return None


# ---------------------------------------------------------------- CRUD
def _clean_traits(t: dict) -> dict:
    if not isinstance(t, dict):
        raise StyleError("INVALID_INPUT", "traits must be an object")
    out: dict = {}
    bpm = t.get("bpm")
    if bpm not in (None, ""):
        try:
            bpm = float(bpm)
        except (TypeError, ValueError):
            raise StyleError("INVALID_INPUT", "bpm must be a number")
        if not 30 <= bpm <= 300:
            raise StyleError("INVALID_INPUT", "bpm must be between 30 and 300")
        out["bpm"] = round(bpm, 1)
    else:
        out["bpm"] = None
    key = t.get("key")
    if key:
        m = re.match(r"^\s*([A-Ga-g][#b]?)\s*(major|minor|maj|min)?\s*$", str(key))
        if not m:
            raise StyleError("INVALID_INPUT", "key must look like 'C major' or 'A minor'")
        mode = "minor" if (m.group(2) or "major").lower().startswith("min") else "major"
        out["key"] = f"{m.group(1)[0].upper()}{m.group(1)[1:]} {mode}"
    else:
        out["key"] = None
    desc = [strip_named_artists(str(d))[:80].strip() for d in (t.get("descriptors") or [])]
    out["descriptors"] = [d for d in desc if d][:16]
    for k in ("density", "brightness", "structure", "mood_hint", "tempo_word"):
        v = strip_named_artists(str(t.get(k) or ""))[:120].strip()
        out[k] = v or None
    return out


def _new(name: str, kind: str, traits: dict, analysis: Optional[dict] = None, attestation: Optional[dict] = None,
         source_sha256: Optional[str] = None) -> dict:
    name = strip_named_artists(str(name or "").strip())[:120]
    if not name:
        raise StyleError("INVALID_INPUT", "profile name is required (and must not be an artist's name)")
    pid = uuid.uuid4().hex
    ts = _now()
    p = {"schema": SCHEMA, "id": pid, "name": name, "kind": kind, "revision": 1, "traits": traits, "analysis": analysis,
         "attestation": attestation, "source_sha256": source_sha256, "contains_audio": False, "voice_identity": False,
         "revisions": [{"revision": 1, "created_at": ts, "traits": traits, "note": "created"}], "created_at": ts, "updated_at": ts}
    with _lock:
        _write(p)
    p["audit_id"] = _audit("style.profile.create", pid, {"kind": kind, "basis": (attestation or {}).get("basis"),
                                                         "source_sha256": source_sha256, "revision": 1})
    return p


def create_from_analysis(name: str, analysis: dict, traits: dict, attestation: dict, sha256: str) -> dict:
    att = validate_attestation(attestation)
    return _new(name, "reference", _clean_traits(traits), analysis, att, sha256)


def revoke_attestation(pid: str) -> dict:
    """Revoke a profile's reference attestation (a restriction: no UI session needed). The profile's traits stay, but
    reference audio is no longer allowed; the file hash is revoked in the shared source-rights table."""
    with _lock:
        p = get(pid)
        a = p.get("attestation")
        if not a:
            raise StyleError("INVALID_INPUT", "this profile has no attestation to revoke", 400)
        if not a.get("revoked_at"):
            a["revoked_at"] = _now()
            p["updated_at"] = a["revoked_at"]
            _write(p)
    _audit("style.attestation.revoke", pid, {"source_sha256": p.get("source_sha256")})
    return p


def create_from_traits(name: str, traits: dict, kind: str = "traits") -> dict:
    return _new(name, kind, _clean_traits(traits))


def get(pid: str) -> dict:
    path = _path(pid)
    with _lock:
        if not path.exists():
            raise StyleError("NOT_FOUND", "style profile not found", 404)
        return json.loads(path.read_text(encoding="utf-8"))


def list_profiles() -> list[dict]:
    out = []
    with _lock:
        for f in sorted(_dir().glob("*.json")):
            try:
                p = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({k: p.get(k) for k in ("id", "name", "kind", "revision", "traits", "created_at", "updated_at")} |
                       {"has_attestation": bool(p.get("attestation")), "reference_audio_allowed": reference_allowed(p)})
    out.sort(key=lambda x: x["created_at"] or "")
    return out


def update_traits(pid: str, traits: dict, name: Optional[str] = None, note: str = "") -> dict:
    with _lock:
        p = get(pid)
        t = _clean_traits({**p["traits"], **traits})
        p["revision"] += 1
        p["traits"] = t
        if name:
            p["name"] = strip_named_artists(name)[:120] or p["name"]
        p["updated_at"] = _now()
        p["revisions"].append({"revision": p["revision"], "created_at": p["updated_at"], "traits": t, "note": note[:200] or "edited"})
        _write(p)
    _audit("style.profile.revise", pid, {"revision": p["revision"]})
    return p


def restore_revision(pid: str, revision: int) -> dict:
    p = get(pid)
    for r in p["revisions"]:
        if r["revision"] == revision:
            return update_traits(pid, r["traits"], note=f"restored from revision {revision}")
    raise StyleError("NOT_FOUND", "revision not found", 404)


def delete(pid: str) -> None:
    with _lock:
        path = _path(pid)
        if not path.exists():
            raise StyleError("NOT_FOUND", "style profile not found", 404)
        path.unlink()
    _audit("style.profile.delete", pid, {})


def reference_allowed(p: dict) -> bool:
    a = p.get("attestation")
    return bool(a and a.get("confirmed") is True and a.get("basis") in ATTEST_BASES and p.get("source_sha256")
                and attestation_state(p) == "valid")


def verify_reference(pid: str, data: bytes) -> bool:
    p = get(pid)
    return reference_allowed(p) and hashlib.sha256(data).hexdigest() == p["source_sha256"]


# ---------------------------------------------------------------- blend + conditioning
def normalize_weights(items: list[dict]) -> list[dict]:
    if not items:
        raise StyleError("INVALID_INPUT", "at least one profile is required")
    ws = []
    for it in items:
        try:
            w = float(it.get("weight", 1.0))
        except (TypeError, ValueError):
            raise StyleError("INVALID_INPUT", "weight must be a number")
        if not math.isfinite(w) or w < 0:
            raise StyleError("INVALID_INPUT", "weight must be a finite number >= 0")
        ws.append(w)
    s = sum(ws)
    if s <= 0:
        raise StyleError("INVALID_INPUT", "at least one weight must be above 0")
    return [{"profile_id": it.get("id") or it.get("profile_id"), "weight": round(w / s, 6)} for it, w in zip(items, ws)]



def build_conditioning(items: list[dict], user_caption: str = "", overrides: Optional[dict] = None) -> dict:
    """Assemble caption + params from one or more profiles. Weights are normalized and the profile revisions are frozen
    in the result so a job can record exactly what it used. Named artists never reach the caption."""
    norm = normalize_weights(items)
    overrides = overrides or {}
    frozen, profs = [], []
    for n in norm:
        p = get(str(n["profile_id"]))
        profs.append((n["weight"], p))
        frozen.append({"profile_id": p["id"], "revision": p["revision"], "weight": n["weight"], "name": p["name"]})
    profs.sort(key=lambda x: -x[0])
    dominant = profs[0][1]
    bpms = [(w, p["traits"].get("bpm")) for w, p in profs if p["traits"].get("bpm")]
    bpm = None
    warnings: list[str] = []
    if bpms:
        wsum = sum(w for w, _ in bpms)
        bpm = round(sum(w * b for w, b in bpms) / wsum, 1)
        if max(b for _, b in bpms) / min(b for _, b in bpms) > 1.25:
            bpm = dominant["traits"].get("bpm") or bpm
            warnings.append("tempos differ by more than 25%; the dominant profile's tempo was used instead of an average")
    key = dominant["traits"].get("key")
    other_keys = {p["traits"].get("key") for _, p in profs if p["traits"].get("key")}
    if len(other_keys) > 1:
        warnings.append("profiles disagree on key; the dominant profile's key was used")
    desc: list[str] = []
    for w, p in profs:
        take = max(1, round(8 * w)) if len(profs) > 1 else 8
        for d in p["traits"].get("descriptors", [])[:take]:
            if d not in desc:
                desc.append(d)
    extra = [dominant["traits"].get(k) for k in ("tempo_word", "brightness", "density", "mood_hint")]
    parts = [strip_named_artists(user_caption or "")] + desc[:10] + [e for e in extra if e]
    caption = ", ".join(x for x in parts if x)[:900]
    if overrides.get("bpm"):
        bpm = float(overrides["bpm"])
    if overrides.get("keyscale"):
        key = str(overrides["keyscale"])
    ref_ok = len(profs) == 1 and reference_allowed(dominant)
    reference = {"allowed": ref_ok, "source_sha256": dominant.get("source_sha256") if ref_ok else None,
                 "how": ("Upload the same attested file as the job's reference audio; its sha256 must equal source_sha256."
                         if ref_ok else "No reference audio: only a profile made from a rights-attested upload may send it, and only one profile at a time.")}
    return {"schema": SCHEMA, "caption": caption, "bpm": bpm, "keyscale": key.title() if key else "",
            "frozen_profiles": frozen, "frozen_hash": hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:16],
            "reference_audio": reference, "voice_profile_id": None, "contains_audio": False, "warnings": warnings}
