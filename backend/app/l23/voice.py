"""Voice module: profile lifecycle, consent-bound assets, rights-gated voice jobs, revocation/deletion, export gate.

Rules (CLAUDE.md, docs/PHASE01_PRD.md 3.4, docs/L23_RIGHTS_DESIGN.md):
  - A profile is enrolled 'disabled' (enrollment 'pending'). It becomes usable only through activate(), which needs a
    reviewer-approved consent AND (self/collaborator) a recorded challenge verified by a named reviewer. A checkbox
    is not consent; no API path activates without both.
  - Rights are checked at enrolment, asset intake, job submit, job start (use time), output commit and export.
  - Voice jobs refuse with a typed code unless rights pass and the runtime + verified weights are present
    (NOT_AVAILABLE). Nothing in this module produces or fabricates audio; only a runtime adapter can.
  - Revocation: queued voice jobs canceled, running ones cancel-requested, unpublished outputs and models
    quarantined. Deletion removes the private audio, models and outputs and trashes derived library tracks.
  - Audio is stored under DATA_DIR/l23_voice/<profile>/<sha256>.wav. No table or API response carries a path.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import uuid
import wave
from array import array
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .. import db
from . import rights, store, voice_runtime
from .errors import ErrorCode, L23Error

CHALLENGE_TTL = timedelta(minutes=10)
ROLES = ("challenge", "sample", "reference", "train", "holdout")
SOURCES = ("mic", "upload", "library")
KINDS = ("voice_convert", "voice_train", "voice_infer")
PURPOSE_FOR = {"voice_train": ("training",), "voice_convert": ("render", "preview"), "voice_infer": ("render", "preview")}
MAX_ASSET_BYTES = 200 * 1024 * 1024
MIN_SECONDS = {"challenge": 2.0, "sample": 3.0, "reference": 3.0, "train": 3.0, "holdout": 3.0}
MAX_SECONDS = {"challenge": 60.0, "sample": 600.0, "reference": 120.0, "train": 1800.0, "holdout": 600.0}
MAX_PREVIEW_S = 30.0
MIN_TRAIN_TOTAL_S = 60.0           # hard floor; PRD project target is 10-30 min (warned below 600 s)
PITCH_LIMIT = 24                    # explicit semitone shift, -24..+24

_WORDS = {
    "en": ["amber", "river", "seven", "lantern", "maple", "harbor", "violet", "copper", "meadow", "falcon", "cedar",
           "orbit", "willow", "thunder", "silver", "garden", "marble", "canyon", "velvet", "pepper"],
    "bn": ["আকাশ", "নদী", "সাত", "প্রদীপ", "বাগান", "পাহাড়", "বৃষ্টি", "সোনালি", "মেঘ", "ফুল", "চাঁদ",
           "পাখি", "সাগর", "বাতাস", "আলো", "গান", "সবুজ", "তারা", "ঝড়", "কলম"],
}
_DIGITS = {"en": "0123456789", "bn": "০১২৩৪৫৬৭৮৯"}


# --- paths ---------------------------------------------------------------------------------------------------------
def _root() -> Path:
    from .. import storage
    return storage.active_path("voice_profiles", Path(db.DATA_DIR) / "l23_voice")


def profile_dir(profile_id: str) -> Path:
    return _root() / profile_id


def _quarantine_dir(profile_id: str) -> Path:
    return _root() / "_quarantine" / profile_id


def _asset_file(profile_id: str, sha: str) -> Path:
    return profile_dir(profile_id) / f"{sha}.wav"


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_")
    try:
        with open(fd, "wb") as f:
            f.write(data)
        Path(tmp).replace(dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --- audio intake (PCM WAV only; analysis with the stdlib) --------------------------------------------------------
def _pcm16(raw: bytes, width: int) -> array:
    if width == 2:
        a = array("h", raw[: len(raw) // 2 * 2])
    elif width == 3:
        n = len(raw) // 3
        hi = bytearray(n * 2)
        hi[0::2] = raw[1: n * 3: 3]
        hi[1::2] = raw[2: n * 3: 3]
        a = array("h", bytes(hi))
    elif width == 4:
        a32 = array("i", raw[: len(raw) // 4 * 4])
        a = array("h", (x >> 16 for x in a32))
    else:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "only 16/24/32-bit PCM WAV is accepted")
    return a


def analyse_wav(data: bytes, trim_start_s: float = 0.0, trim_end_s: Optional[float] = None) -> tuple[bytes, dict]:
    """Validate a PCM WAV, apply an optional trim, return (wav bytes, quality report). Rejects anything else."""
    if len(data) > MAX_ASSET_BYTES:
        raise L23Error(ErrorCode.INVALID_INPUT, "audio file is too large")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "audio must be a PCM WAV file (checked by content)",
                       hint="Record in the app or export 16/24-bit PCM WAV, then upload.")
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if ch not in (1, 2) or width not in (2, 3, 4) or not (16000 <= sr <= 96000):
                raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "WAV must be mono/stereo, 16-32 bit PCM, 16-96 kHz")
            start = int(max(0.0, float(trim_start_s)) * sr)
            end = n if trim_end_s is None else min(n, int(float(trim_end_s) * sr))
            if end <= start:
                raise L23Error(ErrorCode.INVALID_INPUT, "trim range is empty")
            w.setpos(start)
            raw = w.readframes(end - start)
    except wave.Error as exc:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, f"unreadable WAV: {exc}") from None
    frames = len(raw) // (ch * width)
    out = io.BytesIO()
    with wave.open(out, "wb") as w2:
        w2.setnchannels(ch)
        w2.setsampwidth(width)
        w2.setframerate(sr)
        w2.writeframes(raw)
    pcm = _pcm16(raw, width)
    step = max(1, len(pcm) // 2_000_000)
    sub = pcm[::step] if step > 1 else pcm
    cnt = max(1, len(sub))
    peak = max((abs(x) for x in sub), default=0)
    rms = math.sqrt(sum(x * x for x in sub) / cnt) if len(sub) else 0.0
    clip = sum(1 for x in sub if abs(x) >= 32700) / cnt
    silent = sum(1 for x in sub if abs(x) < 33) / cnt          # below about -60 dBFS
    db_ = (lambda v: round(20 * math.log10(v / 32768.0), 2) if v > 0 else None)
    q = {"sample_rate": sr, "channels": ch, "bits": width * 8, "duration_s": round(frames / sr, 3),
         "peak_dbfs": db_(peak), "rms_dbfs": db_(rms), "clip_fraction": round(clip, 5),
         "silence_fraction": round(silent, 4), "warnings": []}
    if rms == 0 or (q["rms_dbfs"] is not None and q["rms_dbfs"] < -60):
        raise L23Error(ErrorCode.QC_FAILED, "the recording is silent")
    if clip > 0.001:
        q["warnings"].append("clipping detected")
    if silent > 0.5:
        q["warnings"].append("more than half of the recording is near-silent")
    if sr < 32000:
        q["warnings"].append("sample rate below 32 kHz limits conversion quality")
    return out.getvalue(), q


def _ffmpeg_to_wav(src: Path) -> bytes:
    """Decode a library file to PCM WAV with ffmpeg (argument list, never a shell string)."""
    from ..api.routes_yue2_upload import get_ffmpeg_bin
    ff = get_ffmpeg_bin()
    if not ff:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "this library file is not WAV and ffmpeg is not available")
    try:
        r = subprocess.run([ff, "-nostdin", "-v", "error", "-i", str(src), "-f", "wav", "-acodec", "pcm_s16le", "-"],
                           capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "ffmpeg could not decode the library file") from None
    if r.returncode != 0 or not r.stdout:
        raise L23Error(ErrorCode.UNSUPPORTED_MEDIA, "ffmpeg could not decode the library file")
    return r.stdout


# --- helpers -------------------------------------------------------------------------------------------------------
def _audit(c: sqlite3.Connection, actor: str, action: str, subject: str, details: Optional[dict] = None) -> None:
    store._append_audit(c, actor, action, subject, details)


def _profile(c: sqlite3.Connection, profile_id: str) -> sqlite3.Row:
    r = c.execute("SELECT * FROM voice_profile WHERE id=?", (str(profile_id),)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown voice profile id", status=404)
    if r["deleted_at"]:
        raise L23Error(ErrorCode.CONSENT_REVOKED, "this voice profile was deleted")
    return r


def _consent(c: sqlite3.Connection, consent_id: str) -> sqlite3.Row:
    r = c.execute("SELECT * FROM consent_record WHERE id=?", (consent_id,)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown consent id")
    return r


def _consent_usable(r: sqlite3.Row, now: Optional[datetime] = None) -> None:
    if r["status"] == "revoked" or r["revoked_at"]:
        raise L23Error(ErrorCode.CONSENT_REVOKED, "consent was revoked")
    exp = store.parse_ts(r["expires_at"])
    if exp is not None and exp <= (now or datetime.now(timezone.utc)):
        raise L23Error(ErrorCode.CONSENT_REVOKED, "consent has expired")
    if r["status"] == "rejected":
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "consent was rejected by the reviewer")


def _jl(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _move_to_quarantine(profile_id: str, name: str) -> None:
    src = profile_dir(profile_id) / name
    if src.exists():
        q = _quarantine_dir(profile_id)
        q.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(q / name))


# --- enrolment (VOX-001, VOX-002) ----------------------------------------------------------------------------------
def enroll(name: str, owner: str, consent_id: str, actor: str = "ui") -> dict:
    """Create a profile bound to a recorded consent. It starts disabled; activate() is the only way to use it."""
    if not isinstance(name, str) or not name.strip() or not isinstance(owner, str) or not owner.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "name and owner are required")
    pid = uuid.uuid4().hex
    with db._lock:
        c = store.conn()
        cr = _consent(c, consent_id)
        _consent_usable(cr)
        c.execute("INSERT INTO voice_profile (id, name, owner, consent_id, model_version, status, created_at,"
                  " enrollment) VALUES (?,?,?,?, '', 'disabled', ?, 'pending')",
                  (pid, name.strip()[:120], owner.strip()[:120], consent_id, store.now_iso()))
        _audit(c, actor, "voice.enroll", pid, {"consent_id": consent_id, "kind": cr["kind"]})
        c.commit()
    return get_profile(pid)


def issue_challenge(profile_id: str, language: str = "en", actor: str = "ui") -> dict:
    """A random phrase the singer must read live; any earlier open challenge of the profile expires."""
    if language not in _WORDS:
        raise L23Error(ErrorCode.INVALID_INPUT, "language must be en or bn")
    words = [secrets.choice(_WORDS[language]) for _ in range(4)]
    digits = "".join(secrets.choice(_DIGITS[language]) for _ in range(4))
    phrase = " ".join(words[:2] + [digits] + words[2:])
    cid, now = uuid.uuid4().hex, datetime.now(timezone.utc)
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        if p["status"] == "revoked":
            raise L23Error(ErrorCode.CONSENT_REVOKED, "consent for this voice was revoked")
        c.execute("UPDATE voice_challenge SET status='expired' WHERE profile_id=? AND status IN ('issued','recorded')",
                  (profile_id,))
        c.execute("INSERT INTO voice_challenge (id, profile_id, phrase, language, issued_at, expires_at, status)"
                  " VALUES (?,?,?,?,?,?, 'issued')",
                  (cid, profile_id, phrase, language, store.now_iso(now), store.now_iso(now + CHALLENGE_TTL)))
        _audit(c, actor, "voice.challenge_issue", profile_id, {"challenge_id": cid, "language": language})
        c.commit()
    return {"id": cid, "profile_id": profile_id, "phrase": phrase, "language": language,
            "expires_at": store.now_iso(now + CHALLENGE_TTL)}


def add_asset(profile_id: str, data: bytes, role: str, source: str, take_id: Optional[str] = None,
              challenge_id: Optional[str] = None, provenance: Optional[dict] = None,
              trim_start_s: float = 0.0, trim_end_s: Optional[float] = None, actor: str = "ui") -> dict:
    """Store one private recording for the profile (VOX-003/004). Challenge and enrolment samples are accepted while
    the profile is pending; reference/train/holdout need an active profile whose consent covers the use."""
    if role not in ROLES:
        raise L23Error(ErrorCode.INVALID_INPUT, f"role must be one of {', '.join(ROLES)}")
    if source not in SOURCES:
        raise L23Error(ErrorCode.INVALID_INPUT, f"source must be one of {', '.join(SOURCES)}")
    if role == "challenge" and source != "mic":
        raise L23Error(ErrorCode.INVALID_INPUT, "a challenge must be recorded live with the microphone")
    wav, q = analyse_wav(data, trim_start_s, trim_end_s)
    if not (MIN_SECONDS[role] <= q["duration_s"] <= MAX_SECONDS[role]):
        raise L23Error(ErrorCode.QC_FAILED, f"{role} recordings must be {MIN_SECONDS[role]:g}-{MAX_SECONDS[role]:g} s")
    sha = hashlib.sha256(wav).hexdigest()
    aid = uuid.uuid4().hex
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        if p["status"] == "revoked":
            raise L23Error(ErrorCode.CONSENT_REVOKED, "consent for this voice was revoked")
        if role in ("reference", "train", "holdout"):
            _intake_rights(profile_id, ("training",) if role != "reference" else ("render", "preview"))
        ch_row = None
        if role == "challenge":
            if not challenge_id:
                raise L23Error(ErrorCode.INVALID_INPUT, "challenge_id is required for a challenge recording")
            ch_row = c.execute("SELECT * FROM voice_challenge WHERE id=? AND profile_id=?",
                               (challenge_id, profile_id)).fetchone()
            if ch_row is None or ch_row["status"] != "issued":
                raise L23Error(ErrorCode.INVALID_INPUT, "challenge is unknown, already used or expired")
            if store.parse_ts(ch_row["expires_at"]) <= datetime.now(timezone.utc):
                c.execute("UPDATE voice_challenge SET status='expired' WHERE id=?", (challenge_id,))
                c.commit()
                raise L23Error(ErrorCode.INVALID_INPUT, "challenge expired; request a new one")
        if c.execute("SELECT 1 FROM voice_asset WHERE profile_id=? AND sha256=? AND status='active'",
                     (profile_id, sha)).fetchone():
            raise L23Error(ErrorCode.INVALID_INPUT, "this exact recording is already stored for the profile")
        _atomic_write(_asset_file(profile_id, sha), wav)
        prov = dict(provenance or {})
        prov.update(source=source, quality=q)
        c.execute("INSERT INTO voice_asset (id, profile_id, role, source, take_id, sha256, sample_rate, channels,"
                  " duration_s, provenance, status, created_at) VALUES (?,?,?,?,?,?,?,?,?,?, 'active', ?)",
                  (aid, profile_id, role, source, str(take_id or aid)[:64], sha, q["sample_rate"], q["channels"],
                   q["duration_s"], _jl(prov), store.now_iso()))
        if ch_row is not None:
            c.execute("UPDATE voice_challenge SET status='recorded', asset_id=? WHERE id=?", (aid, challenge_id))
        _audit(c, actor, "voice.asset_add", profile_id, {"asset_id": aid, "role": role, "source": source,
                                                         "sha256": sha, "duration_s": q["duration_s"]})
        c.commit()
    return get_asset(aid)


_NO_PROJECT = "consent does not cover this project"  # rights.check_voice_use message; the project is chosen per job


def _intake_rights(profile_id: str, purposes: tuple[str, ...]) -> None:
    """At intake the purpose must be granted (any one of `purposes`); the project is checked again per job."""
    last: Optional[L23Error] = None
    for purpose in purposes:
        try:
            rights.check_voice_use(profile_id, purpose, None)
            return
        except L23Error as exc:
            if exc.code == ErrorCode.RIGHTS_REQUIRED and exc.message == _NO_PROJECT:
                return
            if exc.code == ErrorCode.CONSENT_REVOKED:
                raise
            last = exc
    raise last  # type: ignore[misc]


def add_asset_from_library(profile_id: str, track_id: int, role: str, stem: Optional[str] = None,
                           actor: str = "ui") -> dict:
    """VOX-003: use a library track (or its separated vocals stem) as a voice asset, keeping its provenance.
    The track path comes from the library DB, never from the caller."""
    row = db.get_track(int(track_id))
    if row is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown track id", status=404)
    if stem is not None:
        if stem != "vocals":
            raise L23Error(ErrorCode.INVALID_INPUT, "only the vocals stem can be used for a voice")
        stems = json.loads(row["stems_json"] or "{}") if row["stems_json"] else {}
        src = Path(stems["vocals"]) if stems.get("vocals") else None
        if src is None or not src.is_file():
            raise L23Error(ErrorCode.INVALID_INPUT, "the track has no separated vocals stem",
                           hint="Run stem separation on the track first, then pick its vocals stem.")
    else:
        src = Path(row["audio_path"])
        if not src.is_file():
            raise L23Error(ErrorCode.INVALID_INPUT, "track audio not found", status=404)
    data = src.read_bytes()
    if data[:4] != b"RIFF":
        data = _ffmpeg_to_wav(src)
    from . import source_rights  # WP-03: an uploaded track needs a valid (not missing / expired / revoked) attestation
    source_rights.gate_track(row, "voice_asset", actor)
    prov = {"track_id": int(track_id), "track_model": row["model"], "stem": stem,
            "track_created_at": row["created_at"]}
    return add_asset(profile_id, data, role, "library", take_id=f"track-{int(track_id)}", provenance=prov,
                     actor=actor)


def asset_audio(profile_id: str, asset_id: str) -> Path:
    """Private preview for the trusted UI. Quarantined/deleted assets are not served."""
    with db._lock:
        c = store.conn()
        _profile(c, profile_id)
        a = c.execute("SELECT * FROM voice_asset WHERE id=? AND profile_id=?", (asset_id, profile_id)).fetchone()
    if a is None or a["status"] != "active":
        raise L23Error(ErrorCode.INVALID_INPUT, "asset not available", status=404)
    p = _asset_file(profile_id, a["sha256"])
    if not p.is_file():
        raise L23Error(ErrorCode.INVALID_INPUT, "asset file missing", status=404)
    return p


def verify_challenge(challenge_id: str, decision: str, reviewer: str, actor: Optional[str] = None) -> dict:
    """A named reviewer listens to the live recording and confirms the phrase was read (trusted UI only)."""
    if decision not in ("verify", "reject"):
        raise L23Error(ErrorCode.INVALID_INPUT, "decision must be verify or reject")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "reviewer is required")
    with db._lock:
        c = store.conn()
        r = c.execute("SELECT * FROM voice_challenge WHERE id=?", (challenge_id,)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown challenge id", status=404)
        _profile(c, r["profile_id"])
        if r["status"] != "recorded":
            raise L23Error(ErrorCode.INVALID_INPUT, f"challenge is {r['status']}; only a recorded challenge can be reviewed")
        st = "verified" if decision == "verify" else "rejected"
        c.execute("UPDATE voice_challenge SET status=?, verified_by=?, verified_at=? WHERE id=?",
                  (st, reviewer.strip(), store.now_iso(), challenge_id))
        _audit(c, reviewer.strip(), f"voice.challenge_{decision}", r["profile_id"], {"challenge_id": challenge_id})
        c.commit()
    return {"id": challenge_id, "status": st}


def activate(profile_id: str, reviewer: str) -> dict:
    """Make a pending profile usable: needs an approved, unexpired consent and, for self/collaborator, a verified
    live challenge recorded for this profile."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise L23Error(ErrorCode.INVALID_INPUT, "reviewer is required")
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        cr = _consent(c, p["consent_id"])
        _consent_usable(cr)
        if cr["status"] != "approved" or not cr["reviewer"]:
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "the consent has not been approved by a reviewer")
        if cr["kind"] in ("self", "collaborator"):
            ok = c.execute("SELECT 1 FROM voice_challenge WHERE profile_id=? AND status='verified'",
                           (profile_id,)).fetchone()
            if not ok:
                raise L23Error(ErrorCode.RIGHTS_REQUIRED, "no verified live challenge for this voice",
                               hint="Issue a challenge, record it with the singer present, and have a reviewer verify it.")
        if cr["kind"] == "collaborator" and not (cr["document_ref"] or "").strip():
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "a collaborator voice needs the signed consent reference")
        c.execute("UPDATE voice_profile SET status='active', enrollment='active' WHERE id=?", (profile_id,))
        _audit(c, reviewer.strip(), "voice.activate", profile_id, {"consent_id": p["consent_id"], "kind": cr["kind"]})
        c.commit()
    return get_profile(profile_id)


def rebind_consent(profile_id: str, consent_id: str, reviewer: str) -> dict:
    """VOX-005: reuse a profile under a new reviewed consent of the same person; the revision number goes up and
    every later job/output records it."""
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        old = _consent(c, p["consent_id"])
        new = _consent(c, consent_id)
        _consent_usable(new)
        if new["status"] != "approved":
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "the new consent has not been approved by a reviewer")
        if new["subject_name"].strip().casefold() != old["subject_name"].strip().casefold() or new["kind"] != old["kind"]:
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "the new consent is for a different person or enrolment kind")
        if consent_id == p["consent_id"]:
            raise L23Error(ErrorCode.INVALID_INPUT, "the profile already uses this consent")
        rev = int(p["consent_revision"]) + 1
        status = "active" if p["enrollment"] in ("active", "legacy") else p["status"]
        c.execute("UPDATE voice_profile SET consent_id=?, consent_revision=?, status=? WHERE id=?",
                  (consent_id, rev, status, profile_id))
        _audit(c, reviewer, "voice.consent_rebind", profile_id,
               {"from_consent": p["consent_id"], "to_consent": consent_id, "consent_revision": rev})
        c.commit()
    return get_profile(profile_id)


def update_settings(profile_id: str, pitch_shift: Optional[int] = None, range_low_midi: Optional[int] = None,
                    range_high_midi: Optional[int] = None, actor: str = "ui") -> dict:
    """VOX-010 defaults: explicit semitone shift and the singer's comfortable range (MIDI note numbers)."""
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        ps = p["pitch_shift"] if pitch_shift is None else pitch_shift
        lo = p["range_low_midi"] if range_low_midi is None else range_low_midi
        hi = p["range_high_midi"] if range_high_midi is None else range_high_midi
        _check_pitch(ps)
        for v in (lo, hi):
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 127):
                raise L23Error(ErrorCode.INVALID_INPUT, "range must be MIDI note numbers 0-127")
        if lo is not None and hi is not None and lo >= hi:
            raise L23Error(ErrorCode.INVALID_INPUT, "range_low_midi must be below range_high_midi")
        c.execute("UPDATE voice_profile SET pitch_shift=?, range_low_midi=?, range_high_midi=? WHERE id=?",
                  (ps, lo, hi, profile_id))
        _audit(c, actor, "voice.settings", profile_id, {"pitch_shift": ps, "range": [lo, hi]})
        c.commit()
    return get_profile(profile_id)


def _check_pitch(v: Any) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not -PITCH_LIMIT <= v <= PITCH_LIMIT:
        raise L23Error(ErrorCode.INVALID_INPUT, f"pitch_shift must be a whole number of semitones, -{PITCH_LIMIT}..{PITCH_LIMIT}")
    return v


# --- reads ---------------------------------------------------------------------------------------------------------
def get_asset(asset_id: str) -> dict:
    with db._lock:
        r = store.conn().execute("SELECT * FROM voice_asset WHERE id=?", (asset_id,)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown asset id", status=404)
    d = dict(r)
    d["provenance"] = json.loads(d["provenance"])
    return d


def get_profile(profile_id: str) -> dict:
    """Metadata only (no paths, no audio): profile, consent summary, challenges, assets, models, jobs, outputs."""
    with db._lock:
        c = store.conn()
        r = c.execute("SELECT * FROM voice_profile WHERE id=?", (profile_id,)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown voice profile id", status=404)
        cr = c.execute("SELECT id, kind, status, expires_at, revoked_at, allowed_purposes, allowed_projects, commercial"
                       " FROM consent_record WHERE id=?", (r["consent_id"],)).fetchone()
        rows = lambda q: [dict(x) for x in c.execute(q, (profile_id,)).fetchall()]  # noqa: E731
        ch = rows("SELECT id, language, issued_at, expires_at, status, verified_by, verified_at FROM voice_challenge"
                  " WHERE profile_id=? ORDER BY issued_at")
        assets = rows("SELECT id, role, source, take_id, sha256, sample_rate, channels, duration_s, status, created_at"
                      " FROM voice_asset WHERE profile_id=? ORDER BY created_at")
        models = rows("SELECT id, runtime, status, model_sha256, index_sha256, consent_revision, approved_by, created_at"
                      " FROM voice_model WHERE profile_id=? ORDER BY created_at")
        jobs = rows("SELECT id, kind, runtime, purpose, status, error_code, consent_revision, created_at FROM voice_job"
                    " WHERE profile_id=? ORDER BY created_at")
        outs = rows("SELECT id, job_id, status, sha256, consent_revision, created_at, exported_at FROM voice_output"
                    " WHERE profile_id=? ORDER BY created_at")
    prof = {k: r[k] for k in ("id", "name", "owner", "consent_id", "model_version", "status", "enrollment",
                              "consent_revision", "pitch_shift", "range_low_midi", "range_high_midi", "created_at",
                              "deleted_at")}
    consent = None
    if cr is not None:
        consent = dict(cr)
        consent["allowed_purposes"] = json.loads(consent["allowed_purposes"])
        consent["allowed_projects"] = json.loads(consent["allowed_projects"])
        consent["commercial"] = bool(consent["commercial"])
    return {**prof, "consent": consent, "challenges": ch, "assets": assets, "models": models, "jobs": jobs,
            "outputs": outs}


# --- revocation hook (called by rights.revoke inside its transaction) ----------------------------------------------
def on_revoke_locked(c: sqlite3.Connection, profile_ids: list[str]) -> dict:
    """VOX-011: queued voice jobs denied (canceled), running ones cancel-requested, unpublished outputs and models
    quarantined (files moved out of the live folder). Exported outputs cannot be recalled; they stay 'exported'."""
    res = {"voice_jobs_canceled": [], "voice_jobs_cancel_requested": [], "outputs_quarantined": [],
           "models_quarantined": []}
    if not profile_ids:
        return res
    ts = store.now_iso()
    for pid in profile_ids:
        for j in c.execute("SELECT id, status FROM voice_job WHERE profile_id=? AND status IN ('queued','running')",
                           (pid,)).fetchall():
            if j["status"] == "queued":
                c.execute("UPDATE voice_job SET status='canceled', error_code='CONSENT_REVOKED', updated_at=? WHERE id=?",
                          (ts, j["id"]))
                res["voice_jobs_canceled"].append(j["id"])
            else:
                c.execute("UPDATE voice_job SET status='cancel_requested', error_code='CONSENT_REVOKED', updated_at=?"
                          " WHERE id=?", (ts, j["id"]))
                res["voice_jobs_cancel_requested"].append(j["id"])
        for o in c.execute("SELECT id, sha256 FROM voice_output WHERE profile_id=? AND status='unpublished'",
                           (pid,)).fetchall():
            c.execute("UPDATE voice_output SET status='quarantined' WHERE id=?", (o["id"],))
            _move_to_quarantine(pid, f"out_{o['sha256']}.wav")
            res["outputs_quarantined"].append(o["id"])
        for m in c.execute("SELECT id, model_sha256, index_sha256 FROM voice_model WHERE profile_id=? AND status IN"
                           " ('pending_approval','approved')", (pid,)).fetchall():
            c.execute("UPDATE voice_model SET status='quarantined' WHERE id=?", (m["id"],))
            for h, ext in ((m["model_sha256"], "pth"), (m["index_sha256"], "index")):
                if h:
                    _move_to_quarantine(pid, f"model_{h}.{ext}")
            res["models_quarantined"].append(m["id"])
    return res


# --- deletion (VOX-011) --------------------------------------------------------------------------------------------
def delete_profile(profile_id: str, actor: str) -> dict:
    """Remove the private recordings, models, outputs and caches of a voice; trash library tracks derived from it.
    Metadata rows stay (scrubbed) so the audit chain keeps its subjects. Returns affected job ids for the queue."""
    with db._lock:
        c = store.conn()
        p = _profile(c, profile_id)
        ts = store.now_iso()
        res = on_revoke_locked(c, [profile_id])
        gen_jobs = rights._jobs_for_profiles(c, [profile_id])
        counts = {}
        for t in ("voice_asset", "voice_output"):
            counts[t] = c.execute(f"UPDATE {t} SET status='deleted' WHERE profile_id=? AND status!='deleted'",
                                  (profile_id,)).rowcount
        counts["voice_model"] = c.execute("UPDATE voice_model SET status='deleted' WHERE profile_id=?",
                                          (profile_id,)).rowcount
        c.execute("UPDATE voice_challenge SET status='expired' WHERE profile_id=? AND status IN ('issued','recorded')",
                  (profile_id,))
        c.execute("UPDATE voice_profile SET name='[deleted]', owner='[deleted]', status='revoked', enrollment='deleted',"
                  " deleted_at=? WHERE id=?", (ts, profile_id))
        trashed = []
        for t in c.execute("SELECT id FROM tracks WHERE deleted_at IS NULL AND"
                           " json_extract(params_json, '$.l23_voice.voice_profile_id') = ?", (profile_id,)).fetchall() \
                if _has_tracks(c) else []:
            c.execute("UPDATE tracks SET deleted_at=? WHERE id=?", (ts, t["id"]))
            trashed.append(int(t["id"]))
        _audit(c, actor, "voice.delete", profile_id, {**res, **counts, "library_tracks_trashed": trashed,
                                                      "gen_jobs_to_cancel": gen_jobs, "name_was_scrubbed": True})
        c.commit()
    for d in (profile_dir(profile_id), _quarantine_dir(profile_id)):
        shutil.rmtree(d, ignore_errors=True)
    return {"profile_id": profile_id, "deleted_at": ts, **res, **counts, "library_tracks_trashed": trashed,
            "gen_jobs_to_cancel": gen_jobs,
            "note": "Files already exported outside the app cannot be recalled."}


def _has_tracks(c: sqlite3.Connection) -> bool:
    return c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tracks'").fetchone() is not None


# --- voice jobs (VOX-006..010) -------------------------------------------------------------------------------------
_PARAM_KEYS = {
    "voice_convert": {"source_asset_id", "reference_asset_id", "pitch_shift", "preview_seconds", "diffusion_steps"},
    "voice_train": {"train_asset_ids", "holdout_asset_ids", "epochs", "sample_rate"},
    "voice_infer": {"model_id", "source_asset_id", "pitch_shift", "index_rate", "preview_seconds"},
}


def _asset_row(c: sqlite3.Connection, profile_id: str, asset_id: Any, roles: tuple[str, ...]) -> sqlite3.Row:
    a = c.execute("SELECT * FROM voice_asset WHERE id=?", (str(asset_id),)).fetchone()
    if a is None or a["status"] != "active":
        raise L23Error(ErrorCode.INVALID_INPUT, f"asset {asset_id} is not available")
    if a["role"] not in roles:
        raise L23Error(ErrorCode.INVALID_INPUT, f"asset {asset_id} has role {a['role']}, expected {'/'.join(roles)}")
    if a["profile_id"] != profile_id:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "asset belongs to another voice profile")
    return a


def _validate_params(c: sqlite3.Connection, kind: str, profile: sqlite3.Row, purpose: str, params: dict) -> tuple[dict, list[str]]:
    if not isinstance(params, dict):
        raise L23Error(ErrorCode.INVALID_INPUT, "params must be an object")
    extra = set(params) - _PARAM_KEYS[kind]
    if extra:
        raise L23Error(ErrorCode.INVALID_INPUT, f"unknown params: {', '.join(sorted(extra))}")
    pid, warnings, out = profile["id"], [], {}
    if kind in ("voice_convert", "voice_infer"):
        # the source is a sung guide performance; its own rights come from the library/source-rights layer
        src = c.execute("SELECT * FROM voice_asset WHERE id=?", (str(params.get("source_asset_id")),)).fetchone()
        if src is None or src["status"] != "active" or src["profile_id"] != pid or src["role"] not in ("sample", "reference", "holdout"):
            raise L23Error(ErrorCode.INVALID_INPUT, "source_asset_id must be an active guide recording of this profile's project")
        out["source_asset_id"] = src["id"]
        out["pitch_shift"] = _check_pitch(params.get("pitch_shift", profile["pitch_shift"]))
        ps = params.get("preview_seconds")
        if purpose == "preview" or ps is not None:
            if not isinstance(ps, (int, float)) or isinstance(ps, bool) or not 1 <= ps <= MAX_PREVIEW_S:
                raise L23Error(ErrorCode.INVALID_INPUT, f"preview_seconds must be 1-{MAX_PREVIEW_S:g} for a dry preview")
            out["preview_seconds"] = float(ps)
        lo, hi = profile["range_low_midi"], profile["range_high_midi"]
        if lo is not None and hi is not None and abs(out["pitch_shift"]) > (hi - lo):
            warnings.append("pitch shift is larger than the singer's recorded range span")
    if kind == "voice_convert":
        ref = _asset_row(c, pid, params.get("reference_asset_id"), ("reference",))
        out["reference_asset_id"] = ref["id"]
        steps = params.get("diffusion_steps", 30)
        if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 200:
            raise L23Error(ErrorCode.INVALID_INPUT, "diffusion_steps must be 1-200")
        out["diffusion_steps"] = steps
    elif kind == "voice_infer":
        m = c.execute("SELECT * FROM voice_model WHERE id=?", (str(params.get("model_id")),)).fetchone()
        if m is None or m["profile_id"] != pid:
            raise L23Error(ErrorCode.INVALID_INPUT, "model_id is not a model of this voice profile")
        if m["status"] != "approved":
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, f"model is {m['status']}; only a singer-approved model can be used")
        if m["runtime"] != "rvc" or not m["model_sha256"] or not m["index_sha256"]:
            raise L23Error(ErrorCode.INVALID_INPUT, "model is not a complete RVC model+index")
        for h, ext in ((m["model_sha256"], "pth"), (m["index_sha256"], "index")):
            f = profile_dir(pid) / f"model_{h}.{ext}"
            if not f.is_file() or voice_runtime.sha256_file(f) != h:
                raise L23Error(ErrorCode.MODEL_MISSING, "model or index file is missing or its hash does not match")
        out["model_id"] = m["id"]
        ir = params.get("index_rate", 0.5)
        if not isinstance(ir, (int, float)) or isinstance(ir, bool) or not 0 <= ir <= 1:
            raise L23Error(ErrorCode.INVALID_INPUT, "index_rate must be 0-1")
        out["index_rate"] = float(ir)
    elif kind == "voice_train":
        tr = params.get("train_asset_ids") or []
        ho = params.get("holdout_asset_ids") or []
        if not isinstance(tr, list) or not isinstance(ho, list) or not tr or not ho:
            raise L23Error(ErrorCode.INVALID_INPUT, "train_asset_ids and holdout_asset_ids must be non-empty lists")
        trs = [_asset_row(c, pid, a, ("train",)) for a in tr]
        hos = [_asset_row(c, pid, a, ("holdout",)) for a in ho]
        if {a["take_id"] for a in trs} & {a["take_id"] for a in hos} or {a["sha256"] for a in trs} & {a["sha256"] for a in hos}:
            raise L23Error(ErrorCode.INVALID_INPUT, "held-out clips must come from takes not used for training")
        total = sum(a["duration_s"] for a in trs)
        if total < MIN_TRAIN_TOTAL_S:
            raise L23Error(ErrorCode.QC_FAILED, f"training audio is {total:.0f} s; at least {MIN_TRAIN_TOTAL_S:.0f} s needed")
        if total < 600:
            warnings.append("less than 10 minutes of training audio; the project target is 10-30 minutes")
        ep = params.get("epochs", 200)
        sr = params.get("sample_rate", 40000)
        if not isinstance(ep, int) or isinstance(ep, bool) or not 1 <= ep <= 1000:
            raise L23Error(ErrorCode.INVALID_INPUT, "epochs must be 1-1000")
        if sr not in (40000, 48000):
            raise L23Error(ErrorCode.INVALID_INPUT, "sample_rate must be 40000 or 48000")
        out.update(train_asset_ids=[a["id"] for a in trs], holdout_asset_ids=[a["id"] for a in hos], epochs=ep,
                   sample_rate=sr, train_seconds=round(total, 1))
    return out, warnings


def source_gate(asset: Any, decl: Optional[dict] = None, trusted: bool = False, actor: str = "ui",
                at_start: bool = False) -> Optional[dict]:
    """WP-03: the sung guide recording of a voice_convert / voice_infer job needs its own source rights (the singer's
    consent covers the voice, not the performance). mic = recorded live (no gate); library = the library track's
    record (own-generated passes, an uploaded track needs a valid attestation); upload = an attestation of that
    exact file (sha256) made by the trusted UI, re-checked when the job starts. Raises RIGHTS_REQUIRED / CONSENT_REVOKED."""
    from . import source_rights as sr
    if asset["source"] == "mic":
        return None
    try:
        prov = json.loads(asset["provenance"] or "{}")
    except (TypeError, ValueError):
        prov = {}
    tid = prov.get("track_id")
    if asset["source"] == "library" and isinstance(tid, int):
        row = db.get_track(tid)
        if row is None:
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "the library track this recording came from no longer exists")
        return {"basis": sr._require_track_usable(row), "track_id": tid}
    sha = asset["sha256"]
    st = sr.sha_state(sha)
    if st["state"] == "valid":
        return {"basis": "attested", "sha256": sha}
    if st["state"] in ("revoked", "expired"):
        raise sr._revoked(f"the rights attestation for this recording was {st['state']}")
    if at_start:
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "no rights attestation exists for this guide recording")
    rec = sr.require_source_rights(decl, kind="voice_source", trusted=trusted, actor=actor, sha256=sha)
    if rec["basis"] != "attested":
        raise L23Error(ErrorCode.RIGHTS_REQUIRED, "an uploaded guide recording needs a rights attestation")
    return rec


def cancel_source_dependent(track_id: Optional[int] = None, sha256: Optional[str] = None, actor: str = "ui") -> list[str]:
    """Cancel queued/running voice jobs whose guide recording is the given library track or file hash (a revoked
    source attestation). Returns the job ids."""
    out: list[str] = []
    with db._lock:
        c = store.conn()
        rows = c.execute("SELECT id, params FROM voice_job WHERE status IN ('queued','running') "
                         "AND kind IN ('voice_convert','voice_infer')").fetchall()
        for r in rows:
            aid = json.loads(r["params"]).get("source_asset_id")
            a = c.execute("SELECT sha256, provenance FROM voice_asset WHERE id=?", (str(aid),)).fetchone() if aid else None
            if a is None:
                continue
            try:
                t = json.loads(a["provenance"] or "{}").get("track_id")
            except (TypeError, ValueError):
                t = None
            if (track_id is not None and t == track_id) or (sha256 is not None and a["sha256"] == sha256):
                out.append(r["id"])
    for jid in out:
        cancel_job(jid, actor)
    return out


def submit_job(kind: str, voice_profile_id: str, purpose: str, params: dict, project_id: Optional[str] = None,
               commercial: bool = False, actor: str = "ui", source_decl: Optional[dict] = None,
               trusted: bool = False) -> dict:
    """Queue a voice job only if rights pass AND the runtime + verified weights are present. Otherwise a typed
    error (RIGHTS_REQUIRED / CONSENT_REVOKED / NOT_AVAILABLE / INVALID_INPUT); the refusal is audited."""
    if kind not in KINDS:
        raise L23Error(ErrorCode.UNSUPPORTED_TASK, f"kind must be one of {', '.join(KINDS)}")
    if purpose not in PURPOSE_FOR[kind]:
        raise L23Error(ErrorCode.INVALID_INPUT, f"purpose for {kind} must be {' or '.join(PURPOSE_FOR[kind])}")
    try:
        consent = rights.check_voice_use(str(voice_profile_id), purpose, project_id, commercial=bool(commercial))
        with db._lock:
            c = store.conn()
            prof = _profile(c, voice_profile_id)
            clean, warnings = _validate_params(c, kind, prof, purpose, params)
            src_asset = (c.execute("SELECT * FROM voice_asset WHERE id=?", (clean["source_asset_id"],)).fetchone()
                         if clean.get("source_asset_id") else None)
        if src_asset is not None:
            source_gate(src_asset, source_decl, trusted, actor)
        runtime = voice_runtime.TASK_RUNTIME[kind]
        voice_runtime.require(kind)  # NOT_AVAILABLE unless venv, pinned checkout, worker and verified weights exist
    except L23Error as exc:
        store.append_audit(actor, "voice_job.refused", str(voice_profile_id),
                           {"kind": kind, "purpose": purpose, "code": exc.code.value})
        raise
    jid, ts = uuid.uuid4().hex, store.now_iso()
    with db._lock:
        c = store.conn()
        prof = _profile(c, voice_profile_id)
        c.execute("INSERT INTO voice_job (id, kind, runtime, profile_id, consent_id, consent_revision, purpose,"
                  " project_id, commercial, params, status, created_at, updated_at)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?, 'queued', ?, ?)",
                  (jid, kind, runtime, voice_profile_id, consent["id"], prof["consent_revision"], purpose,
                   None if project_id is None else str(project_id), int(bool(commercial)), _jl(clean), ts, ts))
        _audit(c, actor, "voice_job.submit", voice_profile_id, {"job_id": jid, "kind": kind, "purpose": purpose,
                                                               "consent_revision": prof["consent_revision"]})
        c.commit()
    return {**get_job(jid), "warnings": warnings}


def get_job(job_id: str) -> dict:
    with db._lock:
        r = store.conn().execute("SELECT * FROM voice_job WHERE id=?", (job_id,)).fetchone()
    if r is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown voice job id", status=404)
    d = dict(r)
    d["params"] = json.loads(d["params"])
    d["commercial"] = bool(d["commercial"])
    return d


def cancel_job(job_id: str, actor: str = "ui") -> dict:
    with db._lock:
        c = store.conn()
        r = c.execute("SELECT status FROM voice_job WHERE id=?", (job_id,)).fetchone()
        if r is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown voice job id", status=404)
        new = {"queued": "canceled", "running": "cancel_requested"}.get(r["status"])
        if new:
            c.execute("UPDATE voice_job SET status=?, error_code='CANCELED', updated_at=? WHERE id=?",
                      (new, store.now_iso(), job_id))
            _audit(c, actor, "voice_job.cancel", job_id, {"from": r["status"], "to": new})
            c.commit()
    return get_job(job_id)


_run_lock = threading.Lock()  # one voice job at a time (the GPU worker also holds the app-wide GPU admission)


def _set(c: sqlite3.Connection, job_id: str, status: str, code: Optional[str] = None) -> None:
    c.execute("UPDATE voice_job SET status=?, error_code=COALESCE(?, error_code), updated_at=? WHERE id=?",
              (status, code, store.now_iso(), job_id))


def run_job(job_id: str) -> dict:
    """Execute one queued job through its adapter. Rights are checked again at start and again before any output
    is committed (a revoke during the run quarantines nothing because nothing is committed)."""
    with _run_lock:
        job = get_job(job_id)
        if job["status"] != "queued":
            return job
        try:  # use-time checks; weight hashing in require() happens outside the DB lock
            rights.check_voice_use(job["profile_id"], job["purpose"], job["project_id"], commercial=job["commercial"])
            if job["params"].get("source_asset_id"):  # the guide recording's own rights, re-checked at start
                with db._lock:
                    sa = store.conn().execute("SELECT * FROM voice_asset WHERE id=?",
                                              (job["params"]["source_asset_id"],)).fetchone()
                if sa is not None:
                    source_gate(sa, at_start=True)
            adapter = voice_runtime.require(job["kind"])
        except L23Error as exc:
            with db._lock:
                c = store.conn()
                _set(c, job_id, "failed", exc.code.value)
                _audit(c, "queue", "voice_job.start_blocked", job["profile_id"], {"job_id": job_id, "code": exc.code.value})
                c.commit()
            return get_job(job_id)
        with db._lock:
            c = store.conn()
            if c.execute("SELECT status FROM voice_job WHERE id=?", (job_id,)).fetchone()["status"] != "queued":
                return get_job(job_id)  # canceled/revoked meanwhile
            _set(c, job_id, "running")
            c.commit()
        inputs = _inputs_for(job)

        def should_cancel() -> bool:
            with db._lock:
                r = store.conn().execute("SELECT status FROM voice_job WHERE id=?", (job_id,)).fetchone()
            return r is None or r["status"] == "cancel_requested"

        (_root() / "_work").mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"vjob_{job_id[:8]}_", dir=str(_root() / "_work")))
        try:
            try:
                result = adapter.run(job, inputs, work, should_cancel)
            except L23Error as exc:
                with db._lock:
                    c = store.conn()
                    _set(c, job_id, "failed", exc.code.value)
                    _audit(c, "queue", "voice_job.failed", job["profile_id"], {"job_id": job_id, "code": exc.code.value})
                    c.commit()
                return get_job(job_id)
            except Exception as exc:  # engine crash: typed, no output kept
                with db._lock:
                    c = store.conn()
                    _set(c, job_id, "failed", ErrorCode.ENGINE_CRASH.value)
                    _audit(c, "queue", "voice_job.failed", job["profile_id"],
                           {"job_id": job_id, "code": "ENGINE_CRASH", "error": type(exc).__name__})
                    c.commit()
                return get_job(job_id)
            return _commit(job, result, should_cancel())
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _inputs_for(job: dict) -> dict:
    p = job["params"]
    with db._lock:
        c = store.conn()
        f = lambda aid: _asset_file(job["profile_id"], c.execute("SELECT sha256 FROM voice_asset WHERE id=?", (aid,)).fetchone()["sha256"])  # noqa: E731
        ins: dict[str, Any] = {}
        for k in ("source_asset_id", "reference_asset_id"):
            if p.get(k):
                ins[k] = f(p[k])
        for k in ("train_asset_ids", "holdout_asset_ids"):
            if p.get(k):
                ins[k] = [f(a) for a in p[k]]
        if p.get("model_id"):
            m = c.execute("SELECT * FROM voice_model WHERE id=?", (p["model_id"],)).fetchone()
            ins["model"] = profile_dir(job["profile_id"]) / f"model_{m['model_sha256']}.pth"
            ins["index"] = profile_dir(job["profile_id"]) / f"model_{m['index_sha256']}.index"
    return ins


def _commit(job: dict, result: dict, canceled: bool) -> dict:
    jid, pid = job["id"], job["profile_id"]
    with db._lock:
        c = store.conn()
        if canceled:
            _set(c, jid, "canceled")
            _audit(c, "queue", "voice_job.canceled", pid, {"job_id": jid})
            c.commit()
            return get_job(jid)
        try:
            rights.check_voice_use(pid, job["purpose"], job["project_id"], commercial=job["commercial"])
        except L23Error as exc:
            _set(c, jid, "canceled", exc.code.value)
            _audit(c, "queue", "voice_job.output_discarded", pid, {"job_id": jid, "code": exc.code.value})
            c.commit()
            return get_job(jid)
        spec = voice_runtime.RUNTIMES.get(job["runtime"])
        prov_base = {"ai_voice_conversion": True, "kind": job["kind"], "runtime": job["runtime"],
                     "runtime_licence": spec.licence if spec else None,
                     "runtime_pinned_sha": spec.pinned_sha if spec else None,
                     "voice_profile_id": pid, "consent_id": job["consent_id"],
                     "consent_revision": job["consent_revision"], "job_id": jid,
                     "params": {k: v for k, v in job["params"].items() if k in ("pitch_shift", "index_rate",
                                                                                 "diffusion_steps", "preview_seconds",
                                                                                 "epochs", "sample_rate")},
                     "adapter_meta": result.get("meta") or {}, "created_at": store.now_iso()}
        d = profile_dir(pid)
        d.mkdir(parents=True, exist_ok=True)
        if job["kind"] == "voice_train":
            mp, ip = Path(result["model"]), Path(result["index"])
            ms, isha = voice_runtime.sha256_file(mp), voice_runtime.sha256_file(ip)
            shutil.copyfile(mp, d / f"model_{ms}.pth")
            shutil.copyfile(ip, d / f"model_{isha}.index")
            mid = uuid.uuid4().hex
            c.execute("INSERT INTO voice_model (id, profile_id, runtime, job_id, model_sha256, index_sha256, hyperparams,"
                      " validation, consent_id, consent_revision, status, created_at)"
                      " VALUES (?,?,?,?,?,?,?,?,?,?, 'pending_approval', ?)",
                      (mid, pid, job["runtime"], jid, ms, isha, _jl(job["params"]),
                       _jl(result.get("validation") or {}), job["consent_id"], job["consent_revision"], store.now_iso()))
            _audit(c, "queue", "voice_model.create", pid, {"job_id": jid, "model_id": mid, "model_sha256": ms})
        else:
            ap = Path(result["audio"])
            sha = voice_runtime.sha256_file(ap)
            shutil.copyfile(ap, d / f"out_{sha}.wav")
            prov = dict(prov_base, output_sha256=sha, pitch_trace=bool(result.get("pitch_trace")))
            if result.get("pitch_trace"):
                shutil.copyfile(Path(result["pitch_trace"]), d / f"out_{sha}.f0.json")
            oid = uuid.uuid4().hex
            c.execute("INSERT INTO voice_output (id, profile_id, job_id, consent_id, consent_revision, sha256, provenance,"
                      " status, created_at) VALUES (?,?,?,?,?,?,?, 'unpublished', ?)",
                      (oid, pid, jid, job["consent_id"], job["consent_revision"], sha, _jl(prov), store.now_iso()))
            _audit(c, "queue", "voice_output.create", pid, {"job_id": jid, "output_id": oid, "sha256": sha})
        _set(c, jid, "succeeded")
        c.commit()
    return get_job(jid)


def review_model(model_id: str, decision: str, reviewer: str) -> dict:
    """VOX-008: the singer (via the reviewer) approves the held-out audition before the model can be used."""
    if decision not in ("approve", "reject"):
        raise L23Error(ErrorCode.INVALID_INPUT, "decision must be approve or reject")
    with db._lock:
        c = store.conn()
        m = c.execute("SELECT * FROM voice_model WHERE id=?", (model_id,)).fetchone()
        if m is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown model id", status=404)
        _profile(c, m["profile_id"])
        if m["status"] != "pending_approval":
            raise L23Error(ErrorCode.INVALID_INPUT, f"model is {m['status']}")
        val = json.loads(m["validation"] or "{}")
        if decision == "approve" and not val.get("holdout_evaluated"):
            raise L23Error(ErrorCode.QC_FAILED, "the model has no held-out validation result")
        c.execute("UPDATE voice_model SET status=?, approved_by=? WHERE id=?",
                  ("approved" if decision == "approve" else "rejected", reviewer.strip(), model_id))
        _audit(c, reviewer.strip(), f"voice_model.{decision}", m["profile_id"], {"model_id": model_id})
        c.commit()
    return {"id": model_id, "status": "approved" if decision == "approve" else "rejected"}


# --- export gate (VOX-012) -----------------------------------------------------------------------------------------
def _gate(profile_id: str, output_status: Optional[str], project_id: Optional[str], commercial: bool) -> dict:
    if output_status in ("quarantined", "deleted"):
        raise L23Error(ErrorCode.CONSENT_REVOKED, f"this voice output is {output_status}")
    return rights.check_voice_use(profile_id, "export", project_id, commercial=commercial)


def output_provenance(output_id: str) -> dict:
    with db._lock:
        o = store.conn().execute("SELECT * FROM voice_output WHERE id=?", (output_id,)).fetchone()
    if o is None:
        raise L23Error(ErrorCode.INVALID_INPUT, "unknown output id", status=404)
    return {"output_id": o["id"], "status": o["status"], "sha256": o["sha256"], **json.loads(o["provenance"])}


def export_output(output_id: str, project_id: Optional[str], commercial: bool, actor: str) -> dict:
    """Check scope/expiry for export, mark the output exported and return the export-side provenance JSON."""
    with db._lock:
        c = store.conn()
        o = c.execute("SELECT * FROM voice_output WHERE id=?", (output_id,)).fetchone()
        if o is None:
            raise L23Error(ErrorCode.INVALID_INPUT, "unknown output id", status=404)
    try:
        consent = _gate(o["profile_id"], o["status"], project_id, commercial)
    except L23Error as exc:
        store.append_audit(actor, "voice.export_blocked", o["profile_id"], {"output_id": output_id, "code": exc.code.value})
        raise
    with db._lock:
        c = store.conn()
        c.execute("UPDATE voice_output SET status='exported', exported_at=COALESCE(exported_at, ?) WHERE id=?",
                  (store.now_iso(), output_id))
        _audit(c, actor, "voice.export", o["profile_id"], {"output_id": output_id, "consent_id": consent["id"],
                                                           "commercial": bool(commercial)})
        c.commit()
    prov = output_provenance(output_id)
    prov.update(export={"consent_id": consent["id"], "consent_expires_at": consent["expires_at"],
                        "commercial": bool(commercial), "project_id": project_id, "exported_at": store.now_iso()})
    return prov


def output_audio(output_id: str) -> Path:
    with db._lock:
        o = store.conn().execute("SELECT * FROM voice_output WHERE id=?", (output_id,)).fetchone()
    if o is None or o["status"] not in ("unpublished", "exported"):
        raise L23Error(ErrorCode.CONSENT_REVOKED if o is not None else ErrorCode.INVALID_INPUT,
                       "output not available", status=None if o is not None else 404)
    p = profile_dir(o["profile_id"]) / f"out_{o['sha256']}.wav"
    if not p.is_file():
        raise L23Error(ErrorCode.INVALID_INPUT, "output file missing", status=404)
    return p


def track_voice_meta(row) -> Optional[dict]:
    try:
        params = json.loads(row["params_json"] or "{}")
    except (ValueError, TypeError):
        return None
    v = params.get("l23_voice") if isinstance(params, dict) else None
    return v if isinstance(v, dict) and v.get("voice_profile_id") else None


def track_gate(row, purpose: str = "export", project_id: Optional[str] = None, commercial: bool = False) -> Optional[dict]:
    """For library tracks made with a voice (params_json.l23_voice): None for ordinary tracks; otherwise the
    provenance dict, or a typed L23Error. purpose 'playback' only blocks deleted/revoked/quarantined voices."""
    meta = track_voice_meta(row)
    if meta is None:
        return None
    pid = str(meta["voice_profile_id"])
    ost = None
    if meta.get("voice_output_id"):
        with db._lock:
            o = store.conn().execute("SELECT status FROM voice_output WHERE id=?", (str(meta["voice_output_id"]),)).fetchone()
        ost = o["status"] if o else "deleted"
    if purpose == "playback":
        if ost in ("quarantined", "deleted"):
            raise L23Error(ErrorCode.CONSENT_REVOKED, f"this voice output is {ost}")
        prof = store.get_voice_profile(pid)
        if prof is None or prof.get("deleted_at") or prof["status"] == "revoked":
            raise L23Error(ErrorCode.CONSENT_REVOKED, "consent for this voice was revoked")
        return {"voice_profile_id": pid}
    consent = _gate(pid, ost, project_id if project_id is not None else meta.get("project_id"), commercial)
    prov = {"ai_voice_conversion": True, "voice_profile_id": pid, "voice_output_id": meta.get("voice_output_id"),
            "consent_id": consent["id"], "consent_expires_at": consent["expires_at"], "commercial": bool(commercial)}
    if meta.get("voice_output_id"):
        try:
            prov.update({k: v for k, v in output_provenance(str(meta["voice_output_id"])).items()
                         if k in ("runtime", "runtime_licence", "runtime_pinned_sha", "consent_revision", "kind", "job_id")})
        except L23Error:
            pass
    return prov
