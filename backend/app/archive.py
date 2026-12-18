"""Portable project / album archives (LIB-014, LIB-004): export and import as one zip with a versioned manifest.

Layout:  manifest.json  project.json (project archives)  audio/t<k>.<ext>  stems/t<k>/<name>.<ext>  art/t<k>.png

Safety rules (enforced here, covered by tests):
* The importer NEVER executes anything from an archive and never uses an archive name as a filesystem path: members are
  read by exact, regex-checked names listed in the manifest, hashed, and written through the library's own writer
  (track_store.store_track) to names it chooses. Absolute, ``..``, backslash, drive and symlink members are refused
  (zip-slip), as are zip bombs (member size, total size, member count, compression ratio) and unknown file types.
* Every file's sha256/size in the manifest is verified before anything is imported; the import is all-or-nothing.
* No voice data: voice profiles/consents/recordings are never exported, voice-related params are stripped, and an archive
  that claims or contains voice data is refused.
* Rights: an export is gated per track (an uploaded track needs a valid attestation, like stems/downloads). The manifest
  carries each track's rights block and is signed (HMAC-SHA256) with a per-install key. An archive signed by THIS install
  and unmodified restores generated tracks as generated and re-records their attestations; an unsigned/foreign/edited
  archive imports every track as an external upload (it needs a fresh attestation before it can be used as a source) and
  the claimed rights are kept only as a note. The import is written to the hash-chained audit log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from . import db, track_store
from .l23 import source_rights, store

FORMAT = "l23-archive"
VERSION = 1
MAX_FILES = 5000
MAX_MEMBER = 1024 ** 3
MAX_TOTAL = 8 * 1024 ** 3
MAX_RATIO = 200
MAX_MANIFEST = 32 * 1024 * 1024
AUDIO_EXT = ("wav", "mp3", "flac")
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}$")
_TRACK_URL = re.compile(r"/api/tracks/(\d+)/(audio|stems/)")
_STEM_URL = re.compile(r"/api/tracks/(\d+)/stems/([A-Za-z0-9_\-]+)")
_VOICE_KEY = re.compile(r"voice|consent|singer|rvc", re.I)
KEY_SETTING = "archive_hmac_key"


class ArchiveError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        self.code, self.message, self.status = code, message, status
        super().__init__(message)


# ------------------------------------------------------------------------------------------------------ helpers
def _key() -> bytes:
    k = db.get_setting(KEY_SETTING, "")
    if not k:
        k = secrets.token_hex(32)
        db.set_setting(KEY_SETTING, k)
    return bytes.fromhex(k)


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return hmac.new(_key(), _canon(body), hashlib.sha256).hexdigest()


def signature_valid(manifest: dict) -> bool:
    sig = manifest.get("signature")
    return isinstance(sig, str) and hmac.compare_digest(sig, sign(manifest))


def _sha(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _scrub_params(params: Any) -> Any:
    """Voice data never travels: drop voice/consent/singer keys at any depth (and absolute local paths)."""
    if isinstance(params, dict):
        return {k: _scrub_params(v) for k, v in params.items() if not _VOICE_KEY.search(str(k))}
    if isinstance(params, list):
        return [_scrub_params(v) for v in params]
    if isinstance(params, str) and re.match(r"^[A-Za-z]:[\\/]|^/(Users|home)/", params):
        return "<local path removed>"
    return params


def _tmp_dir() -> Path:
    d = db.DATA_DIR / "export_tmp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep_tmp(max_age_s: float = 3600) -> int:
    n = 0
    for p in _tmp_dir().glob("*.zip"):
        try:
            if time.time() - p.stat().st_mtime > max_age_s:
                p.unlink()
                n += 1
        except OSError:
            pass
    return n


def _rights_block(row, actor: str, action: str) -> dict:
    """Gate (raises L23Error for a track that may not be exported) and describe the track's rights."""
    source_rights.gate_track(row, action, actor=actor)
    origin = source_rights.track_origin(row)
    block: dict[str, Any] = {"origin": origin, "state": "n/a"}
    if origin == "external":
        st = source_rights.track_state(int(row["id"]))
        block.update(state=st["state"], holder=st.get("holder"), expires_at=st.get("expires_at"))
    return block


def _add_track(zf: zipfile.ZipFile, k: int, row, stem_names: Optional[set[str]], manifest_files: dict, actor: str,
               action: str, with_cover: bool) -> dict:
    audio_path = Path(row["audio_path"])
    if not audio_path.is_file():
        raise ArchiveError("AUDIO_MISSING", f"the audio file of track {row['id']} is missing on disk", 409)
    ext = audio_path.suffix.lstrip(".").lower()
    ext = ext if ext in AUDIO_EXT else "wav"
    rights = _rights_block(row, actor, action)
    arc = f"audio/t{k}.{ext}"
    zf.write(audio_path, arc)
    sha, size = _sha(audio_path)
    manifest_files[arc] = {"sha256": sha, "size": size}
    tags = db.tags_by_track().get(row["id"], [])
    entry: dict[str, Any] = {
        "k": k, "orig_id": row["id"], "title": row["title"], "description": row["description"] if "description" in row.keys() else "",
        "lyrics": row["lyrics"], "model": row["model"], "seed": row["seed"], "duration_ms": row["duration_ms"],
        "params": _scrub_params(json.loads(row["params_json"] or "{}")), "tags": tags, "favorite": bool(row["favorite"]),
        "created_at": row["created_at"], "rights": rights, "audio": {"path": arc, "ext": ext},
    }
    stems: dict[str, dict] = {}
    if stem_names and row["stems_json"]:
        for name, p in json.loads(row["stems_json"]).items():
            sp = Path(p)
            if name in stem_names and sp.is_file() and re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", name):
                sext = sp.suffix.lstrip(".").lower()
                sext = sext if sext in AUDIO_EXT else "wav"
                sarc = f"stems/t{k}/{name}.{sext}"
                zf.write(sp, sarc)
                ssha, ssize = _sha(sp)
                manifest_files[sarc] = {"sha256": ssha, "size": ssize}
                stems[name] = {"path": sarc, "ext": sext}
    entry["stems"] = stems
    if with_cover:
        from . import covers
        cp = covers.cover_path(row)
        if cp is not None and cp.is_file():
            carc = f"art/t{k}.png"
            zf.write(cp, carc)
            csha, csize = _sha(cp)
            manifest_files[carc] = {"sha256": csha, "size": csize}
            entry["cover"] = {"path": carc}
    return entry


def _finish(zf: zipfile.ZipFile, manifest: dict) -> None:
    manifest["signature"] = sign(manifest)
    zf.writestr("manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))


def _new_zip(prefix: str) -> tuple[Path, zipfile.ZipFile]:
    sweep_tmp()
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".zip", dir=_tmp_dir())
    import os
    os.close(fd)
    return Path(name), zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED)


def _base_manifest(kind: str) -> dict:
    return {"format": FORMAT, "version": VERSION, "kind": kind,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "app": "Remiqora L23 Music Studio",
            "includes_voice_data": False, "voice_data_policy": "excluded: voice profiles, consents and recordings are never archived"}


def build_project_archive(project_id: int, actor: str = "ui") -> Path:
    row = db.get_project(project_id)
    if row is None:
        raise ArchiveError("NOT_FOUND", "project not found", 404)
    data_json = row["data_json"] or "{}"
    ids = sorted({int(m[0]) for m in _TRACK_URL.findall(data_json)})
    stems_wanted: dict[int, set[str]] = {}
    for tid, name in _STEM_URL.findall(data_json):
        stems_wanted.setdefault(int(tid), set()).add(name)
    path, zf = _new_zip("project_")
    try:
        with zf:
            files: dict[str, dict] = {}
            tracks, missing = [], []
            for k, tid in enumerate(ids, 1):
                trow = db.get_track(tid)
                if trow is None or trow["deleted_at"] is not None:
                    missing.append(tid)
                    continue
                tracks.append(_add_track(zf, k, trow, stems_wanted.get(tid), files, actor, "archive_export", False))
            zf.writestr("project.json", data_json)
            files["project.json"] = {"sha256": hashlib.sha256(data_json.encode("utf-8")).hexdigest(), "size": len(data_json.encode("utf-8"))}
            m = _base_manifest("project")
            m.update(project={"name": row["name"], "file": "project.json", "created_at": row["created_at"], "updated_at": row["updated_at"]},
                     tracks=tracks, missing_track_ids=missing, files=files)
            _finish(zf, m)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    store.append_audit(actor, "archive.export", f"project:{project_id}", {"kind": "project", "tracks": len(tracks), "missing": missing})
    return path


def build_album_archive(collection_id: int, actor: str = "ui") -> Path:
    col = db.get_collection(collection_id)
    if col is None:
        raise ArchiveError("NOT_FOUND", "collection not found", 404)
    path, zf = _new_zip("album_")
    try:
        with zf:
            files: dict[str, dict] = {}
            tracks = []
            for k, tid in enumerate(col["track_ids"], 1):
                trow = db.get_track(tid)
                if trow is None:
                    continue
                tracks.append(_add_track(zf, k, trow, None, files, actor, "album_export", True))
            art = col.get("artwork_track_id")
            m = _base_manifest("album")
            m.update(album={"name": col["name"], "kind": col["kind"], "description": col["description"],
                            "artwork_k": next((t["k"] for t in tracks if t["orig_id"] == art), None)},
                     tracks=tracks, order=[t["k"] for t in tracks], files=files)
            _finish(zf, m)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    store.append_audit(actor, "archive.export", f"collection:{collection_id}", {"kind": "album", "tracks": len(tracks)})
    return path


# ------------------------------------------------------------------------------------------------------ import
def _check_name(name: str) -> None:
    if not _NAME_RE.match(name) or ".." in name.split("/") or name.startswith("/") or "//" in name:
        raise ArchiveError("UNSAFE_NAME", f"unsafe member name in the archive: {name[:80]!r}")


def _open_validated(path: Path) -> tuple[zipfile.ZipFile, dict]:
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ArchiveError("NOT_AN_ARCHIVE", f"not a valid zip file: {exc}") from exc
    try:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            raise ArchiveError("TOO_MANY_FILES", f"the archive has more than {MAX_FILES} files")
        total = 0
        seen: set[str] = set()
        for zi in infos:
            _check_name(zi.filename.rstrip("/") if zi.is_dir() else zi.filename)
            if zi.filename in seen:
                raise ArchiveError("DUPLICATE_MEMBER", f"duplicate member {zi.filename[:80]!r}")
            seen.add(zi.filename)
            if (zi.external_attr >> 16) & 0o170000 == 0o120000:
                raise ArchiveError("SYMLINK", "the archive contains a symbolic link")
            if zi.flag_bits & 0x1:
                raise ArchiveError("ENCRYPTED", "encrypted archives are not supported")
            if zi.file_size > MAX_MEMBER:
                raise ArchiveError("MEMBER_TOO_LARGE", f"{zi.filename[:80]!r} is larger than {MAX_MEMBER >> 20} MB")
            if zi.file_size > 10 * 1024 * 1024 and zi.compress_size and zi.file_size / zi.compress_size > MAX_RATIO:
                raise ArchiveError("ZIP_BOMB", f"{zi.filename[:80]!r} has a suspicious compression ratio")
            if zi.filename.startswith("voice") or "/voice" in zi.filename:
                raise ArchiveError("VOICE_DATA", "the archive contains voice data, which is never imported")
            total += zi.file_size
        if total > MAX_TOTAL:
            raise ArchiveError("ARCHIVE_TOO_LARGE", "the archive is too large")
        try:
            zi = zf.getinfo("manifest.json")
        except KeyError as exc:
            raise ArchiveError("NO_MANIFEST", "manifest.json is missing") from exc
        if zi.file_size > MAX_MANIFEST:
            raise ArchiveError("MANIFEST_TOO_LARGE", "manifest.json is too large")
        try:
            manifest = json.loads(zf.read(zi))
        except ValueError as exc:
            raise ArchiveError("BAD_MANIFEST", "manifest.json is not valid JSON") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ArchiveError("BAD_MANIFEST", "not a Remiqora archive (format mismatch)")
        if not isinstance(manifest.get("version"), int) or manifest["version"] > VERSION or manifest["version"] < 1:
            raise ArchiveError("UNSUPPORTED_VERSION", f"archive version {manifest.get('version')!r} is not supported (this app reads up to {VERSION})")
        if manifest.get("kind") not in ("project", "album"):
            raise ArchiveError("BAD_MANIFEST", "unknown archive kind")
        if manifest.get("includes_voice_data") is not False:
            raise ArchiveError("VOICE_DATA", "the archive claims to contain voice data, which is never imported")
        if not isinstance(manifest.get("files"), dict) or not isinstance(manifest.get("tracks"), list):
            raise ArchiveError("BAD_MANIFEST", "manifest files/tracks are missing")
        return zf, manifest
    except BaseException:
        zf.close()
        raise


def _verify_files(zf: zipfile.ZipFile, manifest: dict) -> None:
    names = set(zf.namelist())
    for arc, meta in manifest["files"].items():
        _check_name(arc)
        if arc not in names:
            raise ArchiveError("FILE_MISSING", f"{arc} is listed in the manifest but not in the archive")
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str) or not isinstance(meta.get("size"), int):
            raise ArchiveError("BAD_MANIFEST", f"bad entry for {arc}")
        h, n = hashlib.sha256(), 0
        with zf.open(arc) as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                n += len(chunk)
                if n > meta["size"]:
                    raise ArchiveError("INTEGRITY", f"{arc} is larger than the manifest says")
                h.update(chunk)
        if n != meta["size"] or h.hexdigest() != meta["sha256"]:
            raise ArchiveError("INTEGRITY", f"{arc} does not match its sha256 in the manifest (damaged or edited)")


def _looks_like_audio(zf: zipfile.ZipFile, arc: str, ext: str) -> bool:
    with zf.open(arc) as f:
        head = f.read(12)
    if ext == "wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == "flac":
        return head[:4] == b"fLaC"
    return head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)


def _entry_path(entry: dict, key: str) -> str:
    p = (entry.get(key) or {}).get("path") if isinstance(entry.get(key), dict) else None
    if not isinstance(p, str):
        raise ArchiveError("BAD_MANIFEST", f"track {entry.get('k')} has no {key} path")
    return p


def import_archive(path: Path, *, actor: str = "ui", dry_run: bool = False) -> dict:
    """Validates then imports; all-or-nothing. dry_run validates and reports without writing anything."""
    zf, manifest = _open_validated(path)
    created_tracks: list[int] = []
    created_project: Optional[int] = None
    created_col: Optional[int] = None
    try:
        with zf:
            _verify_files(zf, manifest)
            trusted = signature_valid(manifest)
            entries = manifest["tracks"]
            for e in entries:
                if not isinstance(e, dict) or not isinstance(e.get("k"), int):
                    raise ArchiveError("BAD_MANIFEST", "a track entry is malformed")
                ap = _entry_path(e, "audio")
                ext = str((e["audio"]).get("ext") or "").lower()
                if ext not in AUDIO_EXT or not ap.endswith("." + ext) or ap not in manifest["files"]:
                    raise ArchiveError("BAD_AUDIO", f"track {e['k']}: audio type/listing is not valid")
                if not _looks_like_audio(zf, ap, ext):
                    raise ArchiveError("BAD_AUDIO", f"track {e['k']}: the file is not a real {ext} audio file")
                for name, s in (e.get("stems") or {}).items():
                    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", str(name)) or s.get("path") not in manifest["files"] \
                            or s.get("ext") not in AUDIO_EXT or not _looks_like_audio(zf, s["path"], s["ext"]):
                        raise ArchiveError("BAD_AUDIO", f"track {e['k']}: stem {str(name)[:30]!r} is not valid")
            report: dict[str, Any] = {"kind": manifest["kind"], "tracks": len(entries), "signature_valid": trusted,
                                      "rights_restored": trusted, "dry_run": dry_run, "version": manifest["version"]}
            if dry_run:
                return report
            idmap: dict[int, int] = {}
            kmap: dict[int, int] = {}
            for e in entries:
                rights = e.get("rights") if isinstance(e.get("rights"), dict) else {}
                params = _scrub_params(e.get("params") if isinstance(e.get("params"), dict) else {})
                model = str(e.get("model") or "upload")
                if trusted and rights.get("origin") in ("own_generated", "project_mix", "external") and re.fullmatch(r"[a-z0-9_]{1,30}", model):
                    keep_model = model
                else:
                    keep_model = "upload"
                    params["imported_claims"] = {"model": model[:30], "rights": {k: str(rights.get(k))[:200] for k in ("origin", "state", "holder", "expires_at") if k in rights}}
                params["imported_from_archive"] = {"orig_id": e.get("orig_id"), "signature_valid": trusted}
                with zf.open(e["audio"]["path"]) as f:
                    row = track_store.store_track(model=keep_model, title=str(e.get("title") or "")[:300], lyrics=str(e.get("lyrics") or ""),
                                                  seed=e.get("seed") if isinstance(e.get("seed"), int) else None,
                                                  duration_ms=e.get("duration_ms") if isinstance(e.get("duration_ms"), (int, float)) else None,
                                                  wall_ms=None, params=params, audio=f, ext=e["audio"]["ext"])
                tid = row["id"]
                created_tracks.append(tid)
                kmap[e["k"]] = tid
                if isinstance(e.get("orig_id"), int):
                    idmap[e["orig_id"]] = tid
                if isinstance(e.get("description"), str) and e["description"]:
                    db.set_track_description(tid, e["description"][:5000])
                tags = [t for t in (e.get("tags") or []) if isinstance(t, str)][:50]
                if tags:
                    try:
                        db.set_track_tags(tid, tags)
                    except ValueError:
                        pass
                if e.get("favorite") is True:
                    db.set_track_favorite(tid, True)
                stems_out: dict[str, str] = {}
                for name, s in (e.get("stems") or {}).items():
                    sdir = db.stems_dir(keep_model, tid)
                    sdir.mkdir(parents=True, exist_ok=True)
                    dest = sdir / f"{name}.{s['ext']}"
                    with zf.open(s["path"]) as src, open(dest, "xb") as out:
                        out.write(src.read())
                    stems_out[name] = str(dest)
                if stems_out:
                    db.update_track_stems(tid, stems_out)
                cov = e.get("cover")
                if isinstance(cov, dict) and cov.get("path") in manifest["files"]:
                    from . import covers
                    png = zf.read(cov["path"])
                    if png[:8] == b"\x89PNG\r\n\x1a\n":
                        covers.save_cover(tid, png)
                # rights: only a signature from this install may restore an attestation
                if trusted and rights.get("origin") == "external" and rights.get("state") == "valid" and rights.get("holder"):
                    try:
                        source_rights.attest_track(tid, str(rights["holder"]), actor="archive_import", expires_at=rights.get("expires_at"))
                    except Exception:  # noqa: BLE001 - e.g. an expiry in the past: the track just needs a fresh attestation
                        pass
            report["track_ids"] = [kmap[e["k"]] for e in entries]
            if manifest["kind"] == "project":
                pm = manifest.get("project") or {}
                try:
                    text = zf.read(pm.get("file", "project.json")).decode("utf-8")
                except KeyError as exc:
                    raise ArchiveError("FILE_MISSING", "project.json is missing") from exc
                text = _TRACK_URL.sub(lambda m: f"/api/tracks/{idmap.get(int(m.group(1)), int(m.group(1)))}/{m.group(2)}", text)
                try:
                    data = json.loads(text)
                except ValueError as exc:
                    raise ArchiveError("BAD_PROJECT", "project.json is not valid JSON") from exc
                from .project_checks import validate_project
                name, data = validate_project(pm.get("name") or "Imported project", data)
                created_project = db.insert_project(name=name, data=data)
                report["project_id"] = created_project
            else:
                am = manifest.get("album") or {}
                created_col = db.insert_collection(str(am.get("name") or "Imported album")[:80])
                for e in entries:
                    db.set_collection_track(created_col, kmap[e["k"]], True)
                order = [kmap[k] for k in manifest.get("order", []) if k in kmap] or [kmap[e["k"]] for e in entries]
                if sorted(order) == sorted(kmap.values()):
                    db.set_collection_order(created_col, order)
                art_k = am.get("artwork_k")
                db.update_collection_meta(created_col, kind=am.get("kind") if am.get("kind") in ("album", "playlist") else "album",
                                          description=str(am.get("description") or "")[:2000],
                                          artwork_track_id=kmap.get(art_k) if isinstance(art_k, int) else None)
                report["collection_id"] = created_col
            store.append_audit(actor, "archive.import", f"{manifest['kind']}", {
                "tracks": len(created_tracks), "signature_valid": trusted, "project_id": created_project,
                "collection_id": created_col, "voice_data": False})
            return report
    except BaseException:
        # all-or-nothing: undo whatever was created
        if created_project is not None:
            db.delete_project(created_project)
        if created_col is not None:
            db.delete_collection(created_col)
        for tid in created_tracks:
            try:
                db.delete_track(tid)
            except Exception:  # noqa: BLE001
                pass
        raise
