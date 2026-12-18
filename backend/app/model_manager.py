"""Verified model manager (SYS-002, GPU-010, GPU-011): pinned manifests, download-to-temp, verify, atomic move,
pause/resume, quota, version listing and rollback.

Nothing here downloads on its own: `start_install()` needs a non-empty `approved_by` (the owner's explicit approval)
and Offline mode off. Rules shared with scripts/install_ace_base.py and scripts/install_rvc_weights.py (same manifests):
official host only (pinned revision), every file goes to a temp folder first and is size- and sha256-/git-blob-checked
BEFORE the atomic move into the model folder; a file that fails is deleted and never reaches the model folder; a replaced
older file is kept under `.l23_versions/<n>/` so `rollback()` can restore it. Weights are only hashed, never loaded here.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from . import egress
from .l23.errors import ErrorCode, L23Error

HOST_ORIGIN = "https://huggingface.co"
CHUNK = 1 << 20
VERSIONS_DIR = ".l23_versions"
STATE_FILE = ".l23_model_state.json"

PACKS: dict[str, dict] = {
    "ace_base": {
        "title": "ACE-Step v1.5 base DiT", "repo": "ACE-Music/acestep-v15-base",
        "revision": "e432212fec32b8965a14ffa57ae653438d6abd14", "licence": "MIT",
        "licence_url": "https://huggingface.co/ACE-Music/acestep-v15-base", "subdir": "acestep-v15-base",
        "files": [
            {"path": "model.safetensors", "size": 4787825604, "sha256": "4177f600501a6d4bd81cadaa0abac557ffd15c54e5c8cb52053cdb24a0844d6b", "kind": "weights-safetensors"},
            {"path": "silence_latent.pt", "size": 3841215, "sha256": "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b", "kind": "pickle-hash-only"},
            {"path": "config.json", "size": 1940, "git_sha1": "ba68842e7207fe015ef7bca698e40f12dc13241d", "kind": "config"},
        ],
    },
    "rvc_weights": {
        "title": "RVC pretrained weights", "repo": "lj1995/VoiceConversionWebUI",
        "revision": "e6d0c1a17da07c33557852f9dfa2bd44cc75737d", "licence": "MIT",
        "licence_url": "https://huggingface.co/lj1995/VoiceConversionWebUI", "subdir": "rvc",
        "files": [
            {"path": "hubert_base.pt", "size": 189507909, "sha256": "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96", "kind": "pickle-hash-only"},
            {"path": "rmvpe.pt", "size": 181184272, "sha256": "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0G40k.pth", "size": 73106273, "sha256": "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0D40k.pth", "size": 142875703, "sha256": "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0G48k.pth", "size": 75465569, "sha256": "b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4", "kind": "pickle-hash-only", "optional": True},
            {"path": "pretrained_v2/f0D48k.pth", "size": 142875703, "sha256": "2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748", "kind": "pickle-hash-only", "optional": True},
        ],
    },
}


def _hash(path: Path, algo: str, size: int) -> str:
    h = hashlib.sha256() if algo == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path: Path, entry: dict) -> Optional[str]:
    """None when the file matches the pinned manifest entry, else the reason."""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["size"]:
        return f"size {path.stat().st_size} != {entry['size']}"
    algo, want = ("sha256", entry["sha256"]) if "sha256" in entry else ("git_sha1", entry["git_sha1"])
    return None if _hash(path, algo, entry["size"]) == want else f"{algo} mismatch"


def active_files(pack: dict, with_optional: bool = False) -> list[dict]:
    return [e for e in pack["files"] if with_optional or not e.get("optional")]


class _Paused(Exception):
    pass


class _Canceled(Exception):
    pass


class ModelManager:
    def __init__(self, pack_dir: Callable[[str], Path], tmp_root: Path, packs: Optional[dict] = None,
                 allowed_origins: tuple[str, ...] = (HOST_ORIGIN,), quota_bytes: Optional[int] = None,
                 url_for: Optional[Callable[[dict, dict, str], str]] = None):
        self._pack_dir = pack_dir
        self.tmp_root = Path(tmp_root)
        self.packs = packs if packs is not None else PACKS
        self.allowed_origins = tuple(o.rstrip("/") for o in allowed_origins)
        self.quota_bytes = quota_bytes
        self._url_for = url_for or (lambda pack, e, origin: f"{origin}/{pack['repo']}/resolve/{pack['revision']}/{e['path']}")
        self._lock = threading.Lock()
        self._progress: dict[str, dict] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._pause: dict[str, threading.Event] = {}
        self._cancel: dict[str, threading.Event] = {}

    # ---- queries ----
    def target(self, pack_id: str) -> Path:
        return Path(self._pack_dir(pack_id))

    def _pack(self, pack_id: str) -> dict:
        if pack_id not in self.packs:
            raise L23Error(ErrorCode.INVALID_INPUT, f"unknown model pack {pack_id!r}", status=404)
        return self.packs[pack_id]

    def verify(self, pack_id: str, with_optional: bool = False) -> dict[str, str]:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        return {e["path"]: why for e in active_files(pack, with_optional) if (why := check_file(tgt / e["path"], e))}

    def describe(self, pack_id: str, verify_hash: bool = False) -> dict:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        files = []
        for e in pack["files"]:
            p = tgt / e["path"]
            actual = p.stat().st_size if p.is_file() else 0
            row = {"path": e["path"], "download_bytes": e["size"], "expanded_bytes": e["size"], "actual_bytes": actual,
                   "optional": bool(e.get("optional")), "kind": e.get("kind")}
            if verify_hash:
                row["verified"] = check_file(p, e) is None
            files.append(row)
        req = active_files(pack)
        total = sum(e["size"] for e in req)
        state = self.progress(pack_id)
        installed = all(f["actual_bytes"] == f["download_bytes"] for f in files if not f["optional"])
        return {"id": pack_id, "title": pack["title"], "repo": pack["repo"], "revision": pack["revision"], "licence": pack["licence"],
                "licence_url": pack.get("licence_url"), "target": str(tgt), "required_bytes": total,
                "total_bytes": sum(e["size"] for e in pack["files"]), "installed": installed, "files": files,
                "status": state.get("status", "installed" if installed else "not_installed"), "progress": state,
                "approval_required": True, "quota_bytes": self.quota_bytes}

    def list_packs(self) -> list[dict]:
        return [self.describe(i) for i in self.packs]

    def progress(self, pack_id: str) -> dict:
        with self._lock:
            return dict(self._progress.get(pack_id, {}))

    # ---- install ----
    def _set(self, pack_id: str, **kw) -> None:
        with self._lock:
            self._progress.setdefault(pack_id, {}).update(kw)

    def _check_url(self, url: str) -> None:
        origin = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
        if origin not in self.allowed_origins:
            raise L23Error(ErrorCode.POLICY_VIOLATION, f"refusing a model download from outside the allowed hosts: {origin}", status=403)
        if not egress.is_local_host(urlsplit(url).hostname):
            egress.require_online("Downloading a model")

    def start_install(self, pack_id: str, approved_by: str, with_optional: bool = False, background: bool = True) -> dict:
        pack = self._pack(pack_id)
        if not (approved_by or "").strip():
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "model downloads need the owner's explicit approval", status=403,
                           hint="Pass approved_by with the owner's name after they approved this exact pack.")
        for o in self.allowed_origins:  # fail early (offline / policy) instead of inside the thread
            self._check_url(self._url_for(pack, pack["files"][0], o))
            break
        with self._lock:
            t = self._threads.get(pack_id)
            if t and t.is_alive():
                raise L23Error(ErrorCode.GPU_BUSY, f"{pack_id} is already installing", status=409, hint="Pause or wait for it.")
        need = self._remaining_bytes(pack_id, with_optional)
        self._quota_and_disk(pack_id, need)
        self._pause[pack_id] = threading.Event()
        self._cancel[pack_id] = threading.Event()
        self._set(pack_id, status="downloading", approved_by=approved_by.strip(), started=time.time(), error=None,
                  files={}, bytes_done=0, bytes_total=need, failures={})
        if background:
            th = threading.Thread(target=self._run, args=(pack_id, with_optional), name=f"model-{pack_id}", daemon=True)
            self._threads[pack_id] = th
            th.start()
        else:
            self._run(pack_id, with_optional)
        return self.progress(pack_id)

    def pause(self, pack_id: str) -> None:
        if pack_id in self._pause:
            self._pause[pack_id].set()

    def cancel(self, pack_id: str) -> None:
        if pack_id in self._cancel:
            self._cancel[pack_id].set()
            self._pause[pack_id].set()

    def wait(self, pack_id: str, timeout: float = 60) -> dict:
        t = self._threads.get(pack_id)
        if t:
            t.join(timeout)
        return self.progress(pack_id)

    def _remaining_bytes(self, pack_id: str, with_optional: bool) -> int:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        n = 0
        for e in active_files(pack, with_optional):
            if check_file(tgt / e["path"], e) is None:
                continue
            part = self._part(pack_id, e)
            n += e["size"] - (part.stat().st_size if part.is_file() and part.stat().st_size <= e["size"] else 0)
        return n

    def _quota_and_disk(self, pack_id: str, need: int) -> None:
        tgt = self.target(pack_id)
        if self.quota_bytes is not None:
            used = sum(f.stat().st_size for f in tgt.rglob("*") if f.is_file()) if tgt.is_dir() else 0
            if used + need > self.quota_bytes:
                raise L23Error(ErrorCode.DISK_FULL, f"the model quota ({self.quota_bytes} bytes) would be exceeded: {used} used + {need} needed",
                               status=507, hint="Raise the quota in Settings or remove an old model version.")
        for label, folder in (("temp", self.tmp_root), ("target", tgt)):
            folder.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(folder).free
            if free < need * 1.05 + (64 << 20):
                raise L23Error(ErrorCode.DISK_FULL, f"{label} drive has {free} bytes free, the install needs about {int(need * 1.05)}", status=507)

    def _part(self, pack_id: str, e: dict) -> Path:
        return self.tmp_root / pack_id / (e["path"].replace("/", "__") + ".part")

    def _download(self, pack_id: str, pack: dict, e: dict) -> Path:
        part = self._part(pack_id, e)
        part.parent.mkdir(parents=True, exist_ok=True)
        url = self._url_for(pack, e, self.allowed_origins[0])
        self._check_url(url)
        have = part.stat().st_size if part.is_file() else 0
        if have > e["size"]:
            part.unlink()
            have = 0
        headers = {"User-Agent": "l23-model-manager"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have == e["size"]:  # a complete part from an earlier run
                return part
            raise
        with resp:
            if have and resp.status != 206:  # server ignored Range: start over, never append to a mismatching stream
                have = 0
            mode = "ab" if have else "wb"
            with open(part, mode) as out:
                while True:
                    if self._pause[pack_id].is_set():
                        raise _Canceled() if self._cancel[pack_id].is_set() else _Paused()
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    with self._lock:
                        pr = self._progress[pack_id]
                        pr["bytes_done"] += len(chunk)
                        pr["files"][e["path"]] = {"bytes": out.tell(), "size": e["size"]}
        return part

    def _move_in(self, pack_id: str, part: Path, dest: Path, version_dir: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():  # keep the older file for rollback
            bak = version_dir / dest.relative_to(self.target(pack_id))
            bak.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dest, bak)
        if part.drive.lower() == dest.drive.lower():
            os.replace(part, dest)
        else:  # other drive: copy next to the target, then atomic rename
            stage = dest.with_name(dest.name + ".incomplete")
            shutil.copyfile(part, stage)
            os.replace(stage, dest)
            part.unlink(missing_ok=True)

    def _run(self, pack_id: str, with_optional: bool) -> None:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        failures: dict[str, str] = {}
        vdir = tgt / VERSIONS_DIR / f"{int(time.time() * 1000)}"
        moved: list[str] = []
        try:
            for e in active_files(pack, with_optional):
                if check_file(tgt / e["path"], e) is None:
                    continue
                try:
                    part = self._download(pack_id, pack, e)
                except (_Paused, _Canceled) as exc:
                    self._set(pack_id, status="canceled" if isinstance(exc, _Canceled) else "paused")
                    if isinstance(exc, _Canceled):
                        shutil.rmtree(self.tmp_root / pack_id, ignore_errors=True)
                    return
                except L23Error as exc:
                    failures[e["path"]] = str(exc)
                    break
                except Exception as exc:  # network error: keep the .part so a retry resumes
                    failures[e["path"]] = f"download failed: {exc}"
                    break
                self._set(pack_id, status="verifying")
                why = check_file(part, e)
                if why:
                    failures[e["path"]] = f"verification failed before install ({why}); file discarded"
                    part.unlink(missing_ok=True)
                    self._set(pack_id, status="downloading")
                    continue
                self._move_in(pack_id, part, tgt / e["path"], vdir)
                moved.append(e["path"])
                self._set(pack_id, status="downloading")
            if not failures:
                self._record_version(pack_id, pack, moved, vdir)
                shutil.rmtree(self.tmp_root / pack_id, ignore_errors=True)
            self._set(pack_id, status="failed" if failures else "installed", failures=failures,
                      error=next(iter(failures.values()), None), finished=time.time())
        except Exception as exc:
            self._set(pack_id, status="failed", error=f"{type(exc).__name__}: {exc}")

    # ---- versions ----
    def _state_path(self, pack_id: str) -> Path:
        return self.target(pack_id) / STATE_FILE

    def _read_state(self, pack_id: str) -> dict:
        try:
            return json.loads(self._state_path(pack_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"versions": []}

    def _record_version(self, pack_id: str, pack: dict, moved: list[str], vdir: Path) -> None:
        st = self._read_state(pack_id)
        st["versions"].append({"revision": pack["revision"], "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "approved_by": self.progress(pack_id).get("approved_by"), "files_changed": moved,
                               "backup": vdir.name if vdir.exists() else None, "current": True})
        for v in st["versions"][:-1]:
            v["current"] = False
        self._state_path(pack_id).parent.mkdir(parents=True, exist_ok=True)
        self._state_path(pack_id).write_text(json.dumps(st, indent=1), encoding="utf-8")

    def versions(self, pack_id: str) -> dict:
        self._pack(pack_id)
        st = self._read_state(pack_id)
        return {"pack": pack_id, "pinned_revision": self.packs[pack_id]["revision"], "versions": st["versions"]}

    def rollback(self, pack_id: str) -> dict:
        """Swap the newest backed-up files back in (the files being replaced become the new backup, so a second
        rollback undoes the first)."""
        tgt = self.target(pack_id)
        st = self._read_state(pack_id)
        cand = [v for v in st["versions"] if v.get("backup") and (tgt / VERSIONS_DIR / v["backup"]).is_dir()]
        if not cand:
            raise L23Error(ErrorCode.INVALID_INPUT, "no earlier version to roll back to", status=409)
        v = cand[-1]
        bdir = tgt / VERSIONS_DIR / v["backup"]
        swap = tgt / VERSIONS_DIR / f"swap-{int(time.time() * 1000)}"
        restored = []
        for f in [p for p in bdir.rglob("*") if p.is_file()]:
            rel = f.relative_to(bdir)
            cur = tgt / rel
            sw = swap / rel
            if cur.exists():
                sw.parent.mkdir(parents=True, exist_ok=True)
                os.replace(cur, sw)
            cur.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, cur)
            restored.append(str(rel).replace("\\", "/"))
        shutil.rmtree(bdir, ignore_errors=True)
        v["backup"] = swap.name if swap.exists() else None
        v["rolled_back_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._state_path(pack_id).write_text(json.dumps(st, indent=1), encoding="utf-8")
        return {"restored": restored, "verify_against_pin": self.verify(pack_id)}
