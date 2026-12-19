"""Pinned downloader for the scene-VLM part (VID-110), run by the Models page as a subprocess: python vlm_fetch.py <json args>.

Standard library only. It fetches exactly the files named in the request from https://huggingface.co/<repo>/resolve/<revision>/<file>
(official host, pinned revision), resumes with HTTP Range, checks the size of every file and the SHA-256 of the files that have a
pin (the two safetensors shards pin the manifest values), and only then moves a file into place. A file that fails a check is
deleted and the run fails (exit 1); nothing unverified stays in the model folder. Progress is the growth of
<dest>/.cache/huggingface/download/<name>.incomplete, which is where the Models page looks.

Why not `hf download`: on the 5090 PC the hf client moved 0.2-0.5 MB/s (plain HTTP and xet) while ranged GETs of the same pinned
URLs ran at 4-8 MB/s, and an `hf.exe` launcher breaks once its venv is moved. Evidence: qa/evidence/5090/audit/batchL_dl/.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HOST = "https://huggingface.co"
_NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")


def fetch(repo: str, revision: str, dest: Path, files: dict[str, dict]) -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", repo):
        print("error: repo/revision must be an owner/name and a full 40-hex commit", flush=True)
        return 2
    part_dir = dest / ".cache" / "huggingface" / "download"
    part_dir.mkdir(parents=True, exist_ok=True)
    for name, pin in files.items():
        if not _NAME.match(name):
            print(f"error: refusing file name {name!r}", flush=True)
            return 2
        size, sha = int(pin["size"]), pin.get("sha256")
        final, part = dest / name, part_dir / (name + ".incomplete")
        if final.is_file() and final.stat().st_size == size and (not sha or _sha(final) == sha):
            print(f"have {name}", flush=True)
            continue
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            req = urllib.request.Request(f"{HOST}/{repo}/resolve/{revision}/{name}", headers={"User-Agent": "l23-vlm-fetch", **({"Range": f"bytes={have}-"} if have else {})})
            print(f"download {name} ({size} bytes, from {have})", flush=True)
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0
                with open(part, "ab" if have else "wb") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
        if part.stat().st_size != size or (sha and _sha(part) != sha):
            part.unlink(missing_ok=True)
            print(f"error: {name} failed the size/SHA-256 check and was deleted", flush=True)
            return 1
        os.replace(part, final)
        print(f"verified {name}", flush=True)
    return 0


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    a = json.loads(sys.argv[1])
    sys.exit(fetch(a["repo"], a["revision"], Path(a["dest"]), a["files"]))
