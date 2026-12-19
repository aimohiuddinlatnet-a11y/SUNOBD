"""Distinct per-scene frames for the VLM (VID-021: "up to 3 frames per scene").

``extract_scene_frames`` decodes the clip once and writes, for each scene, ``n`` JPEGs taken at the centres of ``n``
equal slices of the scene (n=1: the middle). Files are named ``scene_{idx:04d}_v{k}.jpg`` strictly inside ``out_dir``;
scene text/ids are never used in a path. Frames are 320 px wide (the analysis decode width).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..media import MediaError
from .motion import _write_thumb  # noqa: F401  (same JPEG writer / path guard)
from .scenes import iter_frames


def extract_scene_frames(path, ranges: Sequence[dict], n: int, out_dir, *, roots=None, cancel=None) -> dict[int, list[str]]:
    """ranges: ``[{idx, start_frame, end_frame(exclusive)}]`` -> ``{idx: [jpeg path, ...]}`` (``n`` per scene, ordered)."""
    import cv2
    n = max(1, min(3, int(n)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    want: dict[int, list[tuple[int, int]]] = {}
    for r in ranges:
        a, b = int(r["start_frame"]), max(int(r["start_frame"]) + 1, int(r["end_frame"]))
        for k in range(n):
            fi = min(b - 1, a + int((b - a) * (k + 0.5) / n))
            want.setdefault(fi, []).append((int(r["idx"]), k))
    last = max(want) if want else -1
    res: dict[int, list[str]] = {int(r["idx"]): [""] * n for r in ranges}
    for i, f in iter_frames(path, 320, roots=roots, cancel=cancel):
        if i in want:
            for si, k in want[i]:
                dest = (out / f"scene_{si:04d}_v{k}.jpg").resolve()
                if dest.parent != out:
                    raise MediaError("UNSAFE_PATH", "frame path escaped the output directory")
                ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise MediaError("ANALYSIS_FAILED", "frame could not be encoded")
                dest.write_bytes(buf.tobytes())
                res[si][k] = str(dest)
        if i >= last:
            break
    return {si: [p for p in ps if p] for si, ps in res.items()}
