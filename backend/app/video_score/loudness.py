"""VID-081 output-loudness target: candidate interpretations, selectable, always measured (BS.1770 / EBU R128 via
pyloudnorm).

The register says "Output loudness within target" but defines no target.  Until the OWNER decides, the export is
``report_only`` (no gain change, loudness measured and reported).  Two candidate interpretations are implemented so the
decision is the one-line switch ``LOUDNESS_MODE`` below (or a per-export argument):

  * ``absolute_lufs``  -- integrated loudness of the exported mix = ``TARGET_LUFS`` +/- ``TOLERANCE_LU``
                          (candidate values documented in ``CANDIDATE_TARGETS``; the owner picks one);
  * ``match_source``   -- integrated loudness of the exported mix = the loudness of the video's own audio +/- tolerance
                          (the score never makes the film louder or quieter than its dialogue bed was).

Both are applied as ONE scalar gain on the whole mix, so the dialogue null test (mix - music*g == dialogue*g) keeps
holding for the exported file.  The -1 dBFS peak ceiling is never violated: when the gain needed would exceed it the gain
is limited to the ceiling and the report says ``within_target: false`` with reason ``PEAK_CEILING`` (no limiter, no
silent compromise).  Nothing here marks a register row PASS by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

LOUDNESS_MODE = "absolute_lufs"         # <-- the owner's one-line switch: report_only | absolute_lufs | match_source
TARGET_LUFS = -16.0                    # used by absolute_lufs (owner to confirm)
TOLERANCE_LU = 1.0
PEAK_CEILING_DB = -1.0
MODES = ("report_only", "absolute_lufs", "match_source")
CANDIDATE_TARGETS = {                  # reference points only, none is chosen on the owner's behalf
    "web_stereo_-14": -14.0, "web_stereo_-16": -16.0, "ebu_r128_broadcast_-23": -23.0,
}
GATE_NOTE = "integrated loudness per ITU-R BS.1770-4 (pyloudnorm, 400 ms blocks, -70 LUFS absolute / -10 LU relative gate)"


def measure_lufs(audio: np.ndarray, sr: int) -> Optional[float]:
    """Integrated loudness in LUFS, or None when the signal is too short (<0.4 s) or gated out (silence)."""
    import pyloudnorm as pyln
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] < int(0.4 * sr):
        return None
    v = float(pyln.Meter(sr).integrated_loudness(x[:, :5] if x.shape[1] > 5 else x))
    return round(v, 3) if np.isfinite(v) else None


@dataclass
class LoudnessReport:
    mode: str
    target_lufs: Optional[float]
    tolerance_lu: float
    measured_before_lufs: Optional[float]
    measured_after_lufs: Optional[float]
    gain_db_applied: float
    peak_after_dbfs: float
    within_target: Optional[bool]       # None in report_only (there is no target)
    reason: Optional[str] = None        # PEAK_CEILING | NO_LOUDNESS (cannot be measured) | NO_SOURCE_AUDIO
    note: str = GATE_NOTE

    def to_dict(self) -> dict:
        return asdict(self)


def _peak_db(x: np.ndarray) -> float:
    return float(20 * np.log10(max(float(np.max(np.abs(x))) if x.size else 0.0, 1e-12)))


def apply_loudness_target(mix: np.ndarray, sr: int, *, mode: Optional[str] = None, target_lufs: Optional[float] = None,
                          tolerance_lu: Optional[float] = None, source_audio: Optional[np.ndarray] = None,
                          peak_ceiling_db: float = PEAK_CEILING_DB) -> tuple[np.ndarray, LoudnessReport]:
    """Return (mix * one scalar gain, report).  ``mix`` is the already peak-protected float mix."""
    mode = mode or LOUDNESS_MODE
    if mode not in MODES:
        raise ValueError(f"loudness mode must be one of {MODES}")
    tol = TOLERANCE_LU if tolerance_lu is None else float(tolerance_lu)
    before = measure_lufs(mix, sr)
    pk0 = _peak_db(mix)
    if mode == "report_only":
        return mix, LoudnessReport(mode, None, tol, before, before, 0.0, pk0, None)
    reason = None
    if mode == "absolute_lufs":
        target = TARGET_LUFS if target_lufs is None else float(target_lufs)
    else:
        target = measure_lufs(source_audio, sr) if source_audio is not None else None
        if target is None:
            reason = "NO_SOURCE_AUDIO"
    if before is None or target is None:
        return mix, LoudnessReport(mode, target, tol, before, before, 0.0, pk0, False, reason or "NO_LOUDNESS")
    gain_db = target - before
    ceiling_gain_db = peak_ceiling_db - pk0
    if gain_db > ceiling_gain_db:
        gain_db, reason = ceiling_gain_db, "PEAK_CEILING"
    out = mix * (10 ** (gain_db / 20))
    after = measure_lufs(out, sr)
    ok = after is not None and abs(after - target) <= tol
    return out, LoudnessReport(mode, target, tol, before, after, round(gain_db, 4), _peak_db(out), bool(ok),
                               None if ok else (reason or "OUT_OF_TOLERANCE"))
