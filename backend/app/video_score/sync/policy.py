"""Hard stretch / slew policy checks on integer-sample warp breakpoints (WP-15, scoring_config.py definitions).

`check_warp` is exact: limits are decimal-exact Fractions (0.06 is 6/100) and every comparison is integer arithmetic on
the breakpoint sample indices, so "exactly at the limit" passes and "limit + 1 sample" fails, with no float epsilon.
`assert_warp` raises the typed POLICY_VIOLATION error (blocks the render); it never merely warns.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence

from ...l23.errors import ErrorCode, L23Error
from .. import scoring_config as sc

STRETCH_LIMIT = "STRETCH_LIMIT"
SLEW_LIMIT = "SLEW_LIMIT"
CEILING = "ABSOLUTE_CEILING"
NON_MONOTONIC = "NON_MONOTONIC"


@dataclass(frozen=True)
class Violation:
    code: str
    index: int          # warp segment index (STRETCH/CEILING/NON_MONOTONIC) or interior breakpoint index (SLEW)
    value: float        # measured d_k or s_k (dimensionless)
    limit: float
    at_sample: int      # output-time sample of the segment start / breakpoint

    def to_dict(self) -> dict:
        return {"code": self.code, "index": self.index, "value": round(self.value, 6), "limit": self.limit,
                "at_sample": self.at_sample}


def check_warp(music: Sequence[int], video: Sequence[int], stretch_limit: float, slew_limit: float = sc.SLEW_LIMIT,
               ceiling: float = sc.ABSOLUTE_STRETCH_CEILING) -> list[Violation]:
    """All policy violations of the breakpoints (m_k, v_k) (integer samples). Empty list = compliant."""
    out: list[Violation] = []
    L, S, C = sc.exact(stretch_limit), sc.exact(slew_limit), sc.exact(ceiling)
    m = [int(x) for x in music]
    v = [int(x) for x in video]
    if len(m) != len(v):
        raise ValueError("music and video breakpoints must have equal length")
    ok_seg = []
    for k in range(len(m) - 1):
        dm, dv = m[k + 1] - m[k], v[k + 1] - v[k]
        if dm <= 0 or dv <= 0:
            out.append(Violation(NON_MONOTONIC, k, 0.0, 0.0, v[k]))
            ok_seg.append(False)
            continue
        ok_seg.append(True)
        dev = Fraction(abs(dv - dm), dm)
        if dev > C:
            out.append(Violation(CEILING, k, float(dev), float(C), v[k]))
        if dev > L:
            out.append(Violation(STRETCH_LIMIT, k, float(dev), float(L), v[k]))
    for k in range(1, len(m) - 1):
        if not (ok_seg[k - 1] and ok_seg[k]):
            continue
        dm0, dv0 = m[k] - m[k - 1], v[k] - v[k - 1]
        dm1, dv1 = m[k + 1] - m[k], v[k + 1] - v[k]
        # s = |r1/r0 - 1| = |dv1*dm0 - dm1*dv0| / (dm1*dv0)
        s = Fraction(abs(dv1 * dm0 - dm1 * dv0), dm1 * dv0)
        if s > S:
            out.append(Violation(SLEW_LIMIT, k, float(s), float(S), v[k]))
    return out


def assert_warp(music: Sequence[int], video: Sequence[int], mode: str, config_hash: Optional[str] = None) -> None:
    """Raise POLICY_VIOLATION (blocks the render) when the warp breaks the mode's hard limits."""
    p = sc.policy_for(mode)
    bad = check_warp(music, video, p.stretch_limit, p.slew_limit)
    if bad:
        first = bad[0]
        err = L23Error(ErrorCode.POLICY_VIOLATION,
                       f"{len(bad)} warp policy violation(s) in {mode} mode; first: {first.code} "
                       f"{first.value * 100:.3f} % > {first.limit * 100:.3f} % at output sample {first.at_sample} "
                       f"(config {(config_hash or sc.config_hash())[:12]})")
        err.violations = [b.to_dict() for b in bad]
        raise err
