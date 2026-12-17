"""B029 regression: a synthetic accent sized against a near-silent decay gap must not be claimed HONOURED.

Live run wp24prec060, hit-007 (mandatory cut, t = 7.840 s): the arranger placed an ACCENT_SYNTH whose level was taken
from the 200 ms of music after the target, which was a decay gap at about -55 dBFS. The accent (post-onset 40 ms
-36.6 dBFS) rose 18 dB over that gap, so the WP-24 step / flux checks (both relative to the immediately preceding
20 / 40 ms and to a robust, scale-free flux context) confirmed it, although it sat 9.9 dB UNDER the surrounding music
(mean power over +/- 0.5 s, -26.7 dBFS) and 17-21 dB under the neighbouring hits 450 ms before / 250 ms after. The
independent verifier found no event there (DISAGREEMENT_NO_INDEPENDENT_EVENT). See docs/VID_B029_ROOT_CAUSE.md.

FIXTURE NOTICE: all audio here is SYNTHETIC (sines, decaying bursts at 48 kHz) that reproduces the measured level
relations of the live case; it is not evidence of sync quality on model output. No GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.arrange import report as RP  # noqa: E402
from test_wp24_confirm import R, _spec, burst, pad  # noqa: E402

QUIET = 0.03       # accent peak ~ -30 dBFS: like hit-007 (peak -30.7 dBFS)
LOUD = 0.5         # accent peak ~ -6 dBFS: like the other confirmed accents of the run (peaks -4 .. -13 dBFS)


def scene(acc_amp: float) -> np.ndarray:
    """Near-silent bed (~ -55 dBFS), loud musical hits 450 ms before and 250 ms after the target (as hit-005 /
    hit-008 around hit-007), and the accent under test at 5.0 s."""
    y = 0.014 * pad()
    y = burst(y, 4.55, 900, 0.5, ms=400, tau_ms=90)
    y = burst(y, 5.25, 1100, 0.5, ms=400, tau_ms=90)
    return burst(y, 5.0, 1000, acc_amp, ms=200, tau_ms=40)


def _db(y, a, b):
    return 10 * np.log10(np.mean(y[int(a * R):int(b * R)] ** 2) + 1e-12)


def _rows(y, method):
    specs = [_spec("acc", 5.0, "mandatory"), _spec("h1", 4.55, "mandatory"), _spec("h2", 5.25, "mandatory")]
    cue_out = {"acc": {"step_status": "HONOURED", "method": method},
               "h1": {"step_status": "HONOURED", "method": "NATIVE"},
               "h2": {"step_status": "HONOURED", "method": "NATIVE"}}
    return {r["hit_id"]: r for r in RP.final_hits(np.stack([y, y]).T, R, specs, cue_out, mode="precision", fps=25.0,
                                                  baseline={}, alternatives={}, cue_start_us={"c1": 0})}


def test_fixture_reproduces_the_live_level_relations():
    y = scene(QUIET)
    pre, post, ctx = _db(y, 4.96, 5.0), _db(y, 5.0, 5.04), _db(y, 4.5, 5.5)
    assert pre < -50.0                       # the gap the accent was sized against
    assert post - pre > 6.0                  # a real broadband step (what WP-24 checks)
    assert post > -50.0                      # above the absolute audibility floor
    assert post < ctx                        # ... but under the music around it (the B029 condition)


def test_b029_quiet_accent_in_gap_is_not_honoured_on_the_final_render():
    """FAILS before the B029 fix (status was HONOURED), passes after."""
    rows = _rows(scene(QUIET), "ACCENT_SYNTH")
    acc = rows["acc"]
    assert acc["wp13_within_tolerance"] is True                    # WP-13 alone sees an event (as in the live run)
    assert acc["status"] == AR.PLACED_NOT_VERIFIED, acc["mix_confirmation"]
    assert acc["within_tolerance"] is False
    assert acc["reason_code"] == AR.R_ACCENT_INAUDIBLE
    mc = acc["mix_confirmation"]
    assert mc["confirmed"] is False and mc["reason"] == CF.REASON_BELOW_CONTEXT
    assert mc["post_over_context_db"] < 0.0 and mc["context_dbfs"] is not None
    assert rows["h1"]["status"] == "HONOURED" and rows["h2"]["status"] == "HONOURED"   # neighbours unaffected
    agg = RP.aggregates(list(rows.values()), "precision")
    assert agg["mandatory_honoured"] == 2 and "acc" in agg["mandatory_unresolved"]


def test_b029_accent_at_musical_level_is_still_honoured():
    rows = _rows(scene(LOUD), "ACCENT_SYNTH")
    assert rows["acc"]["status"] == "HONOURED"
    assert rows["acc"]["mix_confirmation"]["post_over_context_db"] >= 0.0


def test_b029_context_rule_applies_to_inserted_accents_only():
    """A composed (NATIVE / WARP) event keeps the unchanged WP-24 criterion; the context rule judges whether an
    INSERTED accent marks the hit within the music, it is not a new loudness rule for the music itself."""
    y = scene(QUIET)
    assert CF.confirm_hit(y, R, 5 * R, 40.0).confirmed
    c = CF.confirm_hit(y, R, 5 * R, 40.0, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_BELOW_CONTEXT
    assert c.onset_sample is not None and abs(c.error_ms) <= 5.0        # the onset is still reported (no clamping)
    assert _rows(y, "NATIVE")["acc"]["status"] == "HONOURED"


def test_b029_arranger_cue_level_check_uses_the_same_rule():
    y = scene(QUIET)
    buf = AR.preroll_buffer(y)
    assert AR.confirm_in_cue(buf, 5 * R, 40.0).confirmed
    c = AR.confirm_in_cue(buf, 5 * R, 40.0, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_BELOW_CONTEXT
