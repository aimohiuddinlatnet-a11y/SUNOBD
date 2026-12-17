"""P1 regression: an inserted accent whose energy lies only in the SUB band (< 150 Hz) must not be confirmed on the mix.

Found by scripts/vid_p1_accent_kinds.py (qa/evidence/5090/vid/p1_subboom): on 8 s excerpts of real ACE-Step takes, the
arranger's mix criterion (arrange/confirm.py checks 1-6) confirmed 9 of 162 sub_boom trials (one rain-texture position,
every trial: bn_rain_60_turbo_lm17 at 22.07 s) where the independent verifier found no event. A ~48 Hz sub_boom puts all
its POWER in the sub band, so the broadband power step is huge (17.9 .. 21.8 dB), but in the log-magnitude flux it
occupies about two bins of ~340; the backend flux z (robust, MAD-scaled) was a marginal 10.4 .. 10.8 against K = 10 on
stationary rain, the verifier's flux (mean + 2.5 std) 37.7 against a threshold of 43. The arranger never honoured these
only because WP-13 confidence stays under 0.7 for a sub_boom (0 of 162 trials had a confident WP-13 event); the mix
criterion alone was not the safeguard it claims to be. Check 7 (CONFIRM_ACCENT_SUB_BAND_HZ) requires the existing 6 dB
step to hold also above the sub band; the sub_boom excerpt measures 3.03 dB there, every confirmed impact / cymbal / tick
excerpt >= 11.5 dB. Fails before the fix (confirmed=True), passes after.

FIXTURE NOTICE: the REAL-AI excerpts are 8 s of real ACE-Step output mixed with the synthetic accents (accents.py) at
the same positions as the harness; skipped when the QA evidence tree is absent. No GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import accents as A  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402

CASES = (Path(__file__).resolve().parents[4] / "qa" / "evidence" / "5090" / "vid" / "p1_subboom"
         / "REAL-AI-EXCERPTS__p1_cases.npz")
real = pytest.mark.skipif(not CASES.is_file(), reason="REAL-AI excerpts not present (QA evidence tree, not in Git)")


def _case(name):
    d = np.load(CASES)
    return d[name + "__mix"].astype(np.float64), d[name + "__music"].astype(np.float64), int(d["sr"]), int(d["target"])


@real
def test_real_sub_boom_on_rain_is_not_confirmed_sub_band_only():
    mix, music, sr, tg = _case("sub_boom_rain")
    c = CF.confirm_hit(None, sr, tg, 40.0, mono=mix, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_SUB_BAND_ONLY
    assert c.step_db >= sc.CONFIRM_MIN_STEP_DB and c.step_over_recent_music_db >= sc.CONFIRM_MIN_STEP_DB   # checks 1-6 pass
    assert c.post_dbfs - c.context_dbfs > 0.0                        # check 5 passes
    assert c.step_above_sub_db < sc.CONFIRM_MIN_STEP_DB              # 3.03 dB
    assert abs(c.error_ms) <= 10.0 and c.onset_sample is not None    # onset reported, never clamped
    assert CF.confirm_hit(None, sr, tg, 40.0, mono=mix).confirmed    # composed rules (checks 1-4) alone still pass it: the gap
    assert not CF.confirm_hit(None, sr, tg, 40.0, mono=music, accent=True).confirmed   # music alone: nothing


@real
@pytest.mark.parametrize("name", ["impact_agreed", "cymbal_agreed", "tick_agreed"])
def test_real_accents_with_content_above_the_sub_band_are_still_confirmed(name):
    mix, music, sr, tg = _case(name)
    c = CF.confirm_hit(None, sr, tg, 40.0, mono=mix, accent=True)
    assert c.confirmed, c.to_dict(sr)
    assert c.step_above_sub_db >= sc.CONFIRM_MIN_STEP_DB


def test_synthetic_sub_boom_over_noise_is_sub_band_only_and_a_click_layer_is_not():
    sr, n, t0 = 48000, 8 * 48000, 4 * 48000
    rng = np.random.default_rng(7)
    bed = 0.03 * rng.standard_normal(n)
    boom = A.synth_accent("sub_boom", sr, seed=3)
    y = bed.copy()
    y[t0 - boom.onset_index:t0 - boom.onset_index + boom.audio.size] += 0.5 * boom.audio
    c = CF.confirm_hit(None, sr, t0, 40.0, mono=y, accent=True)
    assert not c.confirmed and c.reason in (CF.REASON_SUB_BAND_ONLY, CF.REASON_NO_FLUX), c.to_dict(sr)
    assert c.step_db >= sc.CONFIRM_MIN_STEP_DB                       # the power step is there; the content is not
    imp = A.synth_accent("impact", sr, seed=3)
    z = bed.copy()
    z[t0 - imp.onset_index:t0 - imp.onset_index + imp.audio.size] += 0.5 * imp.audio
    ci = CF.confirm_hit(None, sr, t0, 40.0, mono=z, accent=True)
    assert ci.step_above_sub_db is None or ci.step_above_sub_db >= sc.CONFIRM_MIN_STEP_DB or not ci.confirmed


def test_sub_band_corner_is_the_wp13_sub_band_edge_and_in_the_config_hash():
    from app.video_score.sync import events as EV
    assert sc.CONFIRM_ACCENT_SUB_BAND_HZ == EV.BANDS_HZ[0][2] == 150.0
    assert sc.confirm_dict()["accent_sub_band_hz"] == 150.0
    assert sc.CONFIRM_MIN_STEP_DB == 6.0                             # no threshold loosened
    assert CF.REASON_SUB_BAND_ONLY in CF.REASONS
