"""P1 hit-006 (wp26prec030, preferred, sub_boom accent at 16.640 s, +2 dB): the independent verifier reports an event
at 16.645 s (step 6.1 dB, 0.1 dB over its 6 dB minimum) while the backend reports PLACED_NOT_VERIFIED. Offline analysis
of the saved export (qa/evidence/5090/vid/p1_subboom, qa/evidence/5090/vid/p1_subboom): this is CORRECT CONSERVATISM, not a defect.

  * Measurement point: backend onset 16.644 s (+4.0 ms), verifier 16.645 s; both within 1 ms. Not a time-base problem.
  * WP-13 (confidence floor 0.7 is not the cause): the flux candidate at 16.645 s is dropped as 'rise_too_small', the
    accent group rises 5.57 dB < MIN_RISE_DB 6.0 dB over its -60..-20 ms pre window.
  * Mix criterion: checks 1-5 pass (step 20/40 ms 9.79 / 7.50 dB, post -14.51 dBFS, +2.71 dB over the +/-0.5 s mean) and
    check 6 (B034) fails: against the music of the guarded pre window the step is 5.33 dB < 6 dB. The music decays
    8 dB over the 100 ms before the accent (-15.8 -> -23.8 dBFS in 20 ms blocks); only the last 20 ms are quiet.
  * The verifier's own step (pre window 16.595-16.635 s) is 5.96 dB without its onset refinement and 6.1 dB with it;
    its chance level on this file is 0.20 (event within 40 ms at a random position).
Three independent measurements of the same accent (WP-13 5.57, mix guard 5.33, verifier without refinement 5.96) sit
under the project's 6 dB audible-step minimum; the verifier's 6.1 is a 0.1 dB edge case of its pre-window placement.
No threshold was changed. The same hit at +4 dB-class strength is honoured (wp25prec030: 9.40 dB, wp24prec030: 7.43 dB).

FIXTURE NOTICE: the excerpt test reads a 1.2 s REAL-LIVE-AUDIO-EXCERPT of the saved wp26prec030 export (outside Git) and
is skipped when absent. No GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.sync import events as EV  # noqa: E402

EXCERPT = (Path(__file__).resolve().parents[4] / "qa" / "evidence" / "5090" / "vid" / "p1_subboom"
           / "REAL-LIVE-AUDIO-EXCERPT__wp26prec030_16.0-17.2s.npz")
pytestmark = pytest.mark.skipif(not EXCERPT.is_file(), reason="REAL-LIVE-AUDIO-EXCERPT not present (QA evidence tree)")


def _load():
    d = np.load(EXCERPT)
    sr, t0 = int(d["sr"]), float(d["t0_s"])
    return d["mix"].astype(np.float64), d["accent"].astype(np.float64), sr, t0, int(round((16.640 - t0) * sr))


def test_hit006_verdict_and_reason_are_pinned():
    mix, acc, sr, t0, tg = _load()
    c = CF.confirm_hit(None, sr, tg, 40.0, mono=mix, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_NOT_ABOVE_RECENT_MUSIC
    assert c.error_ms == 4.0                                       # measured where the verifier finds it (+5 ms)
    assert c.steps_db == {"20": 9.794, "40": 7.498}               # checks 1-3 pass
    assert c.post_dbfs - c.context_dbfs > 0.0                      # check 5 (B029) passes
    assert c.step_over_recent_music_db == pytest.approx(5.334, abs=0.01) and c.step_over_recent_music_db < sc.CONFIRM_MIN_STEP_DB
    assert sc.CONFIRM_MIN_STEP_DB == 6.0 and sc.CONFIRM_ACCENT_PRE_GUARD_MS == 20.0     # nothing loosened


def test_hit006_wp13_also_rejects_it_as_rise_too_small():
    mix, acc, sr, t0, tg = _load()
    tr = []
    EV.detect_events(mix, sr, trace=tr, track_beats=False, min_confidence=0.0)
    near = [t for t in tr if abs(t["t_s"] - (16.645 - t0)) <= 0.02]
    assert len(near) == 1 and near[0]["status"] == "rise_too_small"
    assert near[0]["rise_db"] < EV.MIN_RISE_DB                      # 5.57 dB < 6 dB


def test_hit006_is_a_threshold_edge_case_and_a_stronger_accent_is_honoured():
    mix, acc, sr, t0, tg = _load()
    assert not CF.confirm_hit(None, sr, tg, 40.0, mono=mix - acc, accent=True).confirmed       # accent removed: nothing
    louder = CF.confirm_hit(None, sr, tg, 40.0, mono=mix + acc * (10 ** (3 / 20) - 1), accent=True)
    assert louder.confirmed and louder.step_over_recent_music_db >= sc.CONFIRM_MIN_STEP_DB      # +3 dB: honoured
