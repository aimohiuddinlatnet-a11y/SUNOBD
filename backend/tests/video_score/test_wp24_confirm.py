"""WP-24 tests: the conservative final-mix confirmation criterion (arrange/confirm.py) and the final-render claim.

FIXTURE NOTICE: all audio here is SYNTHETIC (sines, noise, clicks at 48 kHz). These tests check the criterion's
definition (step + flux + same event, no clamping, typed reasons) and that report.final_hits never counts an
unconfirmed event as honoured. They are not evidence of sync quality on real model output. No GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.arrange import report as RP  # noqa: E402
from app.video_score.sync.events import detect_events, nearest_event  # noqa: E402

R = 48000


def pad(dur=10.0, amp=0.25):
    """FIXTURE: sustained low pad (80/160/240 Hz), no onsets."""
    t = np.arange(int(dur * R)) / R
    return amp * (np.sin(2 * np.pi * 80 * t) + 0.5 * np.sin(2 * np.pi * 160 * t + 0.3)
                  + 0.3 * np.sin(2 * np.pi * 240 * t + 1.0)) / 1.8


def burst(y, t0, f, amp, ms=30.0, tau_ms=5.0):
    s = int(round(t0 * R))
    ph = np.arange(int(ms / 1000 * R)) / R
    y = y.copy()
    y[s:s + ph.size] += amp * np.sin(2 * np.pi * f * ph) * np.exp(-ph * 1000 / tau_ms)
    return y


def test_clear_broadband_onset_is_confirmed_with_small_error():
    y = burst(0.01 * pad(), 5.0, 1000, 0.8)
    c = CF.confirm_hit(y, R, 5 * R, 40.0)
    assert c.confirmed and c.reason is None
    assert abs(c.error_ms) <= 5.0 and c.step_db >= sc.CONFIRM_MIN_STEP_DB and c.flux_z >= sc.CONFIRM_FLUX_K
    assert set(c.steps_db) == {f"{w:g}" for w in sc.CONFIRM_STEP_WINDOWS_MS}


def test_sustained_pad_and_silence_are_not_confirmed():
    assert CF.confirm_hit(pad(), R, 5 * R, 40.0).reason == CF.REASON_NO_STEP
    z = np.zeros(10 * R)
    c = CF.confirm_hit(z, R, 5 * R, 40.0)
    assert not c.confirmed


def test_band_limited_soft_event_seen_by_wp13_is_not_confirmed():
    """The B026 / arrss030 failure mode: a soft high band event over a loud low pad. WP-13 measures the rise in the
    event's own band and accepts it; the broadband mix step stays under 6 dB, so the criterion refuses it."""
    y = burst(pad(), 5.0, 7000, 0.05)
    e = nearest_event(detect_events(y, R, track_beats=False).events, 5.0, 40.0, min_confidence=0.6)
    assert e is not None and e.bands == ("air",)                       # WP-13 alone would honour this hit
    c = CF.confirm_hit(y, R, 5 * R, 40.0, ref_sample=e.sample)
    assert not c.confirmed and c.reason == CF.REASON_NO_STEP and c.step_db < sc.CONFIRM_MIN_STEP_DB


def test_onset_outside_tolerance_is_never_clamped():
    y = burst(0.01 * pad(), 5.06, 1000, 0.8)                            # 60 ms late, tolerance 40 ms
    c = CF.confirm_hit(y, R, 5 * R, 40.0)
    assert not c.confirmed
    assert CF.confirm_hit(y, R, 5 * R, 80.0).confirmed                  # inside a wider tolerance it is there


def test_wp13_event_must_be_the_same_event():
    y = burst(0.01 * pad(), 5.0, 1000, 0.8)
    c = CF.confirm_hit(y, R, 5 * R, 40.0, ref_sample=5 * R + int(0.03 * R))    # WP-13 claims 30 ms later
    assert not c.confirmed and c.reason == CF.REASON_DISAGREE and abs(c.agree_ms + 30.0) < 3.0


def test_inaudible_step_is_refused():
    y = burst(1e-5 * pad(), 5.0, 1000, 1e-3)                             # -60 dBFS click: a step, but inaudible
    c = CF.confirm_hit(y, R, 5 * R, 40.0)
    assert not c.confirmed and c.reason == CF.REASON_INAUDIBLE


def test_edge_and_chance_level():
    y = burst(0.01 * pad(), 5.0, 1000, 0.8)
    assert CF.confirm_hit(y, R, 10, 40.0).reason == CF.REASON_EDGE
    ch = CF.chance_level(pad() + 0.02 * np.random.default_rng(0).standard_normal(10 * R), R, 40.0, positions=40)
    assert ch["positions"] == 40 and ch["p_confirmed_within_tolerance"] == 0.0


def _spec(hid, t, method_cls="preferred"):
    return AR.hit_specs([NS(id=hid, cue_id="c1", hit_class=method_cls, kind="accent", target_us=int(t * 1e6),
                            tolerance_ms=40.0, accent_ok=True, recipe=None, weight=0.5)], 0, "precision", 25.0)[0]


def test_final_hits_does_not_count_unconfirmed_events_or_inaudible_accents():
    """The final claim: HONOURED needs WP-13 AND the mix criterion; a ladder ACCENT that is not confirmed is
    PLACED_NOT_VERIFIED / ACCENT_INAUDIBLE_IN_MIX and is not counted in coverage (B026 regression)."""
    y = burst(burst(pad(amp=0.08), 3.0, 1000, 0.9, ms=120, tau_ms=40), 6.0, 7000, 0.02)   # 3 s clear; 6 s soft, band-limited
    specs = [_spec("clear", 3.0), _spec("soft", 6.0), _spec("none", 8.0)]
    cue_out = {"clear": {"step_status": "HONOURED", "method": "NATIVE"},
               "soft": {"step_status": "HONOURED", "method": "ACCENT_SYNTH"},
               "none": {"step_status": "UNRESOLVED", "reason_code": "NO_CONFIDENT_EVENT"}}
    rows = {r["hit_id"]: r for r in RP.final_hits(np.stack([y, y]).T, R, specs, cue_out, mode="precision", fps=25.0,
                                                  baseline={}, alternatives={}, cue_start_us={"c1": 0})}
    assert rows["clear"]["status"] == "HONOURED" and rows["clear"]["mix_confirmation"]["confirmed"]
    assert rows["soft"]["status"] == AR.PLACED_NOT_VERIFIED
    assert rows["soft"]["reason_code"] == AR.R_ACCENT_INAUDIBLE and rows["soft"]["within_tolerance"] is False
    assert rows["soft"]["wp13_within_tolerance"] is True                # WP-13 alone would have said honoured
    assert rows["none"]["status"] == "UNRESOLVED"
    agg = RP.aggregates(list(rows.values()), "precision")
    assert agg["eligible_honoured"] == 1 and agg["placed_not_verified"] == ["soft"]
    assert agg["methods"]["ACCENT_SYNTH"] == 0
    alts = RP.unverified_alternatives(rows["soft"], "precision")
    assert {a["kind"] for a in alts} >= {"ACCENT_AT_MUSICAL_CAP", "REQUEST_CORRECTION"}


def test_confirm_params_are_in_config_hash():
    d = sc.CONFIG.to_dict()["arrangement"]
    assert d["confirm"]["min_step_db"] == sc.CONFIRM_MIN_STEP_DB == 6.0
    assert d["accent_max_over_music_db"] == sc.ACCENT_MAX_OVER_MUSIC_DB
    assert max(sc.ACCENT_GAIN_LADDER_DB) <= sc.ACCENT_MAX_OVER_MUSIC_DB
    assert sc.ACCENT_PEAK_CEILING <= 0.6 + 1e-12


@pytest.mark.parametrize("tol", [20.0, 40.0, 80.0])
def test_criterion_respects_each_tolerance(tol):
    off = (tol + 15.0) / 1000.0
    y = burst(0.01 * pad(), 5.0 + off, 1000, 0.8)
    assert not CF.confirm_hit(y, R, 5 * R, tol).confirmed
