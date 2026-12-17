"""B034 regression: an inserted accent whose energy step exists only against the DECAYING TAIL of the music just before
it (not against the music's level a moment earlier) must not be claimed HONOURED.

Live run wp25prec030, hit-005 (preferred, ACCENT_SYNTH impact, target 13.560 s, level +4 dB, gain -4.44 dB = peak
ceiling): the backend confirmed it (step 20 ms 9.83 / 40 ms 7.08 dB, flux_z 71.5, post -9.73 dBFS, +6.14 dB over the
+/-0.5 s mean) while the independent verifier found no event. Offline on the saved export (docs/VID_B034_ROOT_CAUSE.md):
the host music re-attacks 90 ms before the hit (-13 dBFS) and is decaying through the 40 ms before the accent
(13.524-13.564 s: -16.81 dBFS). The accent post window (-9.73 dBFS) is 7.08 dB over that decaying tail but only 5.32 dB
over the music 20 ms earlier (13.504-13.544 s: -15.05 dBFS); the verifier's own step (pre 13.5125-13.5525 s) is 5.56 dB
< 6 dB. Raising the accent 6 dB makes both detectors agree on an event; removing it leaves no event for either.

FIXTURE NOTICE: test_b034_* fixtures are SYNTHETIC (seeded noise / sines at 48 kHz shaped with envelopes copied from the
measured 10 ms levels of the live case); not evidence of sync quality on model output. The optional REAL-LIVE-AUDIO-
EXCERPT test reads a 1.2 s excerpt of the saved live export from the QA evidence tree (outside Git) and is skipped when
that file is absent. No GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import accents as A  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from app.video_score.arrange import confirm as CF  # noqa: E402
from app.video_score.arrange import report as RP  # noqa: E402
from test_wp24_confirm import R, _spec  # noqa: E402

T0 = 5.0           # accent / hit time in the fixture
# host music level envelope (time relative to the hit in s, dBFS), rounded from the 10 ms levels of the music-only
# signal of wp25prec030 (score - stem_accents) 13.18 .. 14.16 s: a phrase from a gap 380 ms before, a re-attack 90 ms
# before (-13 dBFS) decaying through the hit, a gap, and a loud downbeat 170-190 ms after.
MUSIC_ENV = [(-0.60, -27), (-0.39, -52), (-0.38, -16), (-0.36, -13), (-0.30, -16), (-0.20, -20), (-0.10, -22),
             (-0.09, -17), (-0.08, -13), (-0.05, -14), (-0.03, -15.5), (-0.01, -19.5), (0.00, -22), (0.05, -25),
             (0.10, -30), (0.15, -42), (0.165, -51), (0.17, -20), (0.19, -9), (0.23, -13), (0.30, -18),
             (0.45, -22), (0.60, -21)]
# low-heavy tonal host (live passage: 20-100 Hz band dominant), (Hz, amplitude, phase)
PARTIALS = [(55, 1.0, 0.0), (110, 0.7, 0.3), (165, 0.4, 1.0), (220, 0.3, 2.0), (330, 0.2, 0.5), (440, 0.1, 1.5),
            (880, 0.05, 0.2)]
LIVE_GAIN_DB = -4.437  # the live accent gain (level +4 dB trial, = peak ceiling); the live accent stem equals this gain
                       # times synth_accent("impact", seed=stable_seed("accent", "hit-005", 0)) (residual 2.5e-7)


def scene(accent_db: float | None = 0.0, dur: float = 10.0, noise: float = 0.003) -> np.ndarray:
    """Music + the live accent (accent_db relative to the live gain; None = accent removed)."""
    n = int(dur * R)
    t = np.arange(n) / R - T0
    rng = np.random.default_rng(34)
    sig = sum(a * np.sin(2 * np.pi * f * t + ph) for f, a, ph in PARTIALS)
    sig = (sig / np.std(sig) + noise * rng.standard_normal(n)) / np.sqrt(1 + noise ** 2)
    ts = np.array([p[0] for p in MUSIC_ENV]); ls = np.array([p[1] for p in MUSIC_ENV], dtype=float)
    y = sig * 10 ** (np.interp(t, ts, ls, left=-120.0, right=-120.0) / 20.0)
    if accent_db is not None:
        # the LIVE accent shape (impact defaults at the time of the live run: brightness 0.5, decay 0.9; B037 changed defaults)
        acc = A.synth_accent("impact", R, seed=AR.stable_seed("accent", "hit-005", 0), brightness=0.5, decay_s=0.9)
        st = int(T0 * R) - acc.onset_index - A.detector_bias_samples(acc)
        y[st:st + acc.audio.size] += acc.audio * 10 ** ((LIVE_GAIN_DB + accent_db) / 20.0)
    return y


def _db(y, a, b):
    return 10 * np.log10(np.mean(y[int(round((T0 + a) * R)):int(round((T0 + b) * R))] ** 2) + 1e-12)


def _rows(y, method):
    specs = [_spec("acc", T0, "preferred")]
    cue_out = {"acc": {"step_status": "HONOURED", "method": method}}
    return {r["hit_id"]: r for r in RP.final_hits(np.stack([y, y]).T, R, specs, cue_out, mode="precision", fps=25.0,
                                                  baseline={}, alternatives={}, cue_start_us={"c1": 0})}


def test_b034_fixture_reproduces_the_live_relations():
    y = scene(0.0)
    c = CF.confirm_hit(None, R, int(T0 * R), 40.0, mono=y)          # composed-event rules only (checks 1-4)
    assert c.confirmed                                               # (pre-B034 the accent rules 1-5 passed too)
    assert min(c.steps_db.values()) >= sc.CONFIRM_MIN_STEP_DB        # live: 9.83 / 7.08 dB against the decaying tail
    p = (c.onset_sample / R) - T0
    post = _db(y, p, p + 0.04)
    assert post - _db(y, p - 0.06, p - 0.02) < sc.CONFIRM_MIN_STEP_DB   # vs the music 20 ms earlier (live 5.32 dB)
    assert post > _db(y, p - 0.5, p + 0.5)                           # above the +/-0.5 s mean (check 5 passes; live +6.14)
    assert not CF.confirm_hit(None, R, int(T0 * R), 40.0, mono=scene(None)).confirmed   # music alone: no event
    assert not CF.confirm_hit(None, R, int(T0 * R), 40.0, mono=scene(-6.0)).confirmed   # -6 dB: no event (as live)


def test_b034_accent_over_decaying_tail_is_not_honoured_on_the_final_render():
    """FAILS before the B034 fix (status was HONOURED), passes after."""
    acc = _rows(scene(0.0), "ACCENT_SYNTH")["acc"]
    assert acc["wp13_within_tolerance"] is True                      # WP-13 alone sees an event (as live)
    assert acc["status"] == AR.PLACED_NOT_VERIFIED, acc["mix_confirmation"]
    assert acc["reason_code"] == AR.R_ACCENT_INAUDIBLE and acc["within_tolerance"] is False
    mc = acc["mix_confirmation"]
    assert mc["confirmed"] is False and mc["reason"] == CF.REASON_NOT_ABOVE_RECENT_MUSIC
    assert mc["post_over_context_db"] > 0.0                          # check 5 alone would have passed it (the B034 gap)
    assert mc["step_over_recent_music_db"] < sc.CONFIRM_MIN_STEP_DB <= mc["step_db"]


def test_b034_louder_accent_is_honoured():
    """+6 dB (the live counterfactual where the independent verifier finds the event too)."""
    acc = _rows(scene(6.0), "ACCENT_SYNTH")["acc"]
    assert acc["status"] == "HONOURED", acc["mix_confirmation"]
    assert acc["mix_confirmation"]["step_over_recent_music_db"] >= sc.CONFIRM_MIN_STEP_DB


def test_b034_rule_applies_to_inserted_accents_only_and_in_the_cue_check():
    y = scene(0.0)
    assert _rows(y, "NATIVE")["acc"]["status"] == "HONOURED"         # composed events: unchanged WP-24 criterion
    buf = AR.preroll_buffer(y)
    assert AR.confirm_in_cue(buf, int(T0 * R), 40.0).confirmed
    c = AR.confirm_in_cue(buf, int(T0 * R), 40.0, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_NOT_ABOVE_RECENT_MUSIC
    assert c.onset_sample is not None and abs(c.error_ms) <= 10.0    # onset still reported, never clamped


def test_b034_guard_is_the_short_step_window_and_in_the_config_hash():
    assert sc.CONFIRM_ACCENT_PRE_GUARD_MS == min(sc.CONFIRM_STEP_WINDOWS_MS) == 20.0
    assert sc.confirm_dict()["accent_pre_guard_ms"] == sc.CONFIRM_ACCENT_PRE_GUARD_MS
    assert sc.CONFIRM_MIN_STEP_DB == 6.0                             # no threshold loosened


EXCERPT = (Path(__file__).resolve().parents[4] / "qa" / "evidence" / "5090" / "vid" / "b034_root_cause"
           / "REAL-LIVE-AUDIO-EXCERPT__wp25prec030_13.0-14.2s.npz")


@pytest.mark.skipif(not EXCERPT.is_file(), reason="REAL-LIVE-AUDIO-EXCERPT not present (QA evidence tree, not in Git)")
def test_b034_real_live_audio_excerpt():
    """REAL-LIVE-AUDIO-EXCERPT: 13.0-14.2 s of the saved wp25prec030 export (mono float32) and of its accent stem."""
    d = np.load(EXCERPT)
    mix, acc, sr, t0 = d["mix"].astype(np.float64), d["accent"].astype(np.float64), int(d["sr"]), float(d["t0_s"])
    tg = int(round((13.560 - t0) * sr))
    c = CF.confirm_hit(None, sr, tg, 40.0, mono=mix, accent=True)
    assert not c.confirmed and c.reason == CF.REASON_NOT_ABOVE_RECENT_MUSIC
    assert c.error_ms == 4.0 and c.steps_db == {"20": 9.829, "40": 7.078}     # the saved live numbers
    assert c.step_over_recent_music_db < sc.CONFIRM_MIN_STEP_DB
    louder = CF.confirm_hit(None, sr, tg, 40.0, mono=mix + acc * (10 ** (6 / 20) - 1), accent=True)
    assert louder.confirmed                                          # +6 dB accent: honoured (verifier agrees, b034_repro)
    assert not CF.confirm_hit(None, sr, tg, 40.0, mono=mix - acc, accent=True).confirmed   # accent removed
