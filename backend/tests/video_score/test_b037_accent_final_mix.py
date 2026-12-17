"""B037: accent candidate kinds ordered by measured agreement (sub_boom dropped) and trial-vs-final-mix consistency.

FIXTURE NOTICE: synthetic beds (sines + noise) at 48 kHz, no GPU, no model. Kind agreement evidence comes from
scripts/vid_p1_accent_kinds.py on real ACE-Step takes (qa/evidence/5090/vid/p1_subboom)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from app.video_score import scoring_config as sc  # noqa: E402
from app.video_score.arrange import accents as A  # noqa: E402
from app.video_score.arrange import arranger as AR  # noqa: E402
from test_wp24_arranger import hp, pad  # noqa: E402

R = AR.R


def test_sub_boom_is_not_a_candidate_and_order_follows_measured_agreement():
    # sub_boom: 0 honoured in 324 trials of the P1 harness (99.9 % of power < 120 Hz, check 7 rejects sub-band-only)
    assert "sub_boom" not in sc.ACCENT_CANDIDATE_KINDS
    assert sc.ACCENT_CANDIDATE_KINDS == ("cymbal", "impact", "tick")      # both-detector agreement order, P1 harness


def test_synth_defaults_are_the_measured_ones_and_stay_deterministic():
    a = A.synth_accent("impact", R, seed=3)
    assert a.params["brightness"] == 0.95 and a.params["decay_s"] == 0.5
    assert A.synth_accent("cymbal", R, seed=3).params["decay_s"] == 0.8
    assert A.synth_accent("tick", R, seed=3).params["decay_s"] == 0.05
    assert A.synth_accent("riser", R, seed=3).params["brightness"] == 0.5     # unchanged: never honoured either way
    assert A.synth_accent("impact", R, seed=3).sha256 == a.sha256
    # explicit parameters still win
    assert A.synth_accent("impact", R, seed=3, brightness=0.5, decay_s=0.9).params["decay_s"] == 0.9


def _bed_quiet():
    return pad(amp=0.1, noise=0.005)


def _bed_loud():
    return pad(amp=0.6, noise=0.03)


def _arr(y, hits):
    specs = AR.hit_specs(hits, 0, "precision", 25.0)
    a = AR.Arranger("c1", np.stack([y, y]), R, AR.ArrangeOptions(mode="precision", fps=25.0, gen_bpm=120,
                                                                  accents_enabled=True))
    return a, specs


def _swap_base(a, y):
    cand = a.state.copy()
    cand.base = np.stack([y, y])
    a._render(cand)
    a.state = cand


def test_trial_passes_but_final_mix_fails_is_not_reported_honoured():
    """The ladder confirmed the accent on the quiet bed; the music then changes (stand-in for a REPAINT accepted for
    another hit) so the FINAL mix does not confirm it. HONOURED must be demoted with a typed reason."""
    a, specs = _arr(_bed_quiet(), [hp("a", 6.0, cls="mandatory")])
    a.run_cpu(specs, phase_align=False)
    assert "a" in a.honoured and a.honoured["a"]["step"] == AR.ACCENT_SYNTH          # the trial passed
    _swap_base(a, _bed_loud())
    out = a.finish()
    assert out["a"]["step_status"] != AR.HONOURED, out["a"]
    assert "a" not in a.honoured
    assert any(x.get("final_audit_demoted") == "a" for x in a.log)
    last = a.attempts["a"][-1]
    assert last["result"] == "rejected" and last["reason"] == AR.R_FINAL_MIX


def test_honoured_hit_is_marked_verified_on_the_final_mix():
    a, specs = _arr(_bed_quiet(), [hp("a", 6.0, cls="mandatory")])
    out = a.run(specs, phase_align=False)
    assert out["a"]["step_status"] == AR.HONOURED and a.honoured["a"]["final_verified"] is True


def test_unverified_fallback_reruns_the_ladder_when_the_music_changed_since_the_trials():
    """Trials ran on the loud bed (not confirmable, fallback kept); the music is then replaced by a quiet bed. The
    stale trials say nothing about the new music: finish() re-runs the ladder on the final music."""
    a, specs = _arr(_bed_loud(), [hp("m", 6.0, cls="mandatory")])
    a.run_cpu(specs, phase_align=False)
    assert "m" in a._fallback and "m" not in a.honoured
    _swap_base(a, _bed_quiet())
    out = a.finish()
    assert any(x.get("re_ladder_on_final_music") == "m" for x in a.log)
    assert out["m"]["step_status"] == AR.HONOURED and out["m"]["method"] == AR.ACCENT_SYNTH, out["m"]
    assert a.honoured["m"]["final_verified"] is True


def test_unverified_fallback_without_music_change_is_not_rerun():
    a, specs = _arr(_bed_loud(), [hp("m", 6.0, cls="mandatory")])
    out = a.run(specs, phase_align=False)
    assert out["m"]["step_status"] == AR.PLACED_NOT_VERIFIED
    assert not any("re_ladder_on_final_music" in x for x in a.log)
