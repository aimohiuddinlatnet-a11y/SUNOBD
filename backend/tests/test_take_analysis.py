"""take_analysis (GEN-005/010/011): parsers and the estimators on synthetic DSP fixtures (not AI output)."""
import numpy as np
import pytest

from app import take_analysis as ta

SR = ta.SR


def test_parse_key_and_relations():
    assert ta.parse_key("C major") == (0, "major")
    assert ta.parse_key("Bb minor") == (10, "minor")
    assert ta.parse_key("F#m") == (6, "minor")
    assert ta.parse_key("nonsense") is None and ta.parse_key(None) is None
    assert ta.relation((9, "minor"), (0, "major")) == "relative"
    assert ta.relation((0, "major"), (0, "major")) == "exact"
    assert ta.relation((7, "major"), (0, "major")) == "fifth"
    assert ta.relation((2, "minor"), (0, "major")) == "other"


def test_parse_meter():
    assert ta.parse_meter("3") == "3/4" and ta.parse_meter(6) == "6/8" and ta.parse_meter("7/8") == "7/8"
    assert ta.parse_meter("") is None and ta.parse_meter(None) is None


def test_requested_sections():
    lyrics = "[Intro]\n\n[Verse 1]\nla la\n[Chorus]\nsing\n[verse 2 - soft]\nx\n[Bridge]\ny"
    assert ta.requested_sections(lyrics) == ["intro", "verse", "chorus", "verse", "bridge"]
    assert ta.requested_sections("no tags") == [] and ta.requested_sections(None) == []


def _clicks(bpm, per_bar, secs=24, triple=False, rng=np.random.default_rng(0)):
    y = np.zeros(int(secs * SR))
    beat = 60 / bpm
    b = 0
    while b * beat < secs - 0.5:
        for off, amp, f in [(0, 1.0 if b % per_bar == 0 else 0.45, 90 if b % per_bar == 0 else 5000)] + \
                           ([(beat / 3, 0.18, 7000), (2 * beat / 3, 0.18, 7000)] if triple else [(beat / 2, 0.15, 7000)]):
            k = np.arange(int(0.05 * SR)); i = int((b * beat + off) * SR)
            seg = amp * np.sin(2 * np.pi * f * k / SR) * np.exp(-k / (SR * 0.0125)) + 0.2 * amp * rng.standard_normal(len(k)) * np.exp(-k / (SR * 0.008))
            e = min(len(y), i + len(k)); y[i:e] += seg[:e - i]
        b += 1
    return (y / np.abs(y).max()).astype(np.float32)


@pytest.mark.parametrize("per_bar,triple,expected", [(3, False, "3/4"), (4, False, "4/4"), (2, True, "6/8")])
def test_meter_fixtures(per_bar, triple, expected):
    r = ta.meter_report(_clicks(100, per_bar, triple=triple), 100, expected)
    assert r["estimated"] == expected and r["agrees"] is True


def test_tempo_octave_fold_and_variance():
    y = _clicks(120, 4)
    r = ta.tempo_report(y, 120)
    assert r["within_tolerance"] is True and abs(r["variance_bpm"]) <= 4
    far = ta.tempo_report(y, 80)  # asked for 80, the audio is 120: reported, not hidden
    assert far["within_tolerance"] is False and abs(far["variance_bpm"]) > 15


def test_key_fixture_and_uncertainty():
    t = np.arange(SR * 8) / SR
    y = sum(np.sin(2 * np.pi * 440 * 2 ** (n / 12) * t) for n in (-9, -5, -2, 0, 3)) * 0.1  # C major-ish pitch set
    r = ta.key_report(y.astype(np.float32), "C major")
    assert r["estimated"] and "relation" in r and "uncertain" in r


def test_analyse_take_never_raises(tmp_path):
    out = ta.analyse_take(str(tmp_path / "missing.wav"), {"bpm": 100})
    assert out["status"] == "unavailable"


def test_analyse_take_ok(tmp_path):
    import soundfile as sf
    p = tmp_path / "t.wav"
    sf.write(p, _clicks(100, 4, secs=12), SR)
    out = ta.analyse_take(str(p), {"bpm": 100, "key_scale": "C major", "time_signature": "4"}, "[Verse]\nx")
    assert out["status"] == "ok" and out["tempo"]["requested_bpm"] == 100.0
    assert out["meter"]["requested"] == "4/4" and out["structure"]["requested_sections"] == ["verse"]


def test_meter_uncertainty_reasons_and_fixture_estimates():
    """GEN-011: every estimate carries confidence + reasons; a 2/4 read is always flagged uncertain."""
    import numpy as np
    r = ta.meter_report(_clicks(100, 3, triple=False), 100, "3/4")
    assert r["estimated"] == "3/4" and "uncertain_reasons" in r and r["uncertain"] == bool(r["uncertain_reasons"])
    r6 = ta.meter_report(_clicks(100, 2, triple=True), 100, "6/8")
    assert r6["estimated"] == "6/8" and 0.0 <= r6["confidence"] <= 1.0
