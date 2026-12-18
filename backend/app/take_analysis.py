"""Measured properties of a generated take against what was requested (GEN-005, GEN-010, GEN-011).

Everything here is an *estimate from the audio signal*, stored on the take as params["analysis"] and shown on the take
card. It never changes the audio and never claims the engine obeyed a constraint: the numbers are the measurement and
`within_tolerance` / `agrees` say how it compares with the request. Tempo can be octave-ambiguous, key is weak for
ambiguous material, and meter 3/4-vs-6/8 is a heuristic; each carries a confidence.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

SR = 22050
HOP = 512
MAX_SECONDS = 60.0
BPM_TOL_ABS = 3.0
BPM_TOL_REL = 0.03
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
METERS = {"2/4": 2, "3/4": 3, "4/4": 4, "6/8": 2, "9/8": 3, "12/8": 4}


def _num(value: Any) -> Optional[float]:
    try:
        v = float(str(value).strip().split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    return v if v > 0 else None


def parse_key(text: Any) -> Optional[tuple[int, str]]:
    """'C major', 'F# minor', 'Bb Major', 'Am' -> (pitch class, mode); None when it cannot be read."""
    if not isinstance(text, str):
        return None
    m = re.match(r"^\s*([A-Ga-g])([#b♯♭]?)\s*(major|minor|maj|min|m)?\s*$", text)
    if not m:
        return None
    letter, acc, mode = m.group(1).upper(), m.group(2).replace("♯", "#").replace("♭", "b"), (m.group(3) or "major")
    name = letter + ("#" if acc == "#" else "")
    if acc == "b":
        name = _FLAT.get((letter + "B"), letter)
    if name not in NOTE_NAMES:
        return None
    return NOTE_NAMES.index(name), ("minor" if mode.lower() in ("minor", "min", "m") else "major")


def parse_meter(value: Any) -> Optional[str]:
    """ACE-Step sends the numerator ('4', '3', '6'); a full '6/8' is also accepted."""
    s = str(value).strip() if value is not None else ""
    if re.fullmatch(r"\d+/\d+", s):
        return s
    return {"2": "2/4", "3": "3/4", "4": "4/4", "6": "6/8", "9": "9/8", "12": "12/8"}.get(s)


def relation(est: tuple[int, str], req: tuple[int, str]) -> str:
    """'exact', 'relative' (relative major/minor), 'fifth' (dominant/subdominant, same mode) or 'other'."""
    (et, em), (rt, rm) = est, req
    if et == rt and em == rm:
        return "exact"
    if em != rm and ((em == "minor" and (et + 3) % 12 == rt) or (em == "major" and (et - 3) % 12 == rt)):
        return "relative"
    if em == rm and (et - rt) % 12 in (5, 7):
        return "fifth"
    return "other"


def _load(path: str):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, duration=MAX_SECONDS)
    return y


def tempo_report(y: np.ndarray, requested: Any = None) -> dict:
    """Measured BPM. `requested` is the octave prior: the raw estimate is folded by x0.5 / x2 to the octave closest to the
    request, both numbers are returned. variance = estimated - requested."""
    import librosa
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    req = _num(requested)
    raw = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=SR, hop_length=HOP))[0])
    prior = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset, sr=SR, hop_length=HOP,
                                                      start_bpm=req or 120.0))[0])
    out: dict[str, Any] = {"estimated_bpm": round(raw, 1), "requested_bpm": req}
    if req:
        cands = [raw, raw * 2, raw / 2, prior]
        best = min(cands, key=lambda c: abs(c - req))
        folded_ok = abs(best - req) <= max(BPM_TOL_ABS, BPM_TOL_REL * req)
        out.update(octave_folded_bpm=round(best, 1), variance_bpm=round(best - req, 1),
                   variance_pct=round(100 * (best - req) / req, 1), within_tolerance=bool(folded_ok),
                   octave_error=bool(abs(raw - req) > max(BPM_TOL_ABS, BPM_TOL_REL * req) and folded_ok),
                   tolerance_bpm=round(max(BPM_TOL_ABS, BPM_TOL_REL * req), 1))
        if not folded_ok:
            # a 3:4 / 2:3 relation (shuffle or triplet feel read as the pulse) is reported, never counted as a match
            tol = max(BPM_TOL_ABS, BPM_TOL_REL * req)
            for ratio, name in ((0.75, "3/4"), (4 / 3, "4/3"), (2 / 3, "2/3"), (1.5, "3/2")):
                if abs(raw * ratio - req) <= tol:
                    out["metric_ratio_match"] = name
                    break
    return out


def key_report(y: np.ndarray, requested: Any = None) -> dict:
    import librosa
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP * 2).mean(axis=1)
    if not np.any(chroma > 0):
        return {"estimated": None, "requested": requested or None, "uncertain": True}
    scores = []
    for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
        for t in range(12):
            scores.append((float(np.corrcoef(chroma, np.roll(prof, t))[0, 1]), t, mode))
    scores.sort(reverse=True)
    (r1, t1, m1), (r2, t2, m2) = scores[0], scores[1]
    margin = r1 - r2
    out: dict[str, Any] = {"estimated": f"{NOTE_NAMES[t1]} {m1}", "correlation": round(r1, 3),
                           "runner_up": f"{NOTE_NAMES[t2]} {m2}", "margin": round(margin, 3),
                           "uncertain": bool(margin < 0.05 or r1 < 0.6),
                           "requested": requested or None}
    req = parse_key(requested)
    if req:
        rel = relation((t1, m1), req)
        out["relation"] = rel
        out["agrees"] = rel == "exact"
        out["agrees_loosely"] = rel in ("exact", "relative")
    return out


def meter_report(y: np.ndarray, bpm_hint: Any = None, requested: Any = None) -> dict:
    """Meter among 2/4, 3/4, 4/4, 6/8, 9/8, 12/8 from accent periodicity on tracked beats plus a triple-vs-duple subdivision
    test. A heuristic with a confidence; fixtures cover 3/4, 4/4 and 6/8."""
    import librosa
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    hint = _num(bpm_hint)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP, start_bpm=hint or 120.0)
    req = parse_meter(requested)
    if len(beats) < 10:
        return {"estimated": None, "requested": req, "confidence": 0.0, "uncertain": True, "reason": "too few beats"}
    n = len(onset)
    # accent per beat: onset strength in a +-2 frame window
    acc = np.array([onset[max(0, b - 2):min(n, b + 3)].max() for b in beats], dtype=float)
    acc = (acc - acc.mean()) / (acc.std() + 1e-9)

    def contrast(period: int) -> float:
        best = -9.0
        for ph in range(period):
            on = acc[ph::period]
            off = np.delete(acc, np.arange(ph, len(acc), period))
            if len(on) < 3 or len(off) < 3:
                continue
            best = max(best, float(on.mean() - off.mean()))
        return best

    cands = {2: contrast(2), 3: contrast(3), 4: contrast(4)}
    raw_c = dict(cands)
    # a period is only a bar when it beats its divisor: 4 contains 2
    cands[4] -= 0.35 * max(cands[2], 0.0)
    cands[2] -= 0.35  # 2 beats a bar is rare in the music this app makes: it must clearly beat 3 and 4
    order = sorted(cands.items(), key=lambda kv: -kv[1])
    best_p, best_s = order[0]
    second = order[1][1]
    # subdivision: energy of the onset envelope at 1/3, 2/3 vs 1/2 of each beat interval
    trip, duple = [], []
    for a, b in zip(beats[:-1], beats[1:]):
        d = b - a
        if d < 6:
            continue
        def at(f):
            c = int(round(a + f * d))
            return float(onset[max(0, c - 1):min(n, c + 2)].max())
        trip.append((at(1 / 3) + at(2 / 3)) / 2)
        duple.append(at(0.5))
    triple = bool(trip) and float(np.mean(trip)) > 1.15 * float(np.mean(duple))
    if triple:
        meter = {2: "6/8", 3: "9/8", 4: "12/8"}.get(best_p, "6/8")
    else:
        meter = {2: "2/4", 3: "3/4", 4: "4/4"}[best_p]
    conf = float(max(0.0, min(1.0, 0.5 * (best_s - second) + 0.25 * best_s)))
    # honest uncertainty (measured on 14 real ACE takes: wrong meters were often reported with confidence 0.5-0.9). A bar of
    # 2 and a bar of 4 beats are not separable from accents alone, and 2/4 is the usual mis-read of 4/4: flag both.
    raw2, raw4 = raw_c[2], raw_c[4]
    reasons = []
    if conf < 0.4:
        reasons.append("low accent contrast")
    if meter in ("2/4", "4/4", "12/8", "6/8") and raw2 >= 0.5 and raw4 >= 0.5:
        reasons.append("2-beat and 4-beat accent periods both strong")
    if meter == "2/4":
        reasons.append("2/4 is commonly a mis-read of 4/4")
    out = {"estimated": meter, "requested": req, "confidence": round(conf, 2), "uncertain": bool(reasons),
           "uncertain_reasons": reasons,
           "accent_period_beats": best_p, "triple_subdivision": triple,
           "beat_bpm": round(float(np.atleast_1d(tempo)[0]), 1),
           "contrast": {str(k): round(v, 2) for k, v in cands.items()}}
    if req:
        out["agrees"] = meter == req
    return out


_TAG = re.compile(r"^\s*\[\s*([A-Za-z][A-Za-z ]*?)\s*\d*\s*(?:[:\-].*)?\]\s*$")


def requested_sections(lyrics: Any) -> list[str]:
    """Section tags in order ([Verse 1], [Chorus], ...) as lowercase bare names."""
    if not isinstance(lyrics, str):
        return []
    out = []
    for line in lyrics.splitlines():
        m = _TAG.match(line)
        if m:
            out.append(m.group(1).strip().lower())
    return out


def structure_report(y: np.ndarray, lyrics: Any) -> dict:
    """Requested section tags against coarse novelty boundaries. The audio can only say how many sections it has and
    where they change; whether a section is *audibly* a chorus needs a listener, so this reports the count match."""
    from .style import analysis as sa
    tags = requested_sections(lyrics)
    if not tags:
        return {"requested_sections": [], "status": "no section tags requested"}
    dur = len(y) / SR
    st = sa._structure(y, SR, dur)  # noqa: SLF001 - the coarse detector lives with the style analysis
    found = int(st["sections"])
    want = len(tags)
    # consecutive repeats of one tag are one section to the detector
    merged = [t for i, t in enumerate(tags) if i == 0 or t != tags[i - 1]]
    expected = len(merged)
    # the detector merges short sections: judge a miss only when fewer than half the expected boundaries appear
    missed = max(0, expected - found)
    return {"requested_sections": tags, "expected_sections": expected, "detected_sections": found,
            "boundaries_sec": st["boundaries_sec"], "section_energy": st["section_energy"],
            "duration_s": round(dur, 1), "missed_sections": missed,
            "status": "matched" if missed == 0 else ("partial" if found >= max(2, expected // 2) else "missed"),
            "note": "Count of timbre changes only; whether a section sounds like a verse or chorus needs a listener."}


def analyse_take(path: str, request: dict, lyrics: Any = None) -> dict:
    """Never raises: returns {"status": "unavailable", ...} when the audio cannot be analysed."""
    try:
        y = _load(path)
        if y is None or len(y) < SR:
            return {"status": "unavailable", "reason": "audio shorter than one second"}
        bpm_req = request.get("bpm")
        out = {"status": "ok", "analysed_seconds": round(len(y) / SR, 1), "tempo": tempo_report(y, bpm_req)}
        out["key"] = key_report(y, request.get("key_scale") or request.get("keyscale"))
        out["meter"] = meter_report(y, bpm_req, request.get("time_signature") or request.get("timesignature"))
        out["structure"] = structure_report(y, lyrics if lyrics is not None else request.get("lyrics"))
        return out
    except Exception as exc:  # noqa: BLE001 - an analysis failure must never fail a generation
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:200]}
