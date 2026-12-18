"""U9: preview (24 kHz) vs final export (48 kHz) drift on the same project (FIXTURE stub takes, NOT AI evidence).

Measures duration delta, global lag (envelope cross-correlation) and envelope correlation. Writes evidence JSON.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.video_score import jobs  # noqa: E402
from .test_wp08_api import B, done, env, flow  # noqa: E402,F401

EVID = Path(__file__).resolve().parents[4] / "qa" / "evidence" / "5090" / "audit" / "batchU_vid"


def _env(y: np.ndarray, sr: int, hop_s=0.005):
    m = np.abs(y if y.ndim == 1 else y.mean(axis=1))
    h = int(sr * hop_s)
    n = len(m) // h
    return np.sqrt((m[: n * h].reshape(n, h) ** 2).mean(axis=1)), hop_s


def test_preview_vs_export_drift(env, flow):
    c = env.client
    d = c.post(f"{B}/projects/{flow.project_id}/cuesheet/draft", json={"prompt": "u9 drift", "use_llm": False})
    assert d.status_code == 200, d.text
    r = c.post(f"{B}/projects/{flow.project_id}/generate", json={"scope": "all", "variants": 1})
    assert r.status_code == 202, r.text
    done(c, r.json()["job_ids"][0])
    rr = c.post(f"{B}/projects/{flow.project_id}/render", json={"preview": True})
    done(c, rr.json()["job_id"])
    pv = c.get(f"{B}/projects/{flow.project_id}/preview")
    assert pv.status_code == 200
    ex = c.post(f"{B}/projects/{flow.project_id}/export", json={"formats": ["wav"]})
    assert ex.status_code == 202, ex.text
    je = done(c, ex.json()["job_id"], 300)
    wav = next(a for a in je["result"]["artifacts"] if a["kind"] == "audio.wav")
    fin = c.get(f"{B}/exports/{wav['artifact_id']}/download")
    ya, sra = sf.read(io.BytesIO(pv.content), dtype="float64", always_2d=True)
    yb, srb = sf.read(io.BytesIO(fin.content), dtype="float64", always_2d=True)
    da, db = len(ya) / sra, len(yb) / srb
    ea, hop = _env(ya, sra)
    eb, _ = _env(yb, srb)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n], eb[:n]
    xc = signal.correlate(eb - eb.mean(), ea - ea.mean(), mode="full")
    lags = signal.correlation_lags(n, n)
    lag_ms = float(lags[int(np.argmax(xc))] * hop * 1000)
    corr = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else 1.0
    # band-limited, coarser (20 ms) comparison: the 24 kHz preview cannot contain >12 kHz content by construction
    sos = signal.butter(8, 10000, "low", fs=srb, output="sos")
    yb_lp = signal.sosfiltfilt(sos, yb, axis=0)
    ya_up = signal.resample_poly(ya, srb // sra, 1, axis=0) if srb % sra == 0 else ya
    n2 = min(len(ya_up), len(yb_lp))
    ea2, _ = _env(ya_up[:n2], srb, 0.02)
    eb2, _ = _env(yb_lp[:n2], srb, 0.02)
    corr20 = float(np.corrcoef(ea2, eb2)[0, 1]) if ea2.std() > 0 and eb2.std() > 0 else 1.0
    rms_ratio_db = float(20 * np.log10((np.sqrt((yb_lp[:n2] ** 2).mean()) + 1e-12) / (np.sqrt((ya_up[:n2] ** 2).mean()) + 1e-12)))
    out = {"envelope_corr_20ms_10k_lowpass": corr20, "rms_ratio_export_vs_preview_db": rms_ratio_db, "label": "FIXTURE stub takes, not AI; measures render-path consistency only",
           "preview_sr": sra, "export_sr": srb, "preview_duration_s": da, "export_duration_s": db,
           "duration_delta_ms": (db - da) * 1000, "envelope_lag_ms": lag_ms, "envelope_corr": corr}
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "preview_drift.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert abs(out["duration_delta_ms"]) <= 40.0
    assert abs(lag_ms) <= 10.0
    assert corr20 >= 0.9 and abs(rms_ratio_db) <= 1.0
