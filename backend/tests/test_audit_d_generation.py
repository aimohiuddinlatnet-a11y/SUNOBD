"""Generation audit D fixes (qa/audit/D_defects.md): D-003 task support, D-004 describe language, D-005 extract
correlation, D-006 LoRA status/unload, D-007 GPU selection, D-009 ffmpeg, M4A upload.

Plain Python (`python tests/test_audit_d_generation.py` from backend/) or pytest. Nothing real is touched: the data
folder is a temp folder, the engine calls are fakes, and no GPU or model is used. The ffmpeg checks use the ffmpeg
on PATH / FFMPEG_BIN_DIR and are skipped when there is none.
"""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="remiqora-auditd-test-"))
os.environ["REMIQORA_DATA_DIR"] = str(_TMP / "data")
os.environ["REMIQORA_LOG_DIR"] = str(_TMP / "logs")
os.environ["ACE_STEP_OFFLOAD_DIT"] = "false"
for _k in ("ACE_STEP_DEVICE", "YUE2_DEVICE", "STABLE_AUDIO_DEVICE", "ACE_MUSIC_DEVICE"):
    os.environ.pop(_k, None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from app import ace_checks, audiocheck, db, gen_queue, gpu_select  # noqa: E402
from app.api import routes_jobs, routes_tracks  # noqa: E402
from app.api import routes_yue2_upload  # noqa: E402
from app.l23.errors import ErrorCode, L23Error  # noqa: E402


def _ffmpeg() -> str | None:
    return routes_yue2_upload.get_ffmpeg_bin()


def _tone(freq: float, seconds: float = 3.0, rate: int = 44100) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.4 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _wav_bytes(samples: np.ndarray, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _raises_code(fn, code: ErrorCode) -> L23Error:
    try:
        fn()
    except L23Error as exc:
        assert exc.code == code, (exc.code, exc.message)
        return exc
    raise AssertionError(f"expected {code.value}, nothing was raised")


# ---- D-003: a DiT only runs the task types it was trained for
def test_d003_turbo_refuses_edit_tasks_and_names_supporting_models():
    exc = _raises_code(lambda: ace_checks.require_task("lego", "acestep-v15-turbo"), ErrorCode.MODEL_TASK_UNSUPPORTED)
    assert "acestep-v15-xl-sft" in exc.message and "acestep-v15-turbo" in exc.message, exc.message
    for task in ("extract", "complete"):
        _raises_code(lambda t=task: ace_checks.require_task(t, "acestep-v15-turbo"), ErrorCode.MODEL_TASK_UNSUPPORTED)
    ace_checks.require_task("cover", "acestep-v15-turbo")
    ace_checks.require_task("text2music", "acestep-v15-turbo")
    ace_checks.require_task("lego", "acestep-v15-xl-sft")
    for task in ("extract", "lego", "complete"):  # base DiT: ran on the 5090 (audit batch V U15)
        ace_checks.require_task(task, "acestep-v15-base")
    assert "acestep-v15-base" in ace_checks.models_for_task("lego")
    ace_checks.require_task("lego", "acestep-v15-some-unknown-model")  # not in the table: not judged here


def test_d003_submit_refuses_turbo_lego_with_typed_error():
    spec = {"engine": "ace_step", "batch": [{"request": {"task_type": "lego", "model": "acestep-v15-turbo",
                                                         "track_name": "vocals"},
                                             "save": {"title": "x"}, "takes": 1}]}
    import json as _json
    _raises_code(lambda: routes_jobs._parse_spec(_json.dumps(spec)), ErrorCode.MODEL_TASK_UNSUPPORTED)
    spec["batch"][0]["request"]["model"] = "acestep-v15-xl-sft"
    engine, entries = routes_jobs._parse_spec(_json.dumps(spec))
    assert engine == "ace_step" and entries[0]["request"]["task_type"] == "lego"


# ---- D-004: describe mode language
def test_d004_language_check_flags_cjk_lyrics_for_english():
    cjk = "穿过巷子听风在歌唱\n雨落在窗台上的光\n我们走回家的路上"
    check = ace_checks.language_check(cjk, "en")
    assert check["checked"] and check["match"] is False and check["dominant_script"] == "CJK", check
    warnings = ace_checks.take_warnings(check)
    assert warnings and warnings[0].startswith("vocal_language_mismatch"), warnings


def test_d004_english_lyrics_match_and_short_text_is_not_judged():
    en = "walking home in the rain\nthe street lights hum a quiet tune"
    check = ace_checks.language_check(en, "en")
    assert check["match"] is True and ace_checks.take_warnings(check) == []
    assert ace_checks.language_check("", "en") is None
    assert ace_checks.language_check("la la", "en")["checked"] is False
    assert ace_checks.language_check(en, None) is None and ace_checks.language_check(en, "auto") is None


def test_d004_describe_request_carries_the_language_into_the_query():
    req = {"sample_mode": True, "sample_query": "a gentle song about walking home", "vocal_language": "en"}
    out = ace_checks.describe_language_hint(req)
    assert "English" in out["sample_query"] and out["sample_query"].startswith("a gentle song"), out
    assert req["sample_query"] == "a gentle song about walking home", "the caller's request is not changed"
    again = ace_checks.describe_language_hint(out)
    assert again["sample_query"] == out["sample_query"], "no second hint"


# ---- D-005: extract that returns the mix
def test_d005_extract_correlation_flags_the_mix_and_passes_an_isolated_part():
    if _ffmpeg() is None:
        print("  skipped (no ffmpeg)")
        return
    mix = _tone(220.0) + _tone(330.0)
    mix_wav = _wav_bytes(mix)
    same = audiocheck.input_correlation(mix_wav, "wav", _wav_bytes(mix), "wav")
    assert same is not None and same >= audiocheck.extract_threshold(), same
    other = audiocheck.input_correlation(mix_wav, "wav", _wav_bytes(_tone(550.0)), "wav")
    assert other is not None and other < audiocheck.extract_threshold(), other


def test_d005_threshold_is_measured_default_and_bounded_env(monkeypatch):
    monkeypatch.delenv(audiocheck.EXTRACT_CORR_ENV, raising=False)
    assert audiocheck.extract_threshold() == audiocheck.EXTRACT_CORR_DEFAULT == 0.93
    assert audiocheck.extract_calibration() == "measured_proxy_demucs"
    # measured: highest genuine Demucs stem 0.880, lowest copy of the mix 0.9895 (d005_threshold/d005_measurements.json)
    assert 0.880 < audiocheck.extract_threshold() < 0.9895
    monkeypatch.setenv(audiocheck.EXTRACT_CORR_ENV, "0.2")
    assert audiocheck.extract_threshold() == audiocheck.EXTRACT_CORR_MIN
    monkeypatch.setenv(audiocheck.EXTRACT_CORR_ENV, "5")
    assert audiocheck.extract_threshold() == audiocheck.EXTRACT_CORR_MAX
    monkeypatch.setenv(audiocheck.EXTRACT_CORR_ENV, "0.9")
    assert audiocheck.extract_threshold() == 0.9 and audiocheck.extract_calibration() == "configured"
    monkeypatch.setenv(audiocheck.EXTRACT_CORR_ENV, "nope")
    assert audiocheck.extract_threshold() == audiocheck.EXTRACT_CORR_DEFAULT


def test_d005_correlation_tolerates_codec_delay_and_a_dominant_part():
    """A copy of the mix shifted by 23 ms (an mp3 without a delay header) must still read as the mix, and a part that
    holds most of the mix's energy (a genuine drums stem measured 0.88) must not."""
    import numpy as np
    if _ffmpeg() is None:
        print("  skipped (no ffmpeg)")
        return
    rng = np.random.default_rng(3)
    n = 22050 * 3
    t = np.arange(n) / 22050.0
    part = np.sin(2 * np.pi * 180 * t) * (rng.random(n) > 0.5) + 0.3 * rng.standard_normal(n)
    rest = 0.5 * np.sin(2 * np.pi * 523 * t) + 0.2 * rng.standard_normal(n)
    mix = part + rest
    to = lambda x: _wav_bytes(np.clip(x / (abs(x).max() * 1.1), -1, 1), 22050)  # noqa: E731
    shifted = np.concatenate([np.zeros(508), mix[:-508]])
    assert audiocheck.input_correlation(to(mix), "wav", to(shifted), "wav") >= audiocheck.extract_threshold()
    assert audiocheck.input_correlation(to(mix), "wav", to(part), "wav") < audiocheck.extract_threshold()


def test_d005_extract_check_without_a_decoder_is_unverified_not_a_pass():
    orig = routes_yue2_upload.get_ffmpeg_bin
    routes_yue2_upload.get_ffmpeg_bin = lambda: None
    try:
        assert audiocheck.input_correlation(b"RIFF", "wav", b"RIFF", "wav") is None
    finally:
        routes_yue2_upload.get_ffmpeg_bin = orig


# ---- D-006: LoRA status / unload when the engine cannot say
class _FakeEngine:
    def __init__(self, status_ok: bool, unload_ok: bool, loaded: bool = False):
        self.status_ok, self.unload_ok, self.loaded = status_ok, unload_ok, loaded
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, method: str, url: str, **kwargs):
        self.calls.append((method, url.rsplit("/", 1)[-1] if "/v1/lora/" in url else url))
        if url.endswith("/v1/lora/status"):
            if not self.status_ok:
                raise httpx.HTTPError("500 from status")
            return httpx.Response(200, json={"data": {"lora_loaded": self.loaded, "scales": {"gigi": 1.0} if self.loaded else {}}, "code": 200})
        if url.endswith("/v1/lora/unload"):
            if not self.unload_ok:
                raise httpx.HTTPError("500 from unload")
            return httpx.Response(200, json={"data": {}, "code": 200})
        return httpx.Response(200, json={"data": {}, "code": 200})


def _with_engine(fake: _FakeEngine, coro):
    orig = gen_queue._call
    gen_queue._call = fake
    try:
        return asyncio.run(coro)
    finally:
        gen_queue._call = orig


def test_d006_unreadable_lora_status_without_a_lora_job_is_not_an_error_and_sends_no_unload():
    fake = _FakeEngine(status_ok=False, unload_ok=False)
    q = gen_queue.GenQueue()
    _with_engine(fake, q._apply_ace_lora("http://ace.test", None))
    assert not any(c[1] == "unload" for c in fake.calls), fake.calls


def test_d006_a_lora_that_cannot_be_unloaded_is_a_typed_error():
    fake = _FakeEngine(status_ok=True, unload_ok=False, loaded=True)
    q = gen_queue.GenQueue()
    try:
        _with_engine(fake, q._apply_ace_lora("http://ace.test", None))
    except gen_queue.JobError as exc:
        assert str(exc).startswith("LORA_UNAVAILABLE:"), str(exc)
    else:
        raise AssertionError("a LoRA that stays on must not be reported as removed")


# ---- D-007: GPU selection validated against nvidia-smi
GPUS = [("0", "GPU-11111111-2222-3333-4444-555555555555")]


def test_d007_device_must_be_listed_by_nvidia_smi():
    assert gpu_select.device_error("", GPUS) is None
    assert gpu_select.device_error("0", GPUS) is None
    assert gpu_select.device_error(GPUS[0][1], GPUS) is None
    assert gpu_select.device_error(GPUS[0][1].lower(), GPUS) is None
    bogus = "GPU-00000000-0000-0000-0000-000000000000"
    assert gpu_select.device_error(bogus, GPUS) and "not one of the GPUs" in gpu_select.device_error(bogus, GPUS)
    assert gpu_select.device_error("7", GPUS) and "index 7" in gpu_select.device_error("7", GPUS)
    assert gpu_select.device_error("cuda:0", GPUS) is not None
    orig = gpu_select.list_gpus
    gpu_select.list_gpus = lambda: None  # nvidia-smi missing: cannot be checked, so not accepted
    try:
        assert gpu_select.device_error("0") is not None
    finally:
        gpu_select.list_gpus = orig


def test_d007_require_device_raises_typed_error_for_a_bogus_uuid():
    orig = gpu_select.list_gpus
    gpu_select.list_gpus = lambda: GPUS
    try:
        _raises_code(lambda: gpu_select.require_device("ace_step", "GPU-00000000-0000-0000-0000-000000000000"),
                     ErrorCode.GPU_DEVICE_INVALID)
        gpu_select.require_device("ace_step", GPUS[0][1])
    finally:
        gpu_select.list_gpus = orig


# ---- D-009: missing ffmpeg is named, before the engine is touched
def test_d009_missing_ffmpeg_is_a_typed_refusal_before_the_engine_starts():
    orig = routes_yue2_upload.get_ffmpeg_bin
    routes_yue2_upload.get_ffmpeg_bin = lambda: None
    q = gen_queue.GenQueue()
    try:
        asyncio.run(q._run_ace(None, None, {"audio_format": "mp3", "prompt": "x"}, {}))
    except gen_queue.JobError as exc:
        assert str(exc).startswith("FFMPEG_MISSING:") and "FFMPEG_BIN_DIR" in str(exc), str(exc)
    else:
        raise AssertionError("no error without ffmpeg")
    finally:
        routes_yue2_upload.get_ffmpeg_bin = orig


# ---- M4A upload
def test_m4a_is_an_upload_format_and_is_decode_checked():
    assert "m4a" in routes_tracks.UPLOAD_AUDIO_EXT
    assert "m4a" not in routes_tracks.ALLOWED_AUDIO_EXT  # the library store is unchanged
    bad = Path(_TMP) / "bad.m4a"
    bad.write_bytes(os.urandom(4096))
    try:
        audiocheck.validate_file(bad, "m4a")
    except audiocheck.AudioInvalid:
        pass
    else:
        raise AssertionError("random bytes named .m4a were accepted")
    if _ffmpeg() is None:
        print("  m4a valid-file case skipped (no ffmpeg)")
        return
    good = Path(_TMP) / "good.m4a"
    import subprocess
    r = subprocess.run([_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                        "-c:a", "aac", str(good)], capture_output=True)
    if r.returncode != 0:
        print("  m4a valid-file case skipped (ffmpeg has no AAC encoder)")
        return
    facts = audiocheck.validate_file(good, "m4a")
    assert facts["decoder"] == "ffmpeg" and len(facts["sha256"]) == 64


def _cleanup():
    if db._db is not None:
        db._db.close()
        db._db = None
    shutil.rmtree(_TMP, ignore_errors=True)


if __name__ == "__main__":
    try:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print("PASS", name)
    finally:
        _cleanup()
    print("test_audit_d_generation: all checks passed")
