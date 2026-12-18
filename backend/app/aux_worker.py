"""Subprocess worker for the auxiliary speech models (Whisper base ASR, wav2vec2 CTC forced aligner).

Run only by app/aux_models.py with the ACE-Step venv python (torch + transformers + torchaudio) and offline env vars:
    python -I aux_worker.py <request.json>   ->   prints one JSON object on the last stdout line.
Models load strictly from the hash-verified pack folders passed in the request (local_files_only, safetensors only).
"""
from __future__ import annotations

import json
import math
import re
import sys
import time


def _load_audio(path: str, sr: int = 16000):
    import soundfile as sf
    import torch
    import torchaudio

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if rate != sr:
        wav = torchaudio.functional.resample(wav, rate, sr)
    return wav, sr


def _device(want: str) -> str:
    import torch

    if want == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def transcribe(req: dict) -> dict:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    # No transformers `pipeline` here: its audio utils import torchcodec (not installed with FFmpeg DLLs). 30 s windows by hand.
    dev = _device(req.get("device", "auto"))
    wav, sr = _load_audio(req["audio"])
    d = req["model_dir"]
    proc = WhisperProcessor.from_pretrained(d, local_files_only=True)
    tok = proc.tokenizer
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(d, local_files_only=True, use_safetensors=True, torch_dtype=dtype).to(dev).eval()
    gen = {"task": "transcribe", "return_token_timestamps": True, "return_dict_in_generate": True}
    if req.get("language"):
        gen["language"] = req["language"]
    special = set(tok.all_special_ids)
    t0 = time.time()
    words: list[dict] = []
    win = 30 * sr
    for off in range(0, len(wav), win):
        chunk = wav[off:off + win].numpy()
        if len(chunk) < sr // 2:
            break
        feats = proc.feature_extractor(chunk, sampling_rate=sr, return_tensors="pt").input_features.to(dev, dtype)
        with torch.inference_mode():
            out = model.generate(feats, **gen)
        get = (lambda k: out[k]) if isinstance(out, dict) else (lambda k: getattr(out, k))
        seq = get("sequences")[0].tolist()
        ts = get("token_timestamps")[0].tolist()
        if len(ts) < len(seq):  # timestamps cover the generated tokens only (the prompt/decoder-start prefix is not timed)
            ts = [0.0] * (len(seq) - len(ts)) + ts
        base = off / sr
        cur: list[int] = []
        cur_s = cur_e = 0.0
        for i, t in enumerate(seq):
            if t in special:
                continue
            start = ts[i] if i < len(ts) else cur_e
            end = ts[i + 1] if i + 1 < len(ts) else start
            piece = tok.decode([t])
            if cur and piece.startswith(" "):
                words.append({"text": tok.decode(cur).strip(), "start": round(base + cur_s, 3), "end": round(base + cur_e, 3)})
                cur = []
            if not cur:
                cur_s = start
            cur.append(t)
            cur_e = end
        if cur:
            words.append({"text": tok.decode(cur).strip(), "start": round(base + cur_s, 3), "end": round(base + cur_e, 3)})
    words = [w for w in words if w["text"]]
    out = {"text": " ".join(w["text"] for w in words)}
    uniq = {re.sub(r"\W", "", w["text"].lower()) for w in words}
    degenerate = len(words) >= 8 and len(uniq) / len(words) < 0.3  # a repetition loop (Whisper hallucination), not a transcript
    return {"text": out["text"].strip(), "words": words, "degenerate": degenerate, "device": dev, "seconds": round(time.time() - t0, 2),
            "language": req.get("language") or "auto", "audio_seconds": round(len(wav) / sr, 3),
            "cuda_arch": list(torch.cuda.get_device_capability(0)) if dev == "cuda" else None,
            "torch": torch.__version__}


_NON = re.compile(r"[^A-Z' ]")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", _NON.sub(" ", text.upper().replace("’", "'"))).strip()


def align(req: dict) -> dict:
    import torch
    import torchaudio.functional as AF
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    dev = _device(req.get("device", "auto"))
    wav, sr = _load_audio(req["audio"])
    d = req["model_dir"]
    proc = Wav2Vec2Processor.from_pretrained(d, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(d, local_files_only=True, use_safetensors=True).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = vocab["<pad>"]
    delim = vocab["|"]
    inp = proc(wav.numpy(), sampling_rate=sr, return_tensors="pt").input_values.to(dev)
    t0 = time.time()
    with torch.inference_mode():
        logits = model(inp).logits
    emission = torch.log_softmax(logits.float(), dim=-1).cpu()
    n_frames = emission.shape[1]
    stride = len(wav) / sr / n_frames  # seconds per CTC frame (20 ms)

    lines = [ln for ln in req["lyrics"]]  # list[str]
    ids: list[int] = []
    owner: list[int] = []  # token index -> line index (-1 for word delimiters)
    skipped: list[int] = []
    for li, raw in enumerate(lines):
        norm = _norm(raw)
        chars = [c for c in norm if (c == " " and True) or (c in vocab)]
        if not any(c != " " for c in chars):
            skipped.append(li)
            continue
        if ids:
            ids.append(delim)
            owner.append(-1)
        for c in chars:
            ids.append(delim if c == " " else vocab[c])
            owner.append(li)
    if not ids:
        return {"lines": [{"i": i, "t": None, "end": None, "confidence": None, "aligned": False,
                           "reason": "no letters this English aligner can place"} for i in range(len(lines))],
                "device": dev, "frames": n_frames, "stride_s": stride}
    if len(ids) > n_frames:
        raise RuntimeError(f"more lyric characters ({len(ids)}) than audio frames ({n_frames}): lyrics do not fit this audio")
    targets = torch.tensor([ids], dtype=torch.int32)
    ali, scores = AF.forced_align(emission, targets, blank=blank)
    ali, scores = ali[0], scores[0].exp()
    # collapse into per-target-token spans (CTC: repeats + blanks)
    spans: list[tuple[int, int, float]] = []
    prev = blank
    for f in range(n_frames):
        a = int(ali[f])
        if a != blank and a != prev:
            spans.append([f, f + 1, float(scores[f])])  # type: ignore[arg-type]
        elif a != blank and spans:
            spans[-1][1] = f + 1
            spans[-1][2] = max(spans[-1][2], float(scores[f]))
        prev = a
    # repeated identical letters ("LL") share a CTC path only with a blank between: spans may be fewer than targets
    ok = len(spans) == len(ids)
    res = []
    for li, raw in enumerate(lines):
        if li in skipped:
            res.append({"i": li, "t": None, "end": None, "confidence": None, "aligned": False,
                        "reason": "no letters this English aligner can place (non-Latin or empty line)"})
            continue
        idx = [k for k, o in enumerate(owner) if o == li]
        if not ok or not idx:
            res.append({"i": li, "t": None, "end": None, "confidence": None, "aligned": False, "reason": "alignment path inconsistent"})
            continue
        letters = [k for k in idx if ids[k] != delim]
        s = spans[letters[0]][0] * stride
        e = spans[letters[-1]][1] * stride
        conf = sum(spans[k][2] for k in letters) / len(letters)
        res.append({"i": li, "t": round(s, 3), "end": round(e, 3), "confidence": round(conf, 4), "aligned": True})
    return {"lines": res, "device": dev, "frames": n_frames, "stride_s": round(stride, 4), "seconds": round(time.time() - t0, 2),
            "audio_seconds": round(len(wav) / sr, 3), "torch": torch.__version__,
            "cuda_arch": list(torch.cuda.get_device_capability(0)) if dev == "cuda" else None,
            "path_consistent": ok, "mean_log_prob": round(float(emission.max(-1).values.mean()), 4)}


def main() -> None:
    req = json.loads(open(sys.argv[1], encoding="utf-8").read())
    fn = {"transcribe": transcribe, "align": align}[req["task"]]
    try:
        out = {"ok": True, **fn(req)}
    except Exception as exc:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write("\n" + json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
