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


ANCHOR_CONF = 0.2  # a leading line placed with at least this model confidence is kept where the global path put it
_NON = re.compile(r"[^A-Z' ]")
# Bengali (Unicode block U+0980-U+09FF) minus the danda/double danda, which the CTC vocabulary treats as punctuation: letters, vowel
# signs, virama and digits are kept (NFC), every other character becomes a word break.
_NON_BN = re.compile(r"[^\u0981-\u09FF ]|[\u0964\u0965]")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", _NON.sub(" ", text.upper().replace("’", "'"))).strip()


def _norm_bn(text: str) -> str:
    import unicodedata

    return re.sub(r"\s+", " ", _NON_BN.sub(" ", unicodedata.normalize("NFC", text))).strip()


def activity_segments(x, sr: int, frame_s: float = 0.05, rel: float = 0.1, gap: float = 0.5, min_len: float = 0.3) -> list[tuple[float, float]]:
    """Where the (vocal) signal is active: RMS in 50 ms frames over 10 % of the loudest frame, gaps under 0.5 s merged,
    stretches under 0.3 s dropped. `x` is a mono float array (numpy). Pure numpy; used to anchor lines to real singing."""
    import numpy as np

    n = max(1, int(sr * frame_s))
    k = len(x) // n
    if k == 0:
        return []
    rms = np.sqrt((np.asarray(x[:k * n], dtype=np.float64).reshape(k, n) ** 2).mean(axis=1))
    if rms.max() <= 1e-6:
        return []
    act = rms > rel * rms.max()
    segs: list[list[float]] = []
    i = 0
    while i < k:
        if act[i]:
            j = i
            while j + 1 < k and act[j + 1]:
                j += 1
            segs.append([i * frame_s, (j + 1) * frame_s])
            i = j + 1
        else:
            i += 1
    merged: list[list[float]] = []
    for s0, e0 in segs:
        if merged and s0 - merged[-1][1] < gap:
            merged[-1][1] = e0
        else:
            merged.append([s0, e0])
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= min_len]


def partition_lines(chars: list[int], seg_durs: list[float]) -> list[list[int]]:
    """Contiguous, in-order split of the lines over the segments so each segment's share of the lyric characters is as close
    as possible to its share of the active time (least squares; a segment may get no line, a line is never split)."""
    n, m = len(chars), len(seg_durs)
    if n == 0 or m == 0:
        return [[] for _ in range(m)]
    tc, td = float(sum(chars)) or 1.0, float(sum(seg_durs)) or 1.0
    pre = [0]
    for c in chars:
        pre.append(pre[-1] + c)
    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(m + 1)]
    cut = [[0] * (n + 1) for _ in range(m + 1)]
    best[0][0] = 0.0
    for k in range(1, m + 1):
        for j in range(n + 1):
            for i in range(j + 1):
                if best[k - 1][i] == inf:
                    continue
                v = best[k - 1][i] + ((pre[j] - pre[i]) / tc - seg_durs[k - 1] / td) ** 2
                if v < best[k][j]:
                    best[k][j], cut[k][j] = v, i
    out: list[list[int]] = [[] for _ in range(m)]
    j = n
    for k in range(m, 0, -1):
        i = cut[k][j]
        out[k - 1] = list(range(i, j))
        j = i
    return out


def gap_crossings(lines: dict, segs: list[tuple[float, float]], min_overlap: float = 0.5) -> int:
    """How many lines run across a silent stretch (between two active stretches) for `min_overlap` s or more: a sung line
    does not hold its words over a breath of that length, so this counts lines that are surely mis-placed."""
    gaps = [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]
    n = 0
    for v in lines.values():
        if any(min(v["end"], g1) - max(v["t"], g0) >= min_overlap for g0, g1 in gaps):
            n += 1
    return n


def align(req: dict) -> dict:
    import torch
    import torchaudio.functional as AF
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    dev = _device(req.get("device", "auto"))
    wav, sr = _load_audio(req["audio"])
    d = req["model_dir"]
    bn = req.get("script") == "bn"
    norm = _norm_bn if bn else _norm
    proc = Wav2Vec2Processor.from_pretrained(d, local_files_only=True)
    # The Bengali pack ships only a pickled pytorch_model.bin (sha256-pinned, loaded by transformers with torch's weights_only
    # unpickler); the English pack is safetensors.
    model = Wav2Vec2ForCTC.from_pretrained(d, local_files_only=True, use_safetensors=not bn).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = vocab["<pad>"] if "<pad>" in vocab else vocab["[PAD]"]
    delim = vocab["|"]
    what = "Bengali" if bn else "English"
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
        text_n = norm(raw)
        chars = [c for c in text_n if (c == " " and True) or (c in vocab)]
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
                           "reason": f"no letters this {what} aligner can place"} for i in range(len(lines))],
                "device": dev, "frames": n_frames, "stride_s": stride}
    if len(ids) > n_frames:
        raise RuntimeError(f"more lyric characters ({len(ids)}) than audio frames ({n_frames}): lyrics do not fit this audio")
    targets = torch.tensor([ids], dtype=torch.int32)
    ali, scores = AF.forced_align(emission, targets, blank=blank)
    ali, scores = ali[0], scores[0].exp()
    # collapse into per-target-token spans (CTC: repeats + blanks)
    def collapse(ali_row, score_row, n):
        out: list[list[float]] = []
        prev = blank
        for f in range(n):
            a = int(ali_row[f])
            if a != blank and a != prev:
                out.append([f, f + 1, float(score_row[f])])
            elif a != blank and out:
                out[-1][1] = f + 1
                out[-1][2] = max(out[-1][2], float(score_row[f]))
            prev = a
        return out

    def line_results(spans, tok_ids, tok_owner, base_frame=0):
        """Per-line start / end / confidence from the token spans; repeated identical letters share a CTC path only with a
        blank between, so fewer spans than targets means the path is inconsistent."""
        if len(spans) != len(tok_ids):
            return {}
        got: dict[int, dict] = {}
        for li in sorted({o for o in tok_owner if o >= 0}):
            letters = [k for k, o in enumerate(tok_owner) if o == li and tok_ids[k] != delim]
            if not letters:
                continue
            conf = sum(spans[k][2] for k in letters) / len(letters)
            got[li] = {"t": round((spans[letters[0]][0] + base_frame) * stride, 3), "end": round((spans[letters[-1]][1] + base_frame) * stride, 3),
                       "confidence": round(conf, 4), "chars": len(letters)}
        return got

    spans = collapse(ali, scores, n_frames)
    ok = len(spans) == len(ids)
    glob = line_results(spans, ids, owner)

    # Second pass (segment anchored): the lines are spread over the stretches where the vocal is really active, in order,
    # in proportion to their characters; each stretch is aligned on its own slice of the emission. Sung vocals are far from the
    # speech this model was trained on, so one global path drifts; the stretches stop the drift. Taken only when the model's own
    # character-weighted confidence is higher than the global path's; both are reported.
    anchored: dict[int, dict] = {}
    segs = activity_segments(wav.numpy(), sr)
    live = [li for li in range(len(lines)) if li not in skipped]
    # The lines the model places with real confidence at the start are kept as they are (on the measured take, lines 1-2 sat
    # within 50 ms of the vocal onsets); only the lines after them are re-placed, over the stretches that are still ahead.
    keep = 0
    while keep < len(live) and live[keep] in glob and glob[live[keep]]["confidence"] >= ANCHOR_CONF:
        keep += 1
    rest = live[keep:]
    from_t = glob[live[keep - 1]]["end"] if keep else 0.0
    ahead = [(max(s0, from_t), e0) for s0, e0 in segs if e0 > from_t and e0 - max(s0, from_t) >= 0.3]
    if ok and ahead and rest:
        counts = [len([c for c in norm(lines[li]) if c != " " and c in vocab]) for li in rest]
        parts = partition_lines(counts, [e - s for s, e in ahead])
        margin = 0.2
        for (s0, e0), part in zip(ahead, parts):
            if not part:
                continue
            f0, f1 = max(0, int((s0 - margin) / stride)), min(n_frames, int((e0 + margin) / stride) + 1)
            sids: list[int] = []
            sown: list[int] = []
            for li in (rest[i] for i in part):
                if sids:
                    sids.append(delim)
                    sown.append(-1)
                for c in [c for c in norm(lines[li]) if c == " " or c in vocab]:
                    sids.append(delim if c == " " else vocab[c])
                    sown.append(li)
            if not sids or len(sids) > f1 - f0:
                continue
            try:
                a2, sc2 = AF.forced_align(emission[:, f0:f1], torch.tensor([sids], dtype=torch.int32), blank=blank)
            except Exception:  # noqa: BLE001 - this stretch keeps the global result
                continue
            anchored.update(line_results(collapse(a2[0], sc2[0].exp(), f1 - f0), sids, sown, base_frame=f0))
        if len(anchored) == len(rest):
            anchored = {**{li: glob[li] for li in live[:keep]}, **anchored}
        else:
            anchored = {}

    def mean_conf(d):
        w = sum(v["chars"] for v in d.values())
        return sum(v["confidence"] * v["chars"] for v in d.values()) / w if w else 0.0

    # Plausibility first (lines that run across a silent breath are surely wrong), then the model's own confidence.
    cross_g, cross_a = gap_crossings(glob, segs), gap_crossings(anchored, segs)
    use_anchored = bool(anchored) and len(anchored) == len(glob) and (cross_a < cross_g or (cross_a == cross_g and mean_conf(anchored) > mean_conf(glob)))
    chosen = anchored if use_anchored else glob
    res = []
    for li, raw in enumerate(lines):
        if li in skipped:
            res.append({"i": li, "t": None, "end": None, "confidence": None, "aligned": False,
                        "reason": f"no letters this {what} aligner can place (other script or empty line)"})
        elif li not in chosen:
            res.append({"i": li, "t": None, "end": None, "confidence": None, "aligned": False, "reason": "alignment path inconsistent"})
        else:
            r = chosen[li]
            res.append({"i": li, "t": r["t"], "end": r["end"], "confidence": r["confidence"], "aligned": True,
                        "t_global": glob.get(li, {}).get("t"), "confidence_global": glob.get(li, {}).get("confidence")})
    method = {"method": "segment_anchored" if use_anchored else "global", "segments": [list(x) for x in segs],
              "mean_confidence_global": round(mean_conf(glob), 4), "mean_confidence_anchored": round(mean_conf(anchored), 4) if anchored else None,
              "gap_crossings_global": cross_g, "gap_crossings_anchored": cross_a if anchored else None,
              "anchored_lines": [[i, anchored[i]["t"], anchored[i]["end"], anchored[i]["confidence"]] for i in sorted(anchored)]}
    return {"lines": res, "device": dev, "frames": n_frames, "stride_s": round(stride, 4), "seconds": round(time.time() - t0, 2),
            "audio_seconds": round(len(wav) / sr, 3), "torch": torch.__version__,
            "cuda_arch": list(torch.cuda.get_device_capability(0)) if dev == "cuda" else None,
            "path_consistent": ok, **method, "mean_log_prob": round(float(emission.max(-1).values.mean()), 4)}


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
