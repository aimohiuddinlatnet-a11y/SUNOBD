"""VLM worker subprocess entrypoint. Reads one JSON request from stdin, writes one JSON result to stdout, exits.

Request: {"model_dir": str, "scenes": [{"scene_id": str, "images": [path,...]}], "max_new_tokens": int}
--stub : deterministic fake output, NEVER imports torch/transformers, result carries "stub": true.
--stub-sleep S : (stub only) sleep S seconds first; used by tests to exercise timeout/cancel.
Real mode loads Qwen3-VL from a LOCAL directory only (local_files_only, no remote code), bf16, no_grad.
Scene text is never used as a path or command; this worker only reads the image paths given by the host.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

PROMPT = (
    "You are labelling a film scene for a music composer. Look at the frames and answer with ONE JSON object "
    'only, keys: "summary" (max 200 chars, plain description), "mood" (list from: calm, tense, dark, warm, '
    'joyful, sad, mysterious, epic, romantic, eerie, energetic, melancholic, hopeful, aggressive), '
    '"energy" (0..1), "tension" (0..1), "shot_type" (one of: wide, medium, close_up, extreme_close_up, aerial, '
    'establishing, over_shoulder, tracking, static, other), "has_people" (true/false).'
)


def _stub(req: dict, sleep: float) -> dict:
    if sleep > 0:
        time.sleep(sleep)
    out = []
    moods = ["calm", "tense", "warm", "dark"]
    for i, sc in enumerate(req.get("scenes", [])):
        out.append({"scene_id": str(sc.get("scene_id", i)),
                    "output": {"scene_id": str(sc.get("scene_id", i)), "summary": "stub scene description",
                               "mood": [moods[i % 4]], "energy": round(0.2 + 0.1 * (i % 5), 2),
                               "tension": round(0.1 + 0.1 * (i % 7), 2), "shot_type": "medium",
                               "has_people": bool(i % 2)}})
    return {"stub": True, "model": "stub", "results": out, "vram_peak_mb": 0}


def _real(req: dict) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_dir = req["model_dir"]
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        device_map="cuda")
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model.eval()
    load_s = time.time() - t0
    out = []
    for sc in req.get("scenes", []):
        imgs = [Image.open(p).convert("RGB") for p in sc.get("images", [])]
        content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": PROMPT}]
        inputs = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                          add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=int(req.get("max_new_tokens", 200)), do_sample=False)
        text = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        out.append({"scene_id": str(sc.get("scene_id")), "output": text})
        for im in imgs:
            im.close()
    return {"stub": False, "model": "qwen3-vl", "results": out, "load_s": round(load_s, 2),
            "vram_peak_mb": int(torch.cuda.max_memory_allocated() / 1048576)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--stub-sleep", type=float, default=0.0)
    a = ap.parse_args(argv)
    req = json.loads(sys.stdin.read() or "{}")
    res = _stub(req, a.stub_sleep) if a.stub else _real(req)
    sys.stdout.write(json.dumps(res))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
