"""Fixed-argument launcher for the pinned RVC training scripts (runs in the isolated voice venv, started only by
voice_worker_rvc.py; never by user input).

What it does, and nothing else:
  * only these upstream scripts can be started (allow-list below); anything else exits 2;
  * runs inside the pinned checkout (cwd + sys.path), offline env, models/voice/rvc as the weight root;
  * replaces the GPL `parselmouth` (praat) module with a stub that raises when used. L23 uses RMVPE F0 only, so the
    `pm` F0 path is unavailable by design (docs/RVC_INSTALL_PLAN.md section 3);
  * points the upstream HuBERT loader at the converted, hash-pinned Transformers folder
    (scripts/convert_rvc_hubert.py) instead of assets/hubert_base.
Usage: python -I voice_rvc_launch.py <allowed script relpath> [args...]
"""
from __future__ import annotations

import os
import runpy
import sys
import types
from pathlib import Path

ALLOWED = {
    "train/preprocess.py", "train/dataset/extract_f0.py", "train/dataset/extract_hubert_feature.py",
    "train/train.py", "train/train_index.py",
}
SOURCE = Path(__file__).resolve().parents[1]
CHECKOUT = SOURCE / "external" / "voice-rvc"
MODELS = Path(os.environ.get("L23_VOICE_MODELS_DIR") or SOURCE.parent / "models" / "voice") / "rvc"


def install_stub() -> None:
    m = types.ModuleType("parselmouth")

    class Sound:
        def __init__(self, *a, **k):
            raise RuntimeError("praat-parselmouth (GPL-3.0) is not installed; the pm F0 method is disabled, use rmvpe")
    m.Sound = Sound
    sys.modules["parselmouth"] = m


def prepare_env() -> None:
    os.chdir(CHECKOUT)
    sys.path.insert(0, str(CHECKOUT))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["RVC_CUDA_GRAPH"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["rmvpe_root"] = str(MODELS)
    os.environ.setdefault("weight_root", str(CHECKOUT / "assets" / "weights"))
    os.environ.setdefault("index_root", str(CHECKOUT / "logs"))
    os.environ.setdefault("outside_index_root", str(CHECKOUT / "assets" / "indices"))
    install_stub()


def patch_hubert() -> None:
    import infer.hubert as h
    h.HUBERT_MODEL_PATH = (MODELS / "hubert_base_hf").resolve()
    import infer.rmvpe as r
    orig = r.RMVPE.__init__

    def init(self, model_path, *a, **k):  # upstream hard-codes assets/rmvpe/rmvpe.pt in a few scripts
        if str(model_path).replace("\\", "/") == "assets/rmvpe/rmvpe.pt":
            model_path = str(MODELS / "rmvpe.pt")
        orig(self, model_path, *a, **k)
    r.RMVPE.__init__ = init
    (CHECKOUT / "assets" / "weights").mkdir(parents=True, exist_ok=True)


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ALLOWED:
        sys.stderr.write("script not allowed\n")
        return 2
    prepare_env()
    patch_hubert()
    script = str(CHECKOUT / argv[0])
    sys.argv = [script, *argv[1:]]
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
