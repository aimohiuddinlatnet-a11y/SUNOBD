"""Verified model manager (SYS-002, GPU-010, GPU-011): pinned manifests, download-to-temp, verify, atomic move,
pause/resume, quota, version listing and rollback.

Nothing here downloads on its own: `start_install()` needs a non-empty `approved_by` (the owner's explicit approval)
and Offline mode off. Rules shared with scripts/install_ace_base.py and scripts/install_rvc_weights.py (same manifests):
official host only (pinned revision), every file goes to a temp folder first and is size- and sha256-/git-blob-checked
BEFORE the atomic move into the model folder; a file that fails is deleted and never reaches the model folder; a replaced
older file is kept under `.l23_versions/<n>/` so `rollback()` can restore it. Weights are only hashed, never loaded here.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from . import egress
from .l23.errors import ErrorCode, L23Error

HOST_ORIGIN = "https://huggingface.co"
CHUNK = 1 << 20
VERSIONS_DIR = ".l23_versions"
STATE_FILE = ".l23_model_state.json"

PACKS: dict[str, dict] = {
    "ace_base": {
        "title": "ACE-Step v1.5 base DiT", "repo": "ACE-Music/acestep-v15-base",
        "revision": "e432212fec32b8965a14ffa57ae653438d6abd14", "licence": "MIT",
        "licence_url": "https://huggingface.co/ACE-Music/acestep-v15-base", "subdir": "acestep-v15-base",
        "files": [
            {"path": "model.safetensors", "size": 4787825604, "sha256": "4177f600501a6d4bd81cadaa0abac557ffd15c54e5c8cb52053cdb24a0844d6b", "kind": "weights-safetensors"},
            {"path": "silence_latent.pt", "size": 3841215, "sha256": "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b", "kind": "pickle-hash-only"},
            {"path": "config.json", "size": 1940, "git_sha1": "ba68842e7207fe015ef7bca698e40f12dc13241d", "kind": "config"},
        ],
    },
    "rvc_weights": {
        "title": "RVC pretrained weights", "repo": "lj1995/VoiceConversionWebUI",
        "revision": "e6d0c1a17da07c33557852f9dfa2bd44cc75737d", "licence": "MIT",
        "licence_url": "https://huggingface.co/lj1995/VoiceConversionWebUI", "subdir": "rvc",
        "files": [
            {"path": "hubert_base.pt", "size": 189507909, "sha256": "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96", "kind": "pickle-hash-only"},
            {"path": "rmvpe.pt", "size": 181184272, "sha256": "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0G40k.pth", "size": 73106273, "sha256": "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0D40k.pth", "size": 142875703, "sha256": "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09", "kind": "pickle-hash-only"},
            {"path": "pretrained_v2/f0G48k.pth", "size": 75465569, "sha256": "b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4", "kind": "pickle-hash-only", "optional": True},
            {"path": "pretrained_v2/f0D48k.pth", "size": 142875703, "sha256": "2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748", "kind": "pickle-hash-only", "optional": True},
        ],
    },
    # ---- auxiliary models (owner-approved 2026-12-18, see docs/AUX_MODELS_INSTALL.md) ----
    # demucs_6s lives in the Hugging Face cache layout (snapshots/<revision>/ + refs/main) so Demucs finds it offline.
    "demucs_6s": {
        "title": "Demucs htdemucs_6s (6-stem separation)", "repo": "adefossez/HTDemucs-6s",
        "revision": "3c5ee475be622df764938de97e4281a7b07ffa58", "licence": "Code: MIT. Weights: no licence published, status unclear", "licence_note": "Demucs source code is MIT licensed. The trained weights have no published licence: the maintainer states their licence is not clear because of the training data (MUSDB18 is research-only; further data is proprietary). Personal or research use only unless you have your own permission; do not redistribute. L23 does not bundle or host them; they download from Hugging Face. You are responsible for having rights to the audio you separate. (See docs/B016_HTDEMUCS_FT_LICENCE.md.) This model was trained only on Meta internal data and the maintainer says a non-commercial licence (CC-NC-BY) likely applies.",
        "licence_url": "https://github.com/adefossez/demucs/blob/main/LICENSE", "subdir": "demucs_6s", "hf_cache": True,
        "files": [
            {"path": "5c90dfd2.safetensors", "size": 54885744, "sha256": "d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411", "kind": "weights-safetensors"},
            {"path": "5c90dfd2.json", "size": 10398, "sha256": "72d7b4739ba40c8ff1d697404232edd335f397cedbf1bb88eec0034bdbab153e", "kind": "config"},
            {"path": "htdemucs_6s.yaml", "size": 21, "sha256": "207405151270af8fd81c2373c25d27950916682ac91dca7884a11ce13dad6f58", "kind": "config"},
        ],
    },
    # htdemucs_ft: bag of 4 fine-tuned models (owner-approved 2026-12-19 for STU-030), same provenance as demucs_6s.
    # Small files are pinned by git blob sha1 (the HF listing's blobId), the four weights by the HF LFS sha256.
    "demucs_ft": {
        "title": "Demucs htdemucs_ft (advanced 4-stem separation, bag of 4)", "repo": "adefossez/HTDemucs-ft",
        "revision": "d74ac89c3a1e874fc78f152555cf4d8533f06cd4", "licence": "Code: MIT. Weights: no licence published, status unclear", "licence_note": "Demucs source code is MIT licensed. The trained weights have no published licence: the maintainer states their licence is not clear because of the training data (MUSDB18 is research-only; further data is proprietary). Personal or research use only unless you have your own permission; do not redistribute. L23 does not bundle or host them; they download from Hugging Face. You are responsible for having rights to the audio you separate. (See docs/B016_HTDEMUCS_FT_LICENCE.md.)",
        "licence_url": "https://github.com/adefossez/demucs/blob/main/LICENSE", "subdir": "demucs_ft", "hf_cache": True,
        "files": [
            {"path": "f7e0c4bc.safetensors", "size": 84025440, "sha256": "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f", "kind": "weights-safetensors"},
            {"path": "d12395a8.safetensors", "size": 84025440, "sha256": "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56", "kind": "weights-safetensors"},
            {"path": "92cfc3b6.safetensors", "size": 84025440, "sha256": "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59", "kind": "weights-safetensors"},
            {"path": "04573f0d.safetensors", "size": 84025440, "sha256": "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c", "kind": "weights-safetensors"},
            {"path": "f7e0c4bc.json", "size": 11081, "git_sha1": "9161c9f394fad1b18c581baa111900ffd6595bc0", "kind": "config"},
            {"path": "d12395a8.json", "size": 11075, "git_sha1": "235919bd5a612b3385ba91a2fa5e78d20ce1ef31", "kind": "config"},
            {"path": "92cfc3b6.json", "size": 11061, "git_sha1": "a7776377014d8133a11baf46193252fc183fe67c", "kind": "config"},
            {"path": "04573f0d.json", "size": 11091, "git_sha1": "950fd5600a4d4aeb099a8220a3d155543a8dcb98", "kind": "config"},
            {"path": "htdemucs_ft.yaml", "size": 149, "git_sha1": "ba5c69c272770f5e5db3dd5fcda75b94ba523250", "kind": "config"},  # last: its presence marks the install complete
        ],
    },
    "asr_whisper_base": {
        "title": "Whisper base (compact multilingual transcription, word timestamps)", "repo": "openai/whisper-base",
        "revision": "e37978b90ca9030d5170a5c07aadb050351a65bb", "licence": "Apache-2.0",
        "licence_url": "https://huggingface.co/openai/whisper-base", "subdir": "aux/whisper-base",
        "files": [
            {"path": "model.safetensors", "size": 290403936, "sha256": "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b", "kind": "weights-safetensors"},
            {"path": "added_tokens.json", "size": 34604, "sha256": "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1", "kind": "config"},
            {"path": "config.json", "size": 1983, "sha256": "a153c53883a6799b6f056b4a8d1a515c9926d03994682ba88a7616618d7da0c1", "kind": "config"},
            {"path": "generation_config.json", "size": 3807, "sha256": "444b3f636d2fff89dd9ecf549e2a085b61f7ff0fa0246d4628bac6a3b8cc9ba4", "kind": "config"},
            {"path": "merges.txt", "size": 493869, "sha256": "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6", "kind": "config"},
            {"path": "normalizer.json", "size": 52666, "sha256": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd", "kind": "config"},
            {"path": "preprocessor_config.json", "size": 184990, "sha256": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666", "kind": "config"},
            {"path": "special_tokens_map.json", "size": 2194, "sha256": "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691", "kind": "config"},
            {"path": "tokenizer.json", "size": 2480466, "sha256": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566", "kind": "config"},
            {"path": "tokenizer_config.json", "size": 282683, "sha256": "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce", "kind": "config"},
            {"path": "vocab.json", "size": 835550, "sha256": "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9", "kind": "config"},
        ],
    },
    "align_wav2vec2_en": {
        "title": "wav2vec2 base 960h (compact English CTC forced aligner)", "repo": "facebook/wav2vec2-base-960h",
        "revision": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156", "licence": "Apache-2.0",
        "licence_url": "https://huggingface.co/facebook/wav2vec2-base-960h", "subdir": "aux/wav2vec2-base-960h",
        "files": [
            {"path": "model.safetensors", "size": 377607901, "sha256": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a", "kind": "weights-safetensors"},
            {"path": "config.json", "size": 1596, "sha256": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3", "kind": "config"},
            {"path": "feature_extractor_config.json", "size": 158, "sha256": "d3de0c797bf9b65f90bc65c30cb7b303ebeda341f6fc80af33628c4b26b95632", "kind": "config"},
            {"path": "preprocessor_config.json", "size": 159, "sha256": "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a", "kind": "config"},
            {"path": "special_tokens_map.json", "size": 85, "sha256": "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675", "kind": "config"},
            {"path": "tokenizer_config.json", "size": 163, "sha256": "dc790594f5bc351a4311c6624f40acd95850d4aaf2a5cb3c656c9b610720b608", "kind": "config"},
            {"path": "vocab.json", "size": 291, "sha256": "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64", "kind": "config"},
        ],
    },
    # ---- owner-approved 2026-12-19 (docs/OWNER_DECISIONS_2026-12-19.md, qa/audit/H_dl.csv): stronger ASR + Bengali aligner ----
    "asr_whisper_large_v3": {
        "title": "Whisper large-v3 (multilingual transcription, word timestamps; fp16, 3.1 GB)", "repo": "openai/whisper-large-v3",
        "revision": "06f233fe06e710322aca913c1bc4249a0d71fce1", "licence": "Apache-2.0",
        "licence_url": "https://huggingface.co/openai/whisper-large-v3", "subdir": "aux/whisper-large-v3",
        "files": [
            {"path": "added_tokens.json", "size": 34648, "git_sha1": "1b33526d33aaa60d79f78ae8651dae50b730185a", "kind": "config"},
            {"path": "config.json", "size": 1272, "git_sha1": "14c6c8cf48b64ebb1cb8b637e2b0fab3a9774972", "kind": "config"},
            {"path": "generation_config.json", "size": 3903, "git_sha1": "f3294dfe3654ac4e362570867369ec48104af59f", "kind": "config"},
            {"path": "merges.txt", "size": 493869, "git_sha1": "6038932a2a1f09a66991b1c2adae0d14066fa29e", "kind": "config"},
            {"path": "normalizer.json", "size": 52666, "git_sha1": "dd6ae819ad738ac1a546e9f9282ef325c33b9ea0", "kind": "config"},
            {"path": "preprocessor_config.json", "size": 340, "git_sha1": "931c77a740890c46365c7ae0c9d350ba3cca908f", "kind": "config"},
            {"path": "special_tokens_map.json", "size": 2072, "git_sha1": "3c18e97162d572f2b1d62e7e1c7b805f1be11dbe", "kind": "config"},
            {"path": "tokenizer.json", "size": 2480617, "git_sha1": "3a5e2ba63acdcac9a19ba56cf9bd27f185bfff61", "kind": "config"},
            {"path": "tokenizer_config.json", "size": 282843, "git_sha1": "06ffdc8308eae6bb7bd1fdd81e94b0a881a539ab", "kind": "config"},
            {"path": "vocab.json", "size": 1036558, "git_sha1": "0f3456460629e21d559c6daa23ab6ce3644e8271", "kind": "config"},
            {"path": "model.safetensors", "size": 3087130976, "sha256": "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95", "kind": "weights-safetensors"},
        ],
    },
    # Bengali character CTC (XLS-R 300M fine-tuned on OpenSLR SLR53). Apache-2.0 (model card + base model facebook/wav2vec2-xls-r-300m).
    # Refused instead: torchaudio MMS_FA / facebook/mms-* (CC-BY-NC-4.0, non-commercial) and *-CC-BY-SA community fine-tunes.
    # The repo ships only a pickled pytorch_model.bin: pinned by sha256 and loaded with weights_only (no safetensors exists upstream).
    "align_wav2vec2_bn": {
        "title": "wav2vec2 XLS-R 300M Bengali (CTC forced aligner for Bengali script)", "repo": "arijitx/wav2vec2-xls-r-300m-bengali",
        "revision": "45ed7c704f276acb9ed6ef234b66e67a1a2cb864", "licence": "Apache-2.0",
        "licence_url": "https://huggingface.co/arijitx/wav2vec2-xls-r-300m-bengali", "subdir": "aux/wav2vec2-xls-r-300m-bengali",
        "files": [
            {"path": "added_tokens.json", "size": 25, "git_sha1": "ebc05d009406c20f13972ace0a47934a55cc2c0a", "kind": "config"},
            {"path": "config.json", "size": 2035, "git_sha1": "64cd32cd8c252eec0976b25c7469ddca484a5fd5", "kind": "config"},
            {"path": "preprocessor_config.json", "size": 261, "git_sha1": "f8f45ebe0a675c83e917633315359c9c74c8a559", "kind": "config"},
            {"path": "special_tokens_map.json", "size": 309, "git_sha1": "623bcb06d8c0af8f6d7aa926d568ad455780c999", "kind": "config"},
            {"path": "tokenizer_config.json", "size": 287, "git_sha1": "657a823c5d8ca7863fe6bc3462b17ff16604bb39", "kind": "config"},
            {"path": "vocab.json", "size": 1157, "git_sha1": "c5dff54696253de6ab4fbb71d8451f763eca4a52", "kind": "config"},
            {"path": "pytorch_model.bin", "size": 1262382897, "sha256": "0074e749c9ca110f82d8f7afd6b51f17dcda114dfa511ac0a4755069b1cf485d", "kind": "pickle-hash-only"},
        ],
    },
    # Assistant LLM (owner-approved 2026-12-19, VID-034). The app's prompt assistant (app/assistant.py) lists Qwen/Qwen3.5-2B as its default
    # model and reads it from the Hugging Face cache; this pack installs exactly that snapshot with a pinned revision and hashes (the
    # assistant's own downloader tracks `main` without hashes). Apache-2.0 (model card + LICENSE in the repo).
    "assistant_qwen35_2b": {
        "title": "Qwen3.5-2B (prompt assistant language model, 4.5 GB)", "repo": "Qwen/Qwen3.5-2B",
        "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc", "licence": "Apache-2.0",
        "licence_url": "https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE", "subdir": "assistant/Qwen3.5-2B", "hf_cache": True,
        "files": [
            {"path": "chat_template.jinja", "size": 7755, "git_sha1": "0ef09f214eaa6d9bca297988afc1454b5827b2c7", "kind": "config"},
            {"path": "config.json", "size": 2908, "git_sha1": "d30a15be1bbfd610f58ad80f1fbeb6778f58a80f", "kind": "config"},
            {"path": "merges.txt", "size": 3353259, "git_sha1": "a494e019ca1502219fd0128658b979e5f05ae8e8", "kind": "config"},
            {"path": "model.safetensors.index.json", "size": 64460, "git_sha1": "69a41758e1138259916d08b99b56fada441fd502", "kind": "config"},
            {"path": "preprocessor_config.json", "size": 390, "git_sha1": "2ea84a437d448ff71b08df68fdd949d5cc4ebb64", "kind": "config"},
            {"path": "tokenizer.json", "size": 12807982, "sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42", "kind": "config"},
            {"path": "tokenizer_config.json", "size": 16709, "git_sha1": "fae3ce993e07c092ad024dde45e592379fde91bb", "kind": "config"},
            {"path": "video_preprocessor_config.json", "size": 385, "git_sha1": "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe", "kind": "config"},
            {"path": "vocab.json", "size": 6722759, "git_sha1": "0aa0ce0658d60ac4a5d609f4eadb0e8e43514176", "kind": "config"},
            {"path": "model.safetensors-00001-of-00001.safetensors", "size": 4548221488, "sha256": "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1", "kind": "weights-safetensors"},
        ],
    },
}


def _hash(path: Path, algo: str, size: int) -> str:
    h = hashlib.sha256() if algo == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path: Path, entry: dict) -> Optional[str]:
    """None when the file matches the pinned manifest entry, else the reason."""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["size"]:
        return f"size {path.stat().st_size} != {entry['size']}"
    algo, want = ("sha256", entry["sha256"]) if "sha256" in entry else ("git_sha1", entry["git_sha1"])
    return None if _hash(path, algo, entry["size"]) == want else f"{algo} mismatch"


def active_files(pack: dict, with_optional: bool = False) -> list[dict]:
    return [e for e in pack["files"] if with_optional or not e.get("optional")]


class _Paused(Exception):
    pass


class _Canceled(Exception):
    pass


class ModelManager:
    def __init__(self, pack_dir: Callable[[str], Path], tmp_root: Path, packs: Optional[dict] = None,
                 allowed_origins: tuple[str, ...] = (HOST_ORIGIN,), quota_bytes: Optional[int] = None,
                 url_for: Optional[Callable[[dict, dict, str], str]] = None):
        self._pack_dir = pack_dir
        self.tmp_root = Path(tmp_root)
        self.packs = packs if packs is not None else PACKS
        self.allowed_origins = tuple(o.rstrip("/") for o in allowed_origins)
        self.quota_bytes = quota_bytes
        self._url_for = url_for or (lambda pack, e, origin: f"{origin}/{pack['repo']}/resolve/{pack['revision']}/{e['path']}")
        self._lock = threading.Lock()
        self._progress: dict[str, dict] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._pause: dict[str, threading.Event] = {}
        self._cancel: dict[str, threading.Event] = {}

    # ---- queries ----
    def target(self, pack_id: str) -> Path:
        return Path(self._pack_dir(pack_id))

    def _pack(self, pack_id: str) -> dict:
        if pack_id not in self.packs:
            raise L23Error(ErrorCode.INVALID_INPUT, f"unknown model pack {pack_id!r}", status=404)
        return self.packs[pack_id]

    def verify(self, pack_id: str, with_optional: bool = False) -> dict[str, str]:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        return {e["path"]: why for e in active_files(pack, with_optional) if (why := check_file(tgt / e["path"], e))}

    def describe(self, pack_id: str, verify_hash: bool = False) -> dict:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        files = []
        for e in pack["files"]:
            p = tgt / e["path"]
            actual = p.stat().st_size if p.is_file() else 0
            row = {"path": e["path"], "download_bytes": e["size"], "expanded_bytes": e["size"], "actual_bytes": actual,
                   "optional": bool(e.get("optional")), "kind": e.get("kind")}
            if verify_hash:
                row["verified"] = check_file(p, e) is None
            files.append(row)
        req = active_files(pack)
        total = sum(e["size"] for e in req)
        state = self.progress(pack_id)
        installed = all(f["actual_bytes"] == f["download_bytes"] for f in files if not f["optional"])
        return {"id": pack_id, "title": pack["title"], "repo": pack["repo"], "revision": pack["revision"], "licence": pack["licence"], "licence_note": pack.get("licence_note"),
                "licence_url": pack.get("licence_url"), "target": str(tgt), "required_bytes": total,
                "total_bytes": sum(e["size"] for e in pack["files"]), "installed": installed, "files": files,
                "status": state.get("status", "installed" if installed else "not_installed"), "progress": state,
                "approval_required": True, "quota_bytes": self.quota_bytes}

    def list_packs(self) -> list[dict]:
        return [self.describe(i) for i in self.packs]

    def progress(self, pack_id: str) -> dict:
        with self._lock:
            return dict(self._progress.get(pack_id, {}))

    # ---- install ----
    def _set(self, pack_id: str, **kw) -> None:
        with self._lock:
            self._progress.setdefault(pack_id, {}).update(kw)

    def _check_url(self, url: str) -> None:
        origin = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
        if origin not in self.allowed_origins:
            raise L23Error(ErrorCode.POLICY_VIOLATION, f"refusing a model download from outside the allowed hosts: {origin}", status=403)
        if not egress.is_local_host(urlsplit(url).hostname):
            egress.require_online("Downloading a model")

    def start_install(self, pack_id: str, approved_by: str, with_optional: bool = False, background: bool = True) -> dict:
        pack = self._pack(pack_id)
        if not (approved_by or "").strip():
            raise L23Error(ErrorCode.RIGHTS_REQUIRED, "model downloads need the owner's explicit approval", status=403,
                           hint="Pass approved_by with the owner's name after they approved this exact pack.")
        for o in self.allowed_origins:  # fail early (offline / policy) instead of inside the thread
            self._check_url(self._url_for(pack, pack["files"][0], o))
            break
        with self._lock:
            t = self._threads.get(pack_id)
            if t and t.is_alive():
                raise L23Error(ErrorCode.GPU_BUSY, f"{pack_id} is already installing", status=409, hint="Pause or wait for it.")
        need = self._remaining_bytes(pack_id, with_optional)
        self._quota_and_disk(pack_id, need)
        self._pause[pack_id] = threading.Event()
        self._cancel[pack_id] = threading.Event()
        self._set(pack_id, status="downloading", approved_by=approved_by.strip(), started=time.time(), error=None,
                  files={}, bytes_done=0, bytes_total=need, failures={})
        if background:
            th = threading.Thread(target=self._run, args=(pack_id, with_optional), name=f"model-{pack_id}", daemon=True)
            self._threads[pack_id] = th
            th.start()
        else:
            self._run(pack_id, with_optional)
        return self.progress(pack_id)

    def pause(self, pack_id: str) -> None:
        if pack_id in self._pause:
            self._pause[pack_id].set()

    def cancel(self, pack_id: str) -> None:
        if pack_id in self._cancel:
            self._cancel[pack_id].set()
            self._pause[pack_id].set()

    def wait(self, pack_id: str, timeout: float = 60) -> dict:
        t = self._threads.get(pack_id)
        if t:
            t.join(timeout)
        return self.progress(pack_id)

    def _remaining_bytes(self, pack_id: str, with_optional: bool) -> int:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        n = 0
        for e in active_files(pack, with_optional):
            if check_file(tgt / e["path"], e) is None:
                continue
            part = self._part(pack_id, e)
            n += e["size"] - (part.stat().st_size if part.is_file() and part.stat().st_size <= e["size"] else 0)
        return n

    def _quota_and_disk(self, pack_id: str, need: int) -> None:
        tgt = self.target(pack_id)
        if self.quota_bytes is not None:
            used = sum(f.stat().st_size for f in tgt.rglob("*") if f.is_file()) if tgt.is_dir() else 0
            if used + need > self.quota_bytes:
                raise L23Error(ErrorCode.DISK_FULL, f"the model quota ({self.quota_bytes} bytes) would be exceeded: {used} used + {need} needed",
                               status=507, hint="Raise the quota in Settings or remove an old model version.")
        for label, folder in (("temp", self.tmp_root), ("target", tgt)):
            folder.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(folder).free
            if free < need * 1.05 + (64 << 20):
                raise L23Error(ErrorCode.DISK_FULL, f"{label} drive has {free} bytes free, the install needs about {int(need * 1.05)}", status=507)

    def _part(self, pack_id: str, e: dict) -> Path:
        return self.tmp_root / pack_id / (e["path"].replace("/", "__") + ".part")

    def _download(self, pack_id: str, pack: dict, e: dict) -> Path:
        part = self._part(pack_id, e)
        part.parent.mkdir(parents=True, exist_ok=True)
        url = self._url_for(pack, e, self.allowed_origins[0])
        self._check_url(url)
        have = part.stat().st_size if part.is_file() else 0
        if have > e["size"]:
            part.unlink()
            have = 0
        headers = {"User-Agent": "l23-model-manager"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have == e["size"]:  # a complete part from an earlier run
                return part
            raise
        with resp:
            if have and resp.status != 206:  # server ignored Range: start over, never append to a mismatching stream
                have = 0
            mode = "ab" if have else "wb"
            with open(part, mode) as out:
                while True:
                    if self._pause[pack_id].is_set():
                        raise _Canceled() if self._cancel[pack_id].is_set() else _Paused()
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    with self._lock:
                        pr = self._progress[pack_id]
                        pr["bytes_done"] += len(chunk)
                        pr["files"][e["path"]] = {"bytes": out.tell(), "size": e["size"]}
        return part

    def _move_in(self, pack_id: str, part: Path, dest: Path, version_dir: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():  # keep the older file for rollback
            bak = version_dir / dest.relative_to(self.target(pack_id))
            bak.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dest, bak)
        if part.drive.lower() == dest.drive.lower():
            os.replace(part, dest)
        else:  # other drive: copy next to the target, then atomic rename
            stage = dest.with_name(dest.name + ".incomplete")
            shutil.copyfile(part, stage)
            os.replace(stage, dest)
            part.unlink(missing_ok=True)

    def _run(self, pack_id: str, with_optional: bool) -> None:
        pack, tgt = self._pack(pack_id), self.target(pack_id)
        failures: dict[str, str] = {}
        vdir = tgt / VERSIONS_DIR / f"{int(time.time() * 1000)}"
        moved: list[str] = []
        try:
            for e in active_files(pack, with_optional):
                if check_file(tgt / e["path"], e) is None:
                    continue
                try:
                    part = self._download(pack_id, pack, e)
                except (_Paused, _Canceled) as exc:
                    self._set(pack_id, status="canceled" if isinstance(exc, _Canceled) else "paused")
                    if isinstance(exc, _Canceled):
                        shutil.rmtree(self.tmp_root / pack_id, ignore_errors=True)
                    return
                except L23Error as exc:
                    failures[e["path"]] = str(exc)
                    break
                except Exception as exc:  # network error: keep the .part so a retry resumes
                    failures[e["path"]] = f"download failed: {exc}"
                    break
                self._set(pack_id, status="verifying")
                why = check_file(part, e)
                if why:
                    failures[e["path"]] = f"verification failed before install ({why}); file discarded"
                    part.unlink(missing_ok=True)
                    self._set(pack_id, status="downloading")
                    continue
                self._move_in(pack_id, part, tgt / e["path"], vdir)
                moved.append(e["path"])
                self._set(pack_id, status="downloading")
            if not failures:
                if pack.get("hf_cache"):  # Hugging Face cache layout: refs/main -> the pinned snapshot, so offline lookups resolve
                    ref = tgt.parent.parent / "refs" / "main"
                    ref.parent.mkdir(parents=True, exist_ok=True)
                    ref.write_text(pack["revision"], encoding="utf-8")
                self._record_version(pack_id, pack, moved, vdir)
                shutil.rmtree(self.tmp_root / pack_id, ignore_errors=True)
            self._set(pack_id, status="failed" if failures else "installed", failures=failures,
                      error=next(iter(failures.values()), None), finished=time.time())
        except Exception as exc:
            self._set(pack_id, status="failed", error=f"{type(exc).__name__}: {exc}")

    # ---- versions ----
    def _state_path(self, pack_id: str) -> Path:
        return self.target(pack_id) / STATE_FILE

    def _read_state(self, pack_id: str) -> dict:
        try:
            return json.loads(self._state_path(pack_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"versions": []}

    def _record_version(self, pack_id: str, pack: dict, moved: list[str], vdir: Path) -> None:
        st = self._read_state(pack_id)
        st["versions"].append({"revision": pack["revision"], "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "approved_by": self.progress(pack_id).get("approved_by"), "files_changed": moved,
                               "backup": vdir.name if vdir.exists() else None, "current": True})
        for v in st["versions"][:-1]:
            v["current"] = False
        self._state_path(pack_id).parent.mkdir(parents=True, exist_ok=True)
        self._state_path(pack_id).write_text(json.dumps(st, indent=1), encoding="utf-8")

    def versions(self, pack_id: str) -> dict:
        self._pack(pack_id)
        st = self._read_state(pack_id)
        return {"pack": pack_id, "pinned_revision": self.packs[pack_id]["revision"], "versions": st["versions"]}

    def rollback(self, pack_id: str) -> dict:
        """Swap the newest backed-up files back in (the files being replaced become the new backup, so a second
        rollback undoes the first)."""
        tgt = self.target(pack_id)
        st = self._read_state(pack_id)
        cand = [v for v in st["versions"] if v.get("backup") and (tgt / VERSIONS_DIR / v["backup"]).is_dir()]
        if not cand:
            raise L23Error(ErrorCode.INVALID_INPUT, "no earlier version to roll back to", status=409)
        v = cand[-1]
        bdir = tgt / VERSIONS_DIR / v["backup"]
        swap = tgt / VERSIONS_DIR / f"swap-{int(time.time() * 1000)}"
        restored = []
        for f in [p for p in bdir.rglob("*") if p.is_file()]:
            rel = f.relative_to(bdir)
            cur = tgt / rel
            sw = swap / rel
            if cur.exists():
                sw.parent.mkdir(parents=True, exist_ok=True)
                os.replace(cur, sw)
            cur.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, cur)
            restored.append(str(rel).replace("\\", "/"))
        shutil.rmtree(bdir, ignore_errors=True)
        v["backup"] = swap.name if swap.exists() else None
        v["rolled_back_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._state_path(pack_id).write_text(json.dumps(st, indent=1), encoding="utf-8")
        return {"restored": restored, "verify_against_pin": self.verify(pack_id)}
