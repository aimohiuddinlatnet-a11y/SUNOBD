"""One-time offline conversion of the pinned fairseq `hubert_base.pt` to a Transformers HuBERT folder (safetensors).

Needed because the pinned RVC code (81eed5e) loads a Transformers-format HuBERT, not the fairseq pickle. Safety:
the pickle is read with torch.load(weights_only=True); the only non-tensor global it references
(fairseq.data.dictionary.Dictionary) is allowed as an empty STUB class, so fairseq is never imported and no pickled
code runs. The result is a plain safetensors file whose sha256 is printed so it can be pinned.
Usage: voice-venv python -I convert_rvc_hubert.py <hubert_base.pt> <out_dir>  (the .pt sha256 is checked first).
"""
import hashlib, json, sys
from pathlib import Path

SRC_SHA = "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main(src, out):
    import torch
    from safetensors.torch import save_file
    from transformers import HubertConfig, HubertModel
    import torch.nn as nn
    src, out = Path(src), Path(out)
    if sha(src) != SRC_SHA:
        raise SystemExit("source hash mismatch")

    class Dictionary:  # stub, never executes anything
        pass
    Dictionary.__module__, Dictionary.__qualname__ = "fairseq.data.dictionary", "Dictionary"
    with torch.serialization.safe_globals([Dictionary]):
        ck = torch.load(str(src), map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["model"].items()}
    new = {}
    for k, v in sd.items():
        if k == "mask_emb": nk = "masked_spec_embed"
        elif k == "label_embs_concat": continue
        elif k == "final_proj.weight" or k == "final_proj.bias": nk = k
        elif k.startswith("feature_extractor.conv_layers."):
            _, _, i, j, rest = k.split(".", 4)
            nk = f"feature_extractor.conv_layers.{i}." + ("conv." if j == "0" else "layer_norm.") + rest
        elif k.startswith("layer_norm."): nk = "feature_projection.layer_norm." + k.split(".", 1)[1]
        elif k.startswith("post_extract_proj."): nk = "feature_projection.projection." + k.split(".", 1)[1]
        elif k.startswith("encoder.pos_conv.0."): nk = "encoder.pos_conv_embed.conv." + k.split(".", 3)[3]
        elif k.startswith("encoder.layer_norm."): nk = k
        elif k.startswith("encoder.layers."):
            p = k.split(".")
            i, sub, rest = p[2], p[3], ".".join(p[4:])
            if sub == "self_attn": nk = f"encoder.layers.{i}.attention.{rest}"
            elif sub == "self_attn_layer_norm": nk = f"encoder.layers.{i}.layer_norm.{rest}"
            elif sub == "fc1": nk = f"encoder.layers.{i}.feed_forward.intermediate_dense.{rest}"
            elif sub == "fc2": nk = f"encoder.layers.{i}.feed_forward.output_dense.{rest}"
            elif sub == "final_layer_norm": nk = f"encoder.layers.{i}.final_layer_norm.{rest}"
            else: raise SystemExit("unmapped " + k)
        else: raise SystemExit("unmapped " + k)
        new[nk] = v.contiguous()
    cfg = HubertConfig(feat_extract_norm="group", conv_bias=False, do_stable_layer_norm=False, classifier_proj_size=256,
                       hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                       layerdrop=0.0, apply_spec_augment=False)
    class M(HubertModel):
        def __init__(s, c):
            super().__init__(c); s.final_proj = nn.Linear(c.hidden_size, c.classifier_proj_size)
    m = M(cfg)
    legacy = {k: v for k, v in new.items()}
    # weight-norm names: map to what the installed transformers expects
    own = m.state_dict()
    if "encoder.pos_conv_embed.conv.parametrizations.weight.original0" in own:
        legacy["encoder.pos_conv_embed.conv.parametrizations.weight.original0"] = legacy.pop("encoder.pos_conv_embed.conv.weight_g")
        legacy["encoder.pos_conv_embed.conv.parametrizations.weight.original1"] = legacy.pop("encoder.pos_conv_embed.conv.weight_v")
    r = m.load_state_dict(legacy, strict=False)
    bad_missing = [k for k in r.missing_keys if not k.endswith("position_ids")]
    if bad_missing or r.unexpected_keys:
        raise SystemExit(f"key mismatch missing={bad_missing} unexpected={r.unexpected_keys}")
    out.mkdir(parents=True, exist_ok=True)
    cfg.architectures = ["HubertModelWithFinalProj"]
    cfg.save_pretrained(out)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(out / "model.safetensors"))
    (out / "preprocessor_config.json").write_text(json.dumps({"do_normalize": False, "feature_extractor_type": "Wav2Vec2FeatureExtractor",
        "feature_size": 1, "padding_side": "right", "padding_value": 0.0, "return_attention_mask": False, "sampling_rate": 16000}, indent=1))
    print(json.dumps({"out": str(out), "safetensors_sha256": sha(out / "model.safetensors"),
                      "size": (out / "model.safetensors").stat().st_size, "source_sha256": SRC_SHA}))

if __name__ == "__main__":
    main(*sys.argv[1:3])
