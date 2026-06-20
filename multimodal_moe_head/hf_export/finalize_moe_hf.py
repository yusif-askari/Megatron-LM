"""Step 4: turn the stock-converted HF Apertus checkpoint into an ApertusMoE one.

- Loads the converted weights (bin or safetensors shards), drops the dummy
  `lm_head.weight`, and adds `router.weight`, `text_head.weight`, `va_head.weight`
  from the side file produced in step 2.
- Saves a single `model.safetensors` (removing the old shards/index).
- Rewrites config.json (model_type, architectures, text_vocab_size, auto_map).
- Copies the modeling/config .py next to the checkpoint for trust_remote_code.

Usage: python finalize_moe_hf.py <hf_dir> <head_weights.pt> <code_dir>
"""
import glob
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    hf_dir, head_path, code_dir = sys.argv[1], sys.argv[2], sys.argv[3]

    bins = sorted(glob.glob(os.path.join(hf_dir, "pytorch_model*.bin")))
    sts = sorted(glob.glob(os.path.join(hf_dir, "*.safetensors")))
    state = {}
    if bins:
        for b in bins:
            state.update(torch.load(b, map_location="cpu", weights_only=False))
    elif sts:
        for s in sts:
            state.update(load_file(s))
    else:
        raise FileNotFoundError(f"No weight shards in {hf_dir}")
    print(f"loaded {len(state)} tensors; had lm_head={'lm_head.weight' in state}")

    state.pop("lm_head.weight", None)
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    for k in ("router.weight", "text_head.weight", "va_head.weight"):
        state[k] = head[k]

    # remove old shards + indices
    for f in (
        bins
        + sts
        + glob.glob(os.path.join(hf_dir, "pytorch_model*.index.json"))
        + glob.glob(os.path.join(hf_dir, "model.safetensors.index.json"))
    ):
        os.remove(f)

    state = {k: v.contiguous().clone() for k, v in state.items()}
    save_file(state, os.path.join(hf_dir, "model.safetensors"))

    with open(os.path.join(hf_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg["model_type"] = "apertus_moe"
    cfg["architectures"] = ["ApertusMoEForCausalLM"]
    cfg["text_vocab_size"] = int(head["text_vocab_size"])
    cfg["auto_map"] = {
        "AutoConfig": "configuration_apertus_moe.ApertusMoEConfig",
        "AutoModelForCausalLM": "modeling_apertus_moe.ApertusMoEForCausalLM",
    }
    with open(os.path.join(hf_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    for fn in ("modeling_apertus_moe.py", "configuration_apertus_moe.py"):
        shutil.copy(os.path.join(code_dir, fn), os.path.join(hf_dir, fn))

    print("finalize done; head keys:", [k for k in state if "head" in k or "router" in k])
    print("vocab_size:", cfg.get("vocab_size"), "text_vocab_size:", cfg["text_vocab_size"])


if __name__ == "__main__":
    main()
