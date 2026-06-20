"""Step 2: 'de-head' the merged torch checkpoint so the stock swissai_hf pipeline
treats it as a dense Apertus model.

- Pops the MoE head tensors (router + the two expert projections) and saves them
  to a side file for step 4.
- Inserts a dummy `output_layer.weight` of the right shape (discarded in step 4).
- Scrubs `args` (moe_output_head=False, num_experts=None, expert_model_parallel_size=1)
  so loader_core builds a plain dense GPTModel.

Usage: python dehead_torch_ckpt.py <model_optim_rng.pt> <head_weights_out.pt>
"""
import sys
import torch


def main():
    pt_path, head_out = sys.argv[1], sys.argv[2]
    sd = torch.load(pt_path, map_location="cpu", weights_only=False)
    m = sd["model"]
    args = sd["args"]
    pv = args.padded_vocab_size
    hidden = args.hidden_size
    print(f"padded_vocab_size={pv} base_vocab_size={getattr(args,'base_vocab_size',None)} hidden={hidden}")

    router = m.pop("output_layer.router.weight")
    text = m.pop("output_layer.experts.projections.0.weight")
    va = m.pop("output_layer.experts.projections.1.weight")
    # drop any remaining expert/router bookkeeping (e.g. _extra_state=None)
    for k in [k for k in m if k.startswith("output_layer.experts") or k.startswith("output_layer.router")]:
        m.pop(k)

    print(f"router={tuple(router.shape)} text_head={tuple(text.shape)} va_head={tuple(va.shape)}")
    assert text.shape[0] + va.shape[0] == pv, f"{text.shape[0]}+{va.shape[0]} != {pv}"

    torch.save(
        {
            "router.weight": router,
            "text_head.weight": text,
            "va_head.weight": va,
            "text_vocab_size": int(text.shape[0]),
            "vocab_size": int(pv),
        },
        head_out,
    )

    # Dummy full-vocab output layer so the stock saver runs; value is discarded.
    m["output_layer.weight"] = torch.zeros(pv, hidden, dtype=text.dtype)
    m["output_layer._extra_state"] = None

    # Make the checkpoint look dense to loader_core / saver_swissai_hf.
    args.moe_output_head = False
    args.num_experts = None
    args.expert_model_parallel_size = 1

    torch.save(sd, pt_path)
    print("dehead done ->", pt_path)


if __name__ == "__main__":
    main()
