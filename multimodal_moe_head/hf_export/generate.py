"""Load a converted HF checkpoint and sample text from it.

Works for the dense Apertus checkpoints and the custom ApertusMoEForCausalLM
(the latter loads via trust_remote_code + auto_map). Run inside the eval/training
container with the swiss-ai `transformers` (Apertus) installed, on a GPU.

    python generate.py <hf_checkpoint_dir> ["prompt 1" "prompt 2" ...]
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def main():
    path = sys.argv[1]
    prompts = sys.argv[2:] or [
        "The capital of France is",
        "Once upon a time, there was a",
        "The three primary colors are",
    ]

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()

    # Sampling config (remove repetition_penalty / no_repeat_ngram_size to see
    # the model's raw distribution; add them back to suppress greedy-style loops).
    gen_kwargs = dict(
        max_new_tokens=50,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
        pad_token_id=tok.eos_token_id,
    )

    print(f"loaded {type(model).__name__} from {path}")
    for p in prompts:
        set_seed(0)  # reproducible sampling; drop for fresh draws each run
        inp = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, **gen_kwargs)
        cont = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"\nPROMPT : {p!r}\nSAMPLED: {cont!r}")


if __name__ == "__main__":
    main()
