# Converting the EP=2 MoE-head checkpoint to HF for eval

Goal: turn the Megatron MoE-head dist-checkpoint into an HF checkpoint that loads
as `ApertusMoEForCausalLM` (this dir), so lm-evaluation-harness can score it.

The backbone is a standard Apertus model, so we **reuse the tested backbone
mapping** (`tools/checkpoint/saver_swissai_hf.py`) and only do small surgery for
the custom head. Four steps:

## Megatron head tensor keys (what makes this non-standard)
A dense ckpt has `output_layer.weight`. This ckpt instead has:
- `output_layer.experts.projections.0.weight`  — text expert `[text_vocab, hidden]`
- `output_layer.experts.projections.1.weight`  — VA expert   `[va_vocab, hidden]`
- `output_layer.router.weight`                  — router      `[2, hidden]`

(`text_vocab` = `base_vocab_size` = 131072; `va_vocab` = `padded_vocab_size - text_vocab`.)

## Step 1 — torch-dist → merged torch (MoE-aware)
`torchdist_2_torch_moe.py` (this dir) = the stock stage-1 but with `moe_gpt_builder`,
run with `--expert-model-parallel-size 1` so the EP=2 experts merge onto one rank:
```bash
cd /iopsstor/scratch/cscs/$USER/Megatron-LM
PYTHONPATH=$PWD torchrun --nproc-per-node 1 \
  multimodal_moe_head/hf_export/torchdist_2_torch_moe.py \
  --bf16 --load=<MOE_CKPT_DIR> --ckpt-step=8000 \
  --ckpt-convert-save=<TORCH_DIR> \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 1 --num-experts 2 --moe-output-head
```
Output: `<TORCH_DIR>/torch/...` with backbone tensors + the three head tensors above.

## Step 2 — "de-head" the torch checkpoint so the blessed pipeline sees a dense model
Load `<TORCH_DIR>/torch/.../model_optim_rng.pt`, then on its `model` state dict:
1. Pop the three head tensors → save to `head_weights.pt`.
2. Insert a **dummy** `output_layer.weight` = the text expert padded to
   `padded_vocab_size` (just so the standard saver runs; it gets discarded).
3. In the checkpoint's stored `args`, set `moe_output_head=False`, `num_experts=None`,
   `expert_model_parallel_size=1` (so `loader_core`/`saver_swissai_hf` treat it as dense).
4. Resave the `.pt`.

## Step 3 — merged torch → HF (blessed, reuses the 453-line mapping)
```bash
python tools/checkpoint/convert.py --model-type=GPT --loader=core \
  --saver=swissai_hf --load-dir=<TORCH_DIR>/torch --save-dir=<HF_DIR> \
  --hf-tokenizer=/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
```
Output: a correct HF Apertus backbone + a (dummy) `lm_head.weight`.

## Step 4 — finalize into ApertusMoE HF checkpoint
On `<HF_DIR>`:
1. In the safetensors: drop `lm_head.weight`; add `text_head.weight` (=expert 0),
   `va_head.weight` (=expert 1), `router.weight` from `head_weights.pt`.
2. Rewrite `config.json`: `"model_type": "apertus_moe"`,
   `"architectures": ["ApertusMoEForCausalLM"]`, add `"text_vocab_size": 131072`,
   and `"auto_map": {"AutoConfig": "configuration_apertus_moe.ApertusMoEConfig",
   "AutoModelForCausalLM": "modeling_apertus_moe.ApertusMoEForCausalLM"}`.
3. Copy `modeling_apertus_moe.py` + `configuration_apertus_moe.py` into `<HF_DIR>`.

Then point eval at `<HF_DIR>` (HF `name`/`iters` mode, `BACKEND=hf`, `trust_remote_code`
is already passed). The dense model converts with the stock pipeline (no steps 1–2/4).

## Status / validation — VALIDATED 2026-06-15 (job chain on the EP=2 iter-8000 ckpt)
All four steps run end-to-end. `torchdist_2_torch_moe.py` (step 1) needed two
fixes that are now in place: it must register the MoE args
(`extra_args_provider=add_moe_head_args`) and populate `base_vocab_size` from the
tokenizer before the model build. Steps 2 (`dehead_torch_ckpt.py`) and 4
(`finalize_moe_hf.py`) are written. The converted checkpoint loads as
`ApertusMoEForCausalLM` and routing discriminates correctly: text context -> text
expert, vision context -> VA expert, each token masked to exactly one expert's
vocab range (masked half = `torch.finfo(dtype).min`, which is ~0 prob under
log-softmax — use `<= finfo.min/2`, NOT `isfinite`, to detect masking).

Run scripts (current): `_convert_1b_moe_62k.sbatch` runs the full step 1-4 chain
for the 1B MoE checkpoint; `_gen_1b_dense_62k.sbatch` converts the dense baseline
(stock pipeline, no steps 1-2/4). Vocab note: padded output vocab is 266496 (text 131072,
VA 135424). Converted checkpoint landed at `$SCRATCH/.tmp/moe_convert/hf_out`
(move to persistent storage before eval — /tmp-style scratch may be purged).
```
