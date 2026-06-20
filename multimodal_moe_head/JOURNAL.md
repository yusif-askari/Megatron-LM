# Project Journal — Multimodal MoE Output Head for Apertus-1.5

A narrative record of the work behind `multimodal_moe_head/`: the design, the
training runs, the dead-ends, the fixes, and the eval/visualization tooling.
For the reference description of the module, see [`README.md`](README.md); for
the checkpoint→HF procedure see [`hf_export/CONVERSION.md`](hf_export/CONVERSION.md).

- **Platform:** CSCS Clariden, GH200 / aarch64, Megatron-LM (SwissAI fork), Apertus-1.5.
- **Account / reservation:** `infra01` / `SD-69241-apertus-1-5-0`.
- **Always set** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for training.

---

## 1. The idea

Replace the single full-vocab LM head with a **two-expert, modality-routed
output head**. The output vocabulary is split into two contiguous ranges:

| Expert | Vocab range | Size |
|--------|-------------|------|
| 0 — text         | `[0, 131072)`          | 131072 |
| 1 — vision/audio | `[131072, 266496)`     | 135424 |

A learned `Linear(hidden, 2)` **router** does **hard top-1 (argmax)** dispatch.
Because argmax is non-differentiable, the router gets **no LM gradient** — it is
trained entirely by an auxiliary cross-entropy (`router_modality_loss`) against
the ground-truth modality, which is derived from each label's token-id range and
computed for *every* token regardless of how it was dispatched. That aux loss
also backprops into the backbone, pushing hidden states to be
modality-separable.

The auxiliary loss is attached to the graph by `AuxLossAutoScaler` (in
`moe_gpt_model.py`): a custom autograd `Function` that returns the LM loss
unchanged in forward and fires `router_loss.backward(1.0)` in backward — so the
router trains **without inflating the reported LM-loss scalar**. This mirrors
Megatron's `MTPLossAutoScaler`.

Two expert-parallel modes:
- **EP=1 (replicated):** both projections on every rank.
- **EP=2 (one expert per rank):** text on EP rank 0, VA on EP rank 1; tokens are
  exchanged with a pair of all-to-alls. `experts.py:sharded_state_dict`
  re-stamps the dist-checkpoint `replica_id` (with the expert-data-parallel rank)
  so EP=2 checkpoints save and load without "Invalid access pattern" errors.

### Integration without forking core training
The hooks live in the repo-root trainer, not in patched Megatron internals:
- `pretrain_gpt.py` — `add_moe_head_args()` (`--moe-output-head`,
  `--moe-teacher-force-steps`, `--moe-router-loss-coeff`) and
  `_adaptive_gpt_builder()` (picks `moe_gpt_builder` when the flag is set).
- `gpt_builders.py` — `moe_gpt_builder()` builds an `MoEGPTModel`.

`MoEGPTModel` returns the `[b, s]` per-token loss that `loss_func` already
expects, so the training loop is otherwise unchanged.

---

## 2. Teacher forcing — why it ended up "always on"

`teacher_force_steps` controls how long tokens are dispatched by ground-truth
modality (instead of the router's argmax). The default evolved **200 → 10000 →
1000000000 (always on)** as the dynamics became clear.

The key realization is the **garbage-target gradient** on a misroute. When a
token is routed to the wrong expert, the head clamps the out-of-range label into
that expert's vocab:

```python
va_labels_safe = (label - text_vocab).clamp(0, va_vocab - 1)
```

so the wrong expert is trained toward a fabricated target (e.g. image-token-0).
Its gradient is `softmax(logits) - onehot(clamped_target)` — pure corruption —
while the **correct expert never sees the token** and learns nothing from it.

So for this hard-routing head:
- **Turning teacher forcing off only ever hurts the experts.** A bad route
  corrupts the wrong expert and starves the right one. (With forcing off, the
  model effectively only learns from tokens it *already* routes correctly.)
- **It does not change router training at all** — the router learns from the aux
  loss on every token either way, so it converges identically.
- The usual "anneal teacher forcing off" wisdom applies to **soft-gated** MoE,
  where the gate receives LM gradient and must co-adapt. Not applicable here
  (argmax = no LM gradient through the gate).
- The only thing given up is that the training loss won't reflect the LM cost of
  the router's rare real misroutes (mostly at text↔image boundaries). That is
  recoverable at inference (`labels=None` → real argmax routing) and the
  router-accuracy metric already shows routing quality.

Conclusion: keep teacher forcing always on; override only to deliberately probe
the learned router in-loop.

---

## 3. Data

### ClimbMix re-tokenization
ClimbMix ships GPT-2-tokenized (100 parquet shards, ≈**35.53B GPT-2 tokens**).
We re-tokenized the **entire** corpus with the Apertus tokenizer
(`retokenize/`: GPT-2 decode → Apertus encode → append EOS=2):

> **32,739,759,756 Apertus tokens** (≈32.74B, ~122 GB) →
> `…/datasets/climbmix_apertus_full/climbmix_apertus_full.{bin,idx}`

`_run_full.sbatch` runs all 100 shards. (The earlier `_run.sbatch` did a 56-shard
≈15.2B-token partial; `_bench.sbatch` was a throughput benchmark — both later
removed as superseded.)

### Vision data
Confirmed **≥15B image tokens** available (Apertus stage-1 vision tokenized set).
For MoE training, text and vision are combined by **1-text + 1-vision
micro-batch interleaving** (`interleaved_modality_data.py`); the vision stream is
already shuffled. `mock_multimodal_data.py` provides synthetic text+vision
batches for smoke tests.

---

## 4. 300M runs — and why we moved to 1B

We first trained 300M dense and MoE ClimbMix models end-to-end (the integration,
EP=2 checkpointing, and teacher-forcing logic all worked). Text-generation
samples ("The capital of France is …", with and without repetition penalty) and
the 62k loss comparison were **underwhelming** at 300M, so we scaled up to 1B.

---

## 5. The 1B ClimbMix runs (current Stage-1)

**Architecture (1B):** 16 layers, hidden 2048, FFN 12288, 32 heads, GQA 8 KV
heads, QK-layernorm (apex), untied embeddings, xIELU activation, RoPE.
**Optimizer/schedule:** AdEMAMix, WSD LR (`lr=1.5e-4`, warmup 2000,
`--lr-wsd-decay-style minus_sqrt`).

**Parallelism / batch:** 32 nodes × 4 GPUs = **128 GPUs**, DP=128. GBS must be a
multiple of MBS×DP=256 → **GBS=256, grad-accum=1**. Text tokens/step =
(GBS/2)×4096 = **524288**. One epoch over the corpus ≈ **62000 steps**.

The dense and MoE launchers were created as **two explicitly-named files**
(`submit-apertus-1p5-1b-climbmix-dense-stage1.sh`,
`submit-apertus-1p5-1b-climbmix-moe-stage1.sh`) that differ only by the
`USE_MOE_HEAD` default; node count was iterated 16 → 32 with GBS/grad-accum/steps
updated accordingly.

**Both runs completed 62000 steps:**
- dense — job `2572441`
- MoE (EP=2) — job `2572498`

### 62k loss comparison (MoE marginally better)
| Loss | Dense | MoE |
|------|-------|-----|
| vision  | 7.296 | **7.274** |
| text    | ~tie  | ~tie |
| overall | 4.467 | **4.459** |

---

## 6. Checkpoint → HF → eval

### Conversion (EP=2 MoE → HF `ApertusMoEForCausalLM`)
The backbone is standard Apertus, so we **reuse the blessed backbone mapping**
(`saver_swissai_hf`) and only do head surgery. Four steps (full detail in
`CONVERSION.md`), **validated 2026-06-15** on the EP=2 iter-8000 checkpoint:
1. `torchdist_2_torch_moe.py` — torch-dist → merged torch with
   `--expert-model-parallel-size 1` (merges the two experts onto one rank). Needs
   `extra_args_provider=add_moe_head_args` and `base_vocab_size` populated before
   the model build.
2. `dehead_torch_ckpt.py` — pop the three head tensors
   (`output_layer.experts.projections.{0,1}.weight`, `output_layer.router.weight`)
   to `head_weights.pt`, insert a dummy `output_layer.weight`, and flip the
   stored args to dense so the stock loader/saver run.
3. `convert.py --loader core --saver swissai_hf` — merged torch → HF backbone.
4. `finalize_moe_hf.py` — drop the dummy `lm_head`, add `text_head` / `va_head` /
   `router`, rewrite `config.json` (`model_type: apertus_moe`, `auto_map`), copy
   `modeling_apertus_moe.py` + `configuration_apertus_moe.py`.

Routing discriminates correctly post-conversion (text context → text expert,
vision context → VA expert); each token is masked to exactly one expert's vocab
range (masked half = `finfo(dtype).min`; detect with `<= finfo.min/2`, **not**
`isfinite`). The dense model uses the stock pipeline (no steps 1–2/4).
Current job scripts: `_convert_1b_moe_62k.sbatch`, `_gen_1b_dense_62k.sbatch`.

### Evaluation (lm-evaluation-harness)
SwissAI fork, branch `old-hellaswag`, `BACKEND=hf`,
`TRANSFORMERS_BRANCH=model/apertus+aimv2-fix`. The container ships `datasets` 4.x
(which dropped `trust_remote_code`); `2.21.0` is too old (List-feature dataclass
error); **`datasets==3.6.0`** works. For 1B we dropped `FORCE_SINGLE_GPU` so eval
runs as 4-GPU accelerate data-parallel.

**Dense 1B scores:** PIQA 0.701 · ARC-easy 0.646 · HellaSwag 0.481 (norm) ·
WinoGrande 0.529 · ARC-challenge 0.334 (norm) · MMLU 0.287.

There are **no separate vision evals** configured; the intrinsic
`vision_token_loss` is the vision-quality metric.

---

## 7. The TensorBoard saga (and the move to wandb)

### The flush bug
Megatron's `SummaryWriter` is asynchronous (`max_queue` default 1000,
`flush_secs=120`) and the training loop flushed it only once, at the very end.
On a clean exit the last buffered scalar events could be dropped — the **MoE TB
showed only ~60167 of 62000 steps**. (Checkpoints use a separate, synchronous,
fsync'd path and were always complete.) Fix: flush the TB writer in
`save_checkpoint_and_time` after the timer log.

### Resume from 60k — faithful continuation
We copied `iter_0060000` to a fresh directory and resumed (job `2576756`, project
`apertus-1b-climbmix-moe-resume60k`) **into separate dirs so nothing was
overwritten**. Verified the LR, `consumed_samples`, grad-norm, and optimizer
state continued exactly (identical at iter 60001) and the final losses matched
the original run to ~4 decimals. We later confirmed **all 128 ranks of the
original MoE run finished cleanly** (srun step COMPLETED 0:0; all 128 per-rank
memory files identical size) — the random TB stop was purely an incremental-loader
artifact, **not** a dead rank.

### aarch64 TensorBoard pain
No `--load_fast` (no data-server binary on aarch64); the pure-Python loader is
slow on large event files (dense 174 MB, MoE 244 MB main, plus 128 × 21 MB
per-rank memory files ≈ 2.7 GB/run → 129 "runs" each: 1 main + 128 per-rank
memory for 32 nodes × 4 GPUs). Login-node bouncing and blocked inter-node SSH
made port-forwarding fragile. We tried truncating event files to ≤60000
(`truncate_events.py`) before deciding TB was not worth the fight.

---

## 8. Everything in wandb (the durable fix)

We exported all the TensorBoard data into wandb (entity **`yusif-askari-epfl`**;
an earlier key belonged to `solo-driven` and 403'd, so a new key was created).

### Main scalar runs — project `apertus-1b-climbmix`
A first naive export found 0 scalars: Megatron writes scalars in the **tensor**
encoding (`tensor.float_val[0]`), not `simple_value`. After fixing the extractor
(and skipping the redundant `… vs samples` duplicate series), both runs uploaded
in full — notably the **MoE event file actually contained all 62000 steps**, so
the "stops at 60167" was confirmed to be a TB-loader artifact, not missing data.

### Scaling the export with CPUs, as a SLURM job
Parsing 129 files × ~62000 events each in pure Python was the bottleneck (the
serial login-node attempt hadn't finished one file in 90 s). We moved it to a
**SLURM job in the eval container** (compute nodes reach wandb through the
container) with **multiprocessing across 288 CPUs**:
- `tb_to_wandb_mp.py` + `_push_tb_wandb.sbatch` (job `2577691`): parsed all 129
  files in **~47 s** (vs stuck); each main run = ~42M datapoints, **673/682
  unique keys** (training scalars + 128 ranks × 5 memory/timing curves), uploaded
  in ~23 min/run.

### Per-rank memory on one plot
To get **128 dense + 128 moe on a single chart** (each rank had been a separate
metric key → a separate panel), we logged each rank as its **own wandb run**
sharing a metric name, grouped by model — so one default panel overlays all 256:
- `mem_to_wandb_runs.py` + `_push_mem_runs.sbatch` (job `2578121`): **256 runs**
  (128 dense + 128 moe) in project **`apertus-1b-climbmix-mem`**, uploaded **32-way
  in parallel** (independent runs → parallel upload), ~256 runs in a few minutes.

Open `apertus-1b-climbmix-mem` → the `max_reserved_MB` panel shows all 256 lines;
group-by-`group` colors dense vs moe, grouping-off shows individual rank lines.

---

## 9. Repository cleanup

Two commits on branch `multimodality/moe-output-head`:
1. **Snapshot + docs** — committed all previously-untracked tooling (`hf_export/`,
   `retokenize/`, the 1B launchers), added this `JOURNAL.md` and the module
   `README.md`, fixed stale script names in `CONVERSION.md`.
2. **Remove redundant files** — 9 one-off/superseded scripts (no-reservation
   dual-submit tactic + controller, the 60k-resume one-off, the 300M-era
   hf_export job scripts, the retokenize bench/partial scripts). Done as a second
   commit so every removed file remains recoverable from commit 1.

`submit-apertus-300m.sh` (production dense reference) was deliberately left
untouched throughout.

---

## Key artifacts

| Thing | Where |
|-------|-------|
| Re-tokenized ClimbMix | `…/datasets/climbmix_apertus_full/*.{bin,idx}` (32.74B tok) |
| Dense 1B run | job `2572441`, wandb `apertus-1b-climbmix` |
| MoE 1B run (EP=2) | job `2572498`, wandb `apertus-1b-climbmix` |
| MoE 60k resume | job `2576756` (verified faithful) |
| Per-rank memory | wandb `apertus-1b-climbmix-mem` (256 runs) |
| TB→wandb exporters | `tb_to_wandb_mp.py`, `mem_to_wandb_runs.py` (+ sbatch) on scratch |
| HF conversion | `hf_export/` (validated 2026-06-15) |
