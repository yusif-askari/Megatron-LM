# Project Journal — Multimodal MoE Output Head for Apertus-1.5

The full story behind `multimodal_moe_head/`: the head design, the experiment
matrix across 300M→1B→8B, the engineering investigations (memory fragmentation,
EP=1 vs EP=2, routing collapse, checkpointing), the data pipeline, the
training/eval/conversion campaigns, and the observability tooling. For the
reference description see [`README.md`](README.md); for the checkpoint→HF
procedure see [`hf_export/CONVERSION.md`](hf_export/CONVERSION.md).

- **Platform:** CSCS Clariden, GH200 / aarch64, Megatron-LM (SwissAI fork), Apertus-1.5.
- **Account / reservation:** `infra01` / `SD-69241-apertus-1-5-0`.
- **Always set** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (see §4.2).

### Commit timeline (branch `multimodality/moe-output-head`)
| Date | Commit | What |
|------|--------|------|
| 2026-06-02 | `a3b694540` | The head + EP=1/EP=2 + Megatron wiring + tests (3723 LOC) |
| 2026-06-10 | `eaf294b07` | Real-data 1:1 modality interleaving, learned-router metrics, per-rank timing |
| 2026-06-20 | `aa6531b77` | 1B/300M ClimbMix launchers, hf_export, retokenize, README |
| 2026-06-20 | `f13ea453d` | Remove redundant one-off scripts |
| 2026-06-20 | `8f5440f1f` / `aaf5e381d` / this | Project journal (added, then twice expanded) |

---

## Part I — The head in one paragraph

The standard full-vocab LM head is replaced by **two experts** over a split
vocabulary — text `[0, 131072)` (expert 0) and vision/audio `[131072, 266496)`
(expert 1, va_vocab = 135424) — chosen by a learned `Linear(hidden, 2)` **router**
doing **hard top-1 (argmax)** dispatch. Argmax is non-differentiable, so the
router gets **no LM gradient**; it is trained by an **auxiliary cross-entropy**
against the ground-truth modality (derived from the label token-id range) on
*every* token, attached to the autograd graph by `AuxLossAutoScaler` so it never
inflates the reported LM loss. Per-token CE is computed within the chosen
expert's vocab. Two parallel modes: **EP=1** (both experts replicated on every
rank) and **EP=2** (one expert per rank, tokens exchanged by all-to-all). Wired
into the stock trainer via `pretrain_gpt.py` (`add_moe_head_args`,
`_adaptive_gpt_builder`) and `gpt_builders.py` (`moe_gpt_builder`) with no
behavior change to dense training.

---

## Part II — The experiment matrix

Everything that was run, across three model sizes, two head types, three data
regimes, and both EP modes:

| Size | Head | Data | Nodes×GPU | TP/EP | MBS/GBS | Seq | Steps | LR / sched / opt | Purpose |
|------|------|------|-----------|-------|---------|-----|-------|------------------|---------|
| 300M | dense | mock Stage-1 | 8×32 | 1/– | 2/256 | 4096 | 8000 | 3e-4 cos / adam | dense reference (`submit-apertus-300m.sh`, **production, untouched**) |
| 300M | dense | synthetic | 1×2 | 1/1 | 2/16 | 1024 | 100 | 3e-4 cos / adam | standard-head memory/throughput smoke baseline |
| 300M | MoE  | mock Stage-1 | 8×32 | 1/2 | 2/256 | 4096 | 8000 | 3e-4 cos / adam | MoE-head full run |
| 300M | dense/MoE | ClimbMix + vision 1:1 | 7×28 / 2×8 | 1 / EP toggle | 2/224–256 | 4096 | 8000–33000 | 3e-4 cos / adam | ClimbMix dense-vs-MoE |
| 300M | dense | text only | 2×8 | 1/– | 2/256 | 4096 | 4000 | 3e-4 cos / adam | unimodal baseline (resumable) |
| 1B | dense | text only | 7×28 | 1/– | 3/504 | 4096 | 10000 | 1.5e-4 WSD / ademamix | 1B text baseline (auto-requeue) |
| 1B | MoE | text+vision 1:1 | 7×28 | 1/2 | 2/224 | 4096 | 21800 | 1.5e-4 WSD / ademamix | 1B multimodal (~20B tok) |
| **1B** | **dense** | **ClimbMix FULL + vision** | **32×128** | **1/–** | **2/256** | **4096** | **62000** | **1.5e-4 WSD minus_sqrt / ademamix** | **full-corpus dense (1 epoch)** |
| **1B** | **MoE (EP=2)** | **ClimbMix FULL + vision** | **32×128** | **1/2** | **2/256** | **4096** | **62000** | **same** | **full-corpus MoE (1 epoch)** |
| 8B | MoE | mock | 16×64 | 4/2 | 1/16 | 8192 | 50 | 1.1e-4 WSD / ademamix | 8B MoE smoke (scales?) |
| 8B | dense | mock | 4×16 | 2/– | 1/16 | 8192 | 50 | 1.1e-4 WSD / ademamix | 8B dense smoke baseline |
| — | conversion | iter_62000 | 1×1 | — | — | — | — | — | MoE→HF, dense→HF+generate |
| — | data prep | ClimbMix 100 shards | 1×1 (288 CPU) | — | — | — | — | — | GPT-2 → Apertus re-tokenization |

The bolded rows are the headline 1B full-corpus dense-vs-MoE comparison. The
naming evolved `-smoke`→`-mock` (synthetic), `-head`→`-head-stage1` (real data),
with explicit `-dense` / `-moe-head` / `-standard-head` and `-text` / `-climbmix`
suffixes for self-documentation.

---

## Part III — Engineering & validation

### 3.1 Small-scale validation campaign (2 → 16 GPUs)
Before any large run the head was validated on synthetic mock data
(`--moe-mock-multimodal`, ~50/50 text vs vision tokens) across 2/4/8/16 GPUs, in
both EP modes, with per-iteration memory and throughput logging. It builds,
routes, computes per-expert CE, learns the router, and checkpoints (saved at
25/50/75/100 in the 100-iter runs; lm_loss 11.8 → ~0 on the trivial all-text
task). Two test suites grew out of this:
- `tests/test_replicated.py` — EP=1 (7 tests).
- `tests/test_ep2.py` — EP=2 (~20 tests, 930 LOC): expert placement, dispatch
  all-to-all correctness, **both EP ranks reconstruct identical `lm_loss`**,
  EP=2-matches-EP=1 reference, all-text/all-VA → idle expert gets an **all-zero
  grad (not None)**, independent DP micro-batches.

### 3.2 The memory-fragmentation discovery (the big infra win)
At seq=4096 the MoE head's **reserved** memory ballooned to **~21.7 GB** while
**allocated** stayed at ~7.8 GB — pure caching-allocator fragmentation caused by
the head's *dynamic per-expert token counts* (each step the two experts get
different-sized token batches, so tensor shapes churn). Setting
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` collapsed reserved back to
**~8.0 GB** with no throughput cost. This is why every script sets it, and why
it's a project-wide rule.

### 3.3 MoE head vs standard head — memory & throughput
With fragmentation handled, the MoE head is **not** more expensive than dense:
- **Memory:** real peak ~7.8 GB allocated for both; MoE reserved ~8.0 GB.
  EP=2 in the balanced regime is **~1 GB/rank leaner** than EP=1 (each rank holds
  one weight; the text weight alone is `131072 × 4096 × 2B ≈ 1 GB`).
- **Throughput:** ~**22.5k tok/s/gpu** (EP=2, seq 4096, TP=1) — within noise of
  the dense baseline; the all-to-all overhead is negligible.
- **Per-expert asymmetry:** the VA expert (135k-row vocab) is marginally heavier
  than the text expert (131k) — ~+1–2% allocated/reserved on its rank.

### 3.4 EP=1 vs EP=2 mechanics
The router and its decisions are identical across modes (replicated). What differs:
- **EP=1:** every rank runs *both* experts locally on its tokens. Robust,
  collapse-insensitive load, but carries both weights.
- **EP=2:** text on EP-rank 0, VA on EP-rank 1. Dispatch = all-reduce a 2×2
  count matrix, then all-to-all the permuted hidden states (and labels); each
  rank runs only its expert and returns only its logits (not all-to-all'd back —
  different vocab sizes). A reverse all-to-all combines per-token losses so
  **both EP ranks end with identical `lm_loss`/`total_loss`** (required for
  consistent DP backward).
- **Zero-token / NCCL-desync fix:** the local expert is run **unconditionally,
  even on 0 tokens** (`[0,H]→[0,V]`). A routing-dependent branch would fire an
  expert's grad at a different point in backward on different DP replicas,
  reordering the `EXPERT_DATA_PARALLEL_GROUP` reduce-scatter under
  `--overlap-grad-reduce` and deadlocking NCCL (`head.py:369-377`; EP=1 runs both
  experts for the same reason, "No anchors are needed", `head.py:530`).
- **Dist-checkpoint `replica_id` fix** (`experts.py:sharded_state_dict`):
  re-stamp the DP coordinate with the *expert*-data-parallel rank so each expert
  is the sole owner within its group (else "Invalid access pattern").
- **Known note:** per-expert loss gradients are ~2× in EP=2 (gathered via the
  combine all-to-all); `/ ep_size` is the documented production fix.

### 3.5 Routing collapse (an artifact, instrumented for safety)
On **random** mock data, per-token modality is unpredictable, so once teacher
forcing ends the learned router has no signal and **collapses to one expert**
(`pred_va_frac`→0 or 1, accuracy→0.5, router_loss→`ln2≈0.693`, expert frac→1/0).
This is *correct behavior for unlearnable data*, not a bug. Under EP=2 a collapse
also piles all tokens on one rank — its peak spiked **6.5→8.0 GB** (OOM risk at
seq 4096), whereas EP=1's flat load is collapse-insensitive. The fixes are
conceptual: real interleaved data makes modality learnable, and infinite teacher
forcing keeps routing ground-truth-correct. The router metrics exist precisely so
collapse is visible at a glance:
`moe_router_{accuracy,text_recall,va_recall,text_precision,va_precision,confidence}`
and **`moe_router_pred_va_frac`** (the collapse detector), each a `[num, den]`
pair so the DP reduction yields an exact token-weighted global value.

### 3.6 Teacher forcing → always on
Values tried at small scale: **10 → 30 → 70 → 200 → 1000**, then the default
moved to **`1000000000` (always on)**. On a misroute the head clamps the
out-of-range label into the wrong expert's vocab (`(label−text_vocab).clamp(...)`),
training that expert toward a **fabricated target** ("garbage-target gradient")
while the correct expert never sees the token. So turning forcing off can only
hurt the experts; it never helps the router (which trains from the aux loss
regardless — router loss drops `0.693 → ~0.001` in 3 steps). The "anneal off"
wisdom is for soft-gated MoE; it doesn't apply to this hard-argmax head.

---

## Part IV — Data pipeline

### 4.1 ClimbMix re-tokenization
ClimbMix ships GPT-2-tokenized (100 parquet shards, ≈**35.53B GPT-2 tokens**).
`retokenize/retokenize_climbmix.py` re-tokenizes the whole corpus: per-shard
workers (`mp.Pool`, ≤ CPUs−2) read 8000-row parquet batches, `gpt2.batch_decode`
→ text → `apertus.encode(add_special_tokens=False)` → append **EOS=2** per doc →
`IndexedDatasetBuilder` `.bin`/`.idx`; partitions are merged in shard order and
the totals reported. Result:

> **32,739,759,756 Apertus tokens** (≈32.74B, ~122 GB; ~**−7.9%** vs GPT-2) →
> `…/datasets/climbmix_apertus_full/climbmix_apertus_full.{bin,idx}`

`_run_full.sbatch` runs all 100 shards (≈2.5 h on 288 CPUs).

### 4.2 Vision data + 1:1 interleaving
Confirmed **≥15B image tokens** (`Apertus1p5_stage1_tokenized/8B`,
supervisor-approved path; the cluster-wide `MERGED/` symlink had been removed, so
per-dataset `.bin/.idx` are used). `interleaved_modality_data.py` makes each MBS=2
micro-batch **exactly 1 text + 1 vision** (even idx = text, odd = vision), so
modality is perfectly predictable — the antidote to §3.5 collapse.
`--moe-log-router-inputs` logs per-sample modality to verify the 1:1 pattern.

---

## Part V — Training campaign

- **300M text-only (dense):** loss 12.5 → **3.04** (ppl ~20.9) over 4.19B tokens,
  0 NaNs — a clean unimodal baseline.
- **300M dense vs MoE (mock multimodal):** at matched text exposure the text loss
  is a **tie** (~3.04 ppl ~20.8 both); vision loss ~8.0 — confirms the MoE head
  doesn't cost text quality.
- **Generation sanity (300M):** greedy/penalized samples on prompts like *"The
  capital of France is"*, *"Once upon a time…"*, *"2 + 2 ="* produced **repetitive
  loops** for *both* dense and MoE (early training, ppl ~21); repetition penalty
  helped but didn't fix it. No quality gap between heads. The poor generation at
  300M is what motivated the **scale-up to 1B**.
- **1B text-only (dense):** WSD LR, ademamix, qk-layernorm(apex), untied
  embeddings, xIELU; auto-requeue. The recipe baseline for the 1B runs.
- **1B ClimbMix full-corpus (the headline):** 32 nodes/128 GPUs, GBS=256
  (grad-accum 1), seq 4096, ~62000 steps = one epoch over 32.74B tokens. Both
  dense (job `2572441`) and MoE-EP=2 (job `2572498`) completed 62000 steps.
  **62k losses (mean over last 500):**

  | Loss | Dense | MoE | Δ |
  |------|-------|-----|---|
  | text   | 1.818 | 1.824 | +0.006 |
  | vision | 7.296 | **7.274** | **−0.021** |
  | overall| 4.467 | **4.459** | **−0.008** |

  MoE is marginally ahead overall, with the gain concentrated in **vision** — the
  dedicated VA expert learns image tokens slightly better.
- **8B smoke:** the MoE head **builds and trains at 8B** (32 layers, hidden 4096,
  TP=4, EP=2) with no divisibility/build blockers — proving the design scales.

---

## Part VI — Export & inference

### 6.1 Inference-time routing & vocab masking (HF `ApertusMoEForCausalLM`)
At inference (`labels=None`) routing is **pure argmax** — no teacher forcing, no
garbage-target. `modeling_apertus_moe.py` concatenates `[text_head(h) | va_head(h)]`
into a full-vocab logit, then **masks the other expert's range to
`finfo(dtype).min`** per token: text-routed → VA range = −inf; VA-routed → text
range = −inf. So a misrouted token's *true* logit becomes −inf → ≈infinite loss,
which **correctly penalizes routing errors at eval** (detect masking with
`<= finfo.min/2`, not `isfinite`).

### 6.2 The 4-step conversion (validated 2026-06-15)
Reuse the blessed dense backbone mapping; only do head surgery.
1. **`torchdist_2_torch_moe.py`** — torch-dist→merged torch with
   `--expert-model-parallel-size 1` (merges the two experts onto one rank). The
   one subtlety: conversion skips the training dataset-config path that sets
   `base_vocab_size`, so it must **register the MoE args and populate
   `base_vocab_size` from the tokenizer** before building, or the head builds with
   va_vocab=0.
2. **`dehead_torch_ckpt.py`** — pop the 3 head tensors
   (`output_layer.experts.projections.{0,1}.weight`, `output_layer.router.weight`)
   to `head_weights.pt`; insert a **dummy** full-vocab `output_layer.weight`; flip
   stored args to dense — so the stock loader/saver treat it as a normal model.
3. **`convert.py --loader core --saver swissai_hf`** — merged torch → HF backbone
   (+ the dummy `lm_head`).
4. **`finalize_moe_hf.py`** — drop the dummy `lm_head`; add `text_head` / `va_head`
   / `router`; rewrite `config.json` (`model_type: apertus_moe`, `architectures`,
   `text_vocab_size`, `auto_map`); copy `modeling_apertus_moe.py` +
   `configuration_apertus_moe.py` into the checkpoint.

Dense uses the stock pipeline (no steps 1–2/4). Blockers fixed along the way:
inaccessible convert path → `$SCRATCH/Megatron-LM`; EP>1 assertion → pass
`--num-experts 2`; unintended MoE *transformer* → force a dense spec in
`moe_gpt_builder`. Current job scripts: `_convert_1b_moe_62k.sbatch`,
`_gen_1b_dense_62k.sbatch`.

### 6.3 Generation tool
`generate.py` loads the HF checkpoint (`trust_remote_code=True`, bf16) and samples
(`do_sample`, `temperature≈0.8`, `top_p≈0.95`, `repetition_penalty≈1.3`,
`no_repeat_ngram_size=3`) over a prompt list — used for the qualitative
dense-vs-MoE comparison.

---

## Part VII — Evaluation

lm-evaluation-harness (SwissAI fork, branch `old-hellaswag`), `BACKEND=hf`,
`TRANSFORMERS_BRANCH=model/apertus+aimv2-fix`. The **datasets version saga:** the
container ships `datasets` 4.x (dropped `trust_remote_code` → tasks silently load
nothing); `2.21.0` is too old (List-feature dataclass error); **`datasets==3.6.0`**
works (set via `EXTRA_PIPS`). Also dropped `FORCE_SINGLE_GPU` for 1B so eval runs
4-GPU accelerate data-parallel instead of BS=1. Flow: detect ckpt type → convert
Megatron→HF on the fly → `lm_eval` → push via official `update_wandb.py`.

**Dense 1B scores:** PIQA 0.701 · ARC-easy 0.646 · HellaSwag 0.481 (norm) ·
WinoGrande 0.529 · ARC-challenge 0.334 (norm) · MMLU 0.287. (No separate vision
evals; intrinsic `vision_token_loss` is the vision metric.)

---

## Part VIII — Observability

### 8.1 TensorBoard saga
- **Flush bug:** Megatron's async `SummaryWriter` (max_queue 1000, flush_secs 120)
  was flushed only at the end of training, so a clean exit dropped the last
  buffered events — the MoE TB showed only ~60167 of 62000 steps. Fix: flush in
  `save_checkpoint_and_time`. (Checkpoints use a separate fsync'd path — always
  complete.)
- **60k resume:** copied `iter_0060000` to a fresh dir and resumed (job `2576756`,
  separate dirs, nothing overwritten); LR / consumed_samples / grad-norm /
  optimizer state continued exactly, final losses matched to ~4 decimals. All 128
  ranks of the original run finished cleanly — the stop was an incremental-loader
  artifact, not a dead rank.
- **aarch64 pain:** no `--load_fast` (no data-server binary); slow pure-Python
  loading on big files (dense 174 MB, MoE 244 MB + 128×21 MB per-rank ≈ 2.7 GB →
  129 "runs"). Login-node bouncing + blocked inter-node SSH made port-forwarding
  fragile. `truncate_events.py` clipped event files to ≤60000 before we gave up
  on TB.

### 8.2 The wandb migration (the durable fix)
- **Entity/key:** the `.env` key belonged to `solo-driven` (403 on
  `yusif-askari-epfl`); a new key for `yusif-askari-epfl` resolved it.
- **Tensor-encoding gotcha:** a first export found 0 scalars — Megatron writes
  scalars in the **tensor** encoding (`tensor.float_val[0]`), not `simple_value`.
  Fixing the extractor (and skipping the redundant `… vs samples` duplicates)
  recovered everything — the MoE event file *did* hold all 62000 steps,
  reconfirming the 60167 stop as a loader artifact.
- **CPU-parallel SLURM export:** serial pure-Python parsing was the bottleneck
  (login node didn't finish one file in 90 s). Moved into the eval container
  (compute nodes reach wandb through it) with **multiprocessing across 288 CPUs**:
  `tb_to_wandb_mp.py` + `_push_tb_wandb.sbatch` (job `2577691`) parsed all 129
  files in **~47 s**; each main run ≈42M datapoints, **673/682 keys** → project
  **`apertus-1b-climbmix`** (runs `dense`, `moe`).
- **Per-rank memory on one plot:** to overlay **128 dense + 128 moe** on a single
  chart, each rank became its **own run** sharing a metric name, grouped by model
  (`mem_to_wandb_runs.py` + `_push_mem_runs.sbatch`, job `2578121`): **256 runs**
  in **`apertus-1b-climbmix-mem`**, uploaded **32-way in parallel**.

---

## Part IX — Job orchestration & incidents

- **Delayed start + pre-flight checks:** large runs submit with `--begin=now+1h`
  and a pre-flight that verifies the text/vision/tokenizer inputs and **exits
  cleanly (code 0) if anything is missing** rather than crashing a node.
- **Auto-chaining:** train → (convert → eval → wandb-push) wired with SLURM
  `--dependency=afterok:` so the post-training pipeline runs unattended.
- **No-reservation dual-submit tactic:** to grab general nodes if the reservation
  was full, a no-reservation MoE job plus a `moe_switch_controller.sbatch` that
  (on dense completion) cancels the still-queued no-resv job and resubmits on the
  freed reservation nodes. (Both later removed as one-offs once superseded.)
- **Transient FS incident:** a dense job crashed at import with
  `OSError: [Errno 107] ENOTCONN: 'df'` (a transient `/iopsstor` mount hiccup hit
  during an import-time NFS check) → resubmitted on clean nodes, succeeded.
- **Other fixes:** `--lr-wsd-decay-style 1-sqrt` → `minus_sqrt`; `ModuleNotFound`
  after partial rsync → synced `model_provider.py` + the package files home→scratch.

---

## Part X — Repository cleanup

Two commits: a full snapshot of the previously-untracked tooling + this journal +
README, then removal of 9 one-off/superseded scripts (the no-reservation
dual-submit tactic + controller, the 60k-resume one-off, the 300M-era hf_export
job scripts, the retokenize bench/partial scripts) — as a second commit so every
removed file stays recoverable from the snapshot. `submit-apertus-300m.sh`
(production dense reference) was left untouched throughout.

---

## Key artifacts

| Thing | Where |
|-------|-------|
| Re-tokenized ClimbMix | `…/datasets/climbmix_apertus_full/*.{bin,idx}` (32,739,759,756 tok) |
| Dense 1B run | job `2572441`, wandb `apertus-1b-climbmix/dense` |
| MoE 1B run (EP=2) | job `2572498`, wandb `apertus-1b-climbmix/moe` |
| MoE 60k resume (verified faithful) | job `2576756` |
| Per-rank memory overlay | wandb `apertus-1b-climbmix-mem` (256 runs) |
| TB→wandb exporters | `tb_to_wandb_mp.py`, `mem_to_wandb_runs.py` (+ sbatch), on scratch |
| HF conversion | `hf_export/` (validated 2026-06-15) |
| Tests | `tests/test_replicated.py` (EP=1), `tests/test_ep2.py` (EP=2, 930 LOC) |
