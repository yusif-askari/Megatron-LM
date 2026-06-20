# Project Journal — Multimodal MoE Output Head for Apertus-1.5

A narrative record of the work behind `multimodal_moe_head/`: the design, the
small-scale validation campaign, the modality-collapse experiments, the EP=1 vs
EP=2 behavior, the training runs, the dead-ends, the fixes, and the
eval/visualization tooling. For the reference description see
[`README.md`](README.md); for the checkpoint→HF procedure see
[`hf_export/CONVERSION.md`](hf_export/CONVERSION.md).

- **Platform:** CSCS Clariden, GH200 / aarch64, Megatron-LM (SwissAI fork), Apertus-1.5.
- **Account / reservation:** `infra01` / `SD-69241-apertus-1-5-0`.
- **Always set** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for training
  (the head's dynamic per-expert token counts fragment the caching allocator).

### Commit timeline (branch `multimodality/moe-output-head`)
| Date | Commit | What |
|------|--------|------|
| 2026-06-02 | `a3b694540` | The head + EP=1/EP=2 + Megatron wiring + tests (3723 LOC) |
| 2026-06-10 | `eaf294b07` | Real-data 1:1 modality interleaving, learned-router metrics, per-rank timing |
| 2026-06-20 | `aa6531b77` | 1B/300M ClimbMix launchers, hf_export, retokenize, README |
| 2026-06-20 | `f13ea453d` | Remove redundant one-off scripts |
| 2026-06-20 | `8f5440f1f` → this file | Project journal |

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
the ground-truth modality, derived from each label's token-id range
(`modality_target = (labels >= text_vocab_size).long()`) and computed for *every*
token regardless of dispatch. That aux loss also backprops into the backbone,
pushing hidden states to be modality-separable.

The aux loss is attached to the graph by `AuxLossAutoScaler`
(`moe_gpt_model.py`): a custom autograd `Function` that returns the LM loss
unchanged in forward and fires `router_loss.backward(1.0)` in backward — so the
router trains **without inflating the reported LM-loss scalar** (mirrors
Megatron's `MTPLossAutoScaler`). The head supports an *optional* load-balance
penalty (`head.py:78`) but it is **left off**: routing every token to one expert
is not a failure if the routing is *correct* — see §5.

### Router-quality metrics (collapse instrumentation)
`moe_gpt_model.py` logs, every step, the behavior of the **learned router**
(argmax of its own logits) vs the ground-truth modality — *always*, including
during teacher forcing, so we see what the router *would* do if deployed. Each is
a `[numerator, denominator]` pair so the data-parallel reduction in `training.py`
(`Σnum / Σden`) gives an exact token-weighted global value:

- `moe_router_accuracy` — overall (text+VA correct) / valid tokens.
- `moe_router_text_recall` / `moe_router_va_recall` — P(routed right | true modality).
- `moe_router_text_precision` / `moe_router_va_precision` — P(true modality | routed there).
- **`moe_router_pred_va_frac`** — fraction the router *would* send to VA. **The
  collapse detector:** →0 means "everything to text", →1 means "everything to
  VA", ≈0.5 is healthy.
- `moe_router_confidence` — mean `max(softmax(router_logits))`.
- `moe_expert0_frac` / `moe_expert1_frac` — actual dispatch load per expert.

### Integration without forking core training
- `pretrain_gpt.py` — `add_moe_head_args()` (`--moe-output-head`,
  `--moe-router-loss-coeff`, `--moe-teacher-force-steps`, `--moe-mock-multimodal`,
  `--moe-head-log-memory`, `--moe-interleave-modality-data` +
  `--moe-text/vision-data-path`, `--moe-log-router-inputs`) and
  `_adaptive_gpt_builder()` (picks `moe_gpt_builder` when the flag is set).
- `gpt_builders.py` — `moe_gpt_builder()` builds an `MoEGPTModel`; it forces a
  *dense* transformer spec when `--num-experts` is set (that flag only exists to
  satisfy Megatron's EP>1 validation and create the expert process groups).

`MoEGPTModel` returns the `[b, s]` per-token loss `loss_func` already expects, so
the training loop is otherwise unchanged.

---

## 2. The small-scale validation campaign (the heart of the early work)

Before any large run, the head was validated on **2 → 16 GPUs** with synthetic
mock data (`--moe-mock-multimodal`, MBS=2, GBS=16, seq=1024, ~50/50 random text
vs vision/audio tokens). The explicit goals were: (1) does it build, route,
compute per-expert CE, learn the router, and checkpoint; (2) **measure
per-iteration memory and throughput** of the MoE head vs the standard head, for
both EP modes.

Configurations exercised (mock data, seq=1024 unless noted):

| GPUs | Parallelism | Result |
|------|-------------|--------|
| 1–2  | EP=1 (replicated) | builds, full forward/backward, 7/7 replicated tests pass |
| 2    | EP=2 | 100 iters, lm_loss 11.8→~0, checkpoints at 25/50/75/100 |
| 4    | EP=2, TP=1 | both experts active while teacher-forced, **collapse after the cutoff** (see §4–5) |
| 8    | EP=2, TP=2 | passes; memory advantage small at this split |
| 16   | EP=2, TP=4 | passes; balanced EP=2 ~6.5 GB vs EP=1 ~7.5 GB |
| 4    | EP=2, seq=4096 | **OOM risk when the router collapsed** (one expert took all tokens) |

The test suite that grew out of this:
- `tests/test_replicated.py` — EP=1 path (7 tests: shapes, teacher-forced
  partition, per-expert CE matches hand-rolled reference, router CE, backward
  grads populated, inference argmax, loss mask).
- `tests/test_ep2.py` — EP=2 path (~20 tests, 930 LOC): construction/placement
  (text on EP-rank 0, VA on EP-rank 1), dispatch all-to-all routes the right
  tokens, **both EP ranks reconstruct identical `lm_loss`/`total_loss`**,
  loss matches an EP=1 reference, all-text / all-VA batches → the idle expert
  gets an **all-zero grad (not None)**, DP replicas process independent
  micro-batches, full 4-rank dispatch/combine/backward.

Bugs found and fixed during this campaign (beyond the head itself):
- Replicated launcher not reading env `RANK`/`WORLD_SIZE`; GPU not selected
  (`torch.cuda.set_device(local_rank)`) before `init_process_group`.
- Dist-checkpoint `replica_id` mismatch under EP=2 (see §6).
- EP=2 NCCL desync / deadlock on zero-token experts (see §6).
- Fork bug: `args.tokens_so_far` uninitialized → dropped `--log-progress`.

---

## 3. Teacher forcing — why it ended up "always on"

`teacher_force_steps` controls how long tokens are dispatched by ground-truth
modality instead of the router's argmax (`head.py:319`). Values tried at small
scale ranged **10 → 30 → 70 → 200 → 1000**, and the default ultimately moved to
**`1000000000` (effectively infinite, always on)**.

Two observations from the small-node runs grounded this:
- The router learns fast and independently of dispatch: on all-text mock, the
  router loss dropped from `ln(2) ≈ 0.693` (random) to ~**0.001 within 3 steps**,
  confirming the `AuxLossAutoScaler` backward path is live. Under teacher forcing
  `moe_router_accuracy` reads 1.0 only when the *learned* router already agrees;
  the metric measures the learned router, not the forced dispatch.
- Turning teacher forcing **off** can only hurt the experts, because of the
  **garbage-target gradient** on a misroute.

### The garbage-target gradient
When the learned router sends a token to the wrong expert, the head clamps the
out-of-range label into that expert's vocab (`head.py`, EP=1 `_fill_losses`
~L463–476; EP=2 `_fill_losses_ep2` ~L496–568):

```python
text_labels_safe = text_labels_full.clamp(0, text_vocab_size - 1)
va_labels_safe   = (va_labels_full - text_vocab_size).clamp(0, va_vocab_size - 1)
```

A misrouted **text** token (label `< text_vocab`) sent to the VA expert clamps to
**VA token 0**; a misrouted **VA** token sent to the text expert clamps to the
**last text token**. The wrong expert is trained toward a *fabricated* target
(gradient `softmax(logits) − onehot(clamped_target)` — pure corruption) while the
**correct expert never sees the token**. So with forcing off, the model
effectively only learns from tokens it *already* routes correctly.

Crucially this does **not** change router training (the router learns from the aux
loss on every token regardless). The "anneal teacher forcing off" wisdom applies
to **soft-gated** MoE, where the gate gets LM gradient and must co-adapt — not to
this hard-argmax head. The only thing given up by staying on is that the training
loss won't reflect the LM cost of rare real misroutes (mostly at text↔image
boundaries), recoverable at inference (`labels=None` → real argmax) and already
visible in the router-accuracy metric.

---

## 4. Modality collapse — what we saw, and what it actually means

On the **random 50/50 mock** data, the per-token modality is, by construction,
**unpredictable from context**. So once teacher forcing ended (e.g. at step 30 in
a `teacher_force_steps=30` run), the learned router had **no learnable signal**
and **collapsed to a single expert**:

- `moe_router_pred_va_frac` jumped to ~0 or ~1 (everything to one expert).
- `moe_router_accuracy` settled at **~0.50** (chance).
- `moe_router_loss` settled at **`ln(2) ≈ 0.693`** (random two-way CE).
- `moe_expert{0,1}_frac` went from ~0.5/0.5 (teacher-forced) to 1/0 (and flipped
  randomly step to step).

This is **expected and correct behavior for unlearnable data** — not a bug, and
not a sign the head is broken. The fix was conceptual, not code:
1. Real Stage-1 data (and the 1-text+1-vision interleaving, §7) makes modality
   perfectly predictable, so the router does *not* collapse.
2. Keep `teacher_force_steps` infinite, so routing stays ground-truth-correct the
   whole run (clean memory profile, **no collapse artifact**).
3. **No load-balance loss** was added: a router that (correctly) routes a
   text-only batch entirely to the text expert is right, not collapsed. Forcing
   a 50/50 load with a balance penalty would be *wrong* for modality routing.

The `pred_va_frac` / recall / precision metrics exist precisely so this collapse
is observable at a glance during any real run.

---

## 5. The EP=1 vs EP=2 difference under collapse

The router and its decisions are **identical** across EP modes (the router is
replicated; same logits, same argmax). What differs is **where the experts live
and how a collapse loads the hardware**:

- **EP=1 (replicated):** every rank holds *both* experts and runs every token
  through both projections locally. A routing collapse **does not change a rank's
  load** — it always does the full work — so the memory/throughput profile is
  flat and collapse-insensitive. Cost: each rank carries both weight matrices.
- **EP=2 (one expert per rank):** text expert on EP-rank 0, VA on EP-rank 1;
  tokens move by all-to-all (§6). In the **balanced** regime each rank holds one
  weight and processes ~half the pooled tokens, so EP=2 is **~1 GB leaner than
  EP=1** (≈6.5 GB vs ≈7.5 GB for the 300M case; the text weight alone is
  `131072 × 4096 × 2B ≈ 1 GB`). But when the router **collapses**, *all* tokens
  pile onto one rank's single expert: that rank's peak spiked **6.5 GB → ~8.0 GB**
  and throughput dropped noticeably, while the other rank went idle. At seq=4096
  this collapse-driven imbalance was enough to **risk OOM**.

So the practical takeaway: **EP=2's collapse "memory spike" is an artifact of the
random mock + teacher-forcing cutoff**, not of real training. With teacher
forcing left on and real interleaved data, EP=2 stays balanced and simply enjoys
the ~1 GB/rank saving. EP=1 is the safer default; EP=2 is the memory-efficient
production choice once routing is known to be stable.

---

## 6. EP=2 engineering details

- **Dispatch:** ranks exchange a 2×2 token-count matrix (all-reduce), then
  all-to-all the permuted hidden states (and labels) so each expert receives all
  of its modality's tokens (`head.py` `_ep2_exchange_splits`, `_megatron_all_to_all`).
- **Local logits only:** EP-rank 0 returns `text_logits` (VA `None`), EP-rank 1
  the opposite. The logits are **not** all-to-all'd back because the two experts
  have different vocab sizes (`head.py:29-33`).
- **Loss combine:** each rank computes its expert's per-token CE, then a reverse
  all-to-all returns losses to the originating ranks, scattered back to original
  positions. **Both EP ranks end up with identical `lm_loss`/`total_loss`**, which
  is required for consistent backward across the DP dimension.
- **Zero-token / NCCL-desync fix:** the local expert is run **unconditionally,
  even on 0 tokens** (`[0,H]→[0,V]`). A routing-dependent branch would make an
  expert's grad fire at a different point in backward on different DP replicas,
  reordering the `EXPERT_DATA_PARALLEL_GROUP` reduce-scatter under
  `--overlap-grad-reduce` and deadlocking NCCL (`head.py:369-377`). The idle
  expert thus gets an all-zero grad, never `None`. (The EP=1 path runs both
  experts unconditionally for the same reason — `head.py:339-343, 530`: "No
  anchors are needed.")
- **Dist-checkpoint `replica_id` fix** (`experts.py:sharded_state_dict`): under
  EP=2 a VA expert lives only on EP-rank 1, so Megatron's default DP-rank stamp
  yields an invalid `replica_id` ("Invalid access pattern"). We re-stamp the DP
  coordinate with the *expert*-data-parallel rank so each expert is the sole
  owner within its group.
- **Known note:** per-expert loss gradients are ~2× larger in EP=2 (gathered via
  the combine all-to-all); a `/ ep_size` normalization is the documented fix for
  production optimizer steps. (Tests don't step the optimizer, so it didn't bite
  there.)

---

## 7. Data

### ClimbMix re-tokenization
ClimbMix ships GPT-2-tokenized (100 parquet shards, ≈**35.53B GPT-2 tokens**). We
re-tokenized the **entire** corpus with the Apertus tokenizer (`retokenize/`:
GPT-2 decode → Apertus encode → append EOS=2):

> **32,739,759,756 Apertus tokens** (≈32.74B, ~122 GB) →
> `…/datasets/climbmix_apertus_full/climbmix_apertus_full.{bin,idx}`

`_run_full.sbatch` runs all 100 shards. (Earlier `_run.sbatch` did a 56-shard
≈15.2B partial and `_bench.sbatch` a throughput benchmark — both later removed.)

### Vision data + interleaving
Confirmed **≥15B image tokens** available. For MoE training, text and vision are
combined by **1-text + 1-vision micro-batch interleaving**
(`interleaved_modality_data.py`): with MBS=2, Megatron's sampler hands each rank a
contiguous `[2k, 2k+1]` slice, so every micro-batch is exactly one text + one
vision sample (and modality is therefore perfectly learnable — the antidote to
the §4 collapse). `--moe-log-router-inputs` logs per-sample modality for the
first N micro-batches to verify the 1:1 pattern. `mock_multimodal_data.py`
provides the synthetic batches used in §2.

---

## 8. 300M runs — and why we moved to 1B

We trained 300M dense and MoE ClimbMix models end-to-end (integration, EP=2
checkpointing, teacher-forcing logic all worked). Text-generation samples ("The
capital of France is …", with and without repetition penalty) and the 62k loss
comparison were **underwhelming at 300M**, so we scaled to 1B.

---

## 9. The 1B ClimbMix runs (current Stage-1)

**Architecture (1B):** 16 layers, hidden 2048, FFN 12288, 32 heads, GQA 8 KV
heads, QK-layernorm (apex), untied embeddings, xIELU, RoPE.
**Optimizer/schedule:** AdEMAMix, WSD LR (`lr=1.5e-4`, warmup 2000,
`--lr-wsd-decay-style minus_sqrt`).

**Parallelism / batch:** 32 nodes × 4 GPUs = **128 GPUs**, DP=128. GBS multiple of
MBS×DP=256 → **GBS=256, grad-accum=1**. Text tokens/step = (GBS/2)×4096 =
**524288**. One epoch ≈ **62000 steps**. (Node count was iterated 16 → 32 with
GBS/grad-accum/steps updated.) The dense and MoE launchers are two
explicitly-named files differing only by the `USE_MOE_HEAD` default.

**Both runs completed 62000 steps:** dense job `2572441`, MoE (EP=2) job `2572498`.

### 62k loss comparison (MoE marginally better)
| Loss | Dense | MoE |
|------|-------|-----|
| vision  | 7.296 | **7.274** |
| text    | ~tie  | ~tie |
| overall | 4.467 | **4.459** |

---

## 10. Checkpoint → HF → eval

### Conversion (EP=2 MoE → HF `ApertusMoEForCausalLM`)
Reuse the blessed backbone mapping (`saver_swissai_hf`); only do head surgery.
Four steps (detail in `CONVERSION.md`), **validated 2026-06-15** on the EP=2
iter-8000 checkpoint:
1. `torchdist_2_torch_moe.py` — torch-dist → merged torch with
   `--expert-model-parallel-size 1` (merges the experts onto one rank); needs
   `extra_args_provider=add_moe_head_args` + `base_vocab_size` populated first.
2. `dehead_torch_ckpt.py` — pop the three head tensors
   (`output_layer.experts.projections.{0,1}.weight`, `output_layer.router.weight`)
   to `head_weights.pt`, insert a dummy `output_layer.weight`, flip stored args to
   dense so the stock loader/saver run.
3. `convert.py --loader core --saver swissai_hf` — merged torch → HF backbone.
4. `finalize_moe_hf.py` — drop the dummy `lm_head`; add `text_head` / `va_head` /
   `router`; rewrite `config.json` (`model_type: apertus_moe`, `auto_map`); copy
   `modeling_apertus_moe.py` + `configuration_apertus_moe.py`.

Routing discriminates correctly post-conversion; each token is masked to one
expert's vocab range (masked half = `finfo(dtype).min`; detect with
`<= finfo.min/2`, **not** `isfinite`). A misrouted token gets `-inf` on its true
token, correctly penalizing routing errors. Dense uses the stock pipeline (no
steps 1–2/4). Current job scripts: `_convert_1b_moe_62k.sbatch`,
`_gen_1b_dense_62k.sbatch`.

### Evaluation (lm-evaluation-harness)
SwissAI fork, branch `old-hellaswag`, `BACKEND=hf`,
`TRANSFORMERS_BRANCH=model/apertus+aimv2-fix`. The container ships `datasets` 4.x
(dropped `trust_remote_code`); `2.21.0` too old; **`datasets==3.6.0`** works. For
1B we dropped `FORCE_SINGLE_GPU` → 4-GPU accelerate data-parallel.

**Dense 1B scores:** PIQA 0.701 · ARC-easy 0.646 · HellaSwag 0.481 (norm) ·
WinoGrande 0.529 · ARC-challenge 0.334 (norm) · MMLU 0.287. No separate vision
evals are configured; the intrinsic `vision_token_loss` is the vision metric.

---

## 11. The TensorBoard saga

- **Flush bug:** Megatron's async `SummaryWriter` (`max_queue` 1000,
  `flush_secs` 120) was flushed only once at the end of training, so a clean exit
  dropped the last buffered events — the MoE TB showed only ~60167 of 62000
  steps. Fix: flush the TB writer in `save_checkpoint_and_time`. (Checkpoints use
  a separate synchronous fsync'd path and were always complete.)
- **60k resume:** copied `iter_0060000` to a fresh dir and resumed (job `2576756`,
  into separate dirs so nothing was overwritten); verified LR, `consumed_samples`,
  grad-norm, optimizer state continued exactly and final losses matched the
  original to ~4 decimals. Confirmed **all 128 ranks of the original MoE run
  finished cleanly** — the random TB stop was an incremental-loader artifact, not
  a dead rank.
- **aarch64 pain:** no `--load_fast` (no data-server binary); the pure-Python
  loader is slow on large files (dense 174 MB, MoE 244 MB main + 128 × 21 MB
  per-rank memory ≈ 2.7 GB/run → 129 "runs": 1 main + 128 per-rank for 32×4).
  Login-node bouncing + blocked inter-node SSH made port-forwarding fragile. We
  truncated event files to ≤60000 (`truncate_events.py`) before deciding TB
  wasn't worth it.

---

## 12. Everything in wandb (the durable fix)

Exported all TB data to wandb (entity **`yusif-askari-epfl`**; an earlier key
belonged to `solo-driven` and 403'd, so a new key was made).

- **Tensor-encoding gotcha:** a first export found 0 scalars — Megatron writes
  scalars in the **tensor** encoding (`tensor.float_val[0]`), not `simple_value`.
  After fixing the extractor (and skipping the redundant `… vs samples`
  duplicates), both runs uploaded fully — the MoE event file *did* contain all
  62000 steps, reconfirming the 60167 stop was a TB-loader artifact.
- **CPU-parallel SLURM export:** pure-Python serial parsing was the bottleneck
  (login-node attempt didn't finish one file in 90 s). Moved to a SLURM job in
  the eval container (compute nodes reach wandb through the container) with
  **multiprocessing across 288 CPUs**: `tb_to_wandb_mp.py` + `_push_tb_wandb.sbatch`
  (job `2577691`) parsed all 129 files in **~47 s**; each main run ≈42M
  datapoints, **673/682 keys** (training scalars + 128 ranks × 5 memory/timing),
  → project **`apertus-1b-climbmix`** (runs `dense`, `moe`).
- **Per-rank memory on one plot:** to overlay **128 dense + 128 moe** on a single
  chart, each rank became its **own run** sharing a metric name, grouped by model
  (`mem_to_wandb_runs.py` + `_push_mem_runs.sbatch`, job `2578121`): **256 runs**
  in project **`apertus-1b-climbmix-mem`**, uploaded **32-way in parallel**. Open
  `max_reserved_MB` → all 256 lines; group-by-`group` colors dense vs moe.

---

## 13. Repository cleanup

Two commits: a full snapshot of the previously-untracked tooling + this journal +
README, then removal of 9 one-off/superseded scripts (the no-reservation
dual-submit tactic + controller, the 60k-resume one-off, the 300M-era hf_export
job scripts, the retokenize bench/partial scripts) — done as a second commit so
every removed file stays recoverable from the snapshot.
`submit-apertus-300m.sh` (production dense reference) was left untouched throughout.

---

## Key artifacts

| Thing | Where |
|-------|-------|
| Re-tokenized ClimbMix | `…/datasets/climbmix_apertus_full/*.{bin,idx}` (32.74B tok) |
| Dense 1B run | job `2572441`, wandb `apertus-1b-climbmix/dense` |
| MoE 1B run (EP=2) | job `2572498`, wandb `apertus-1b-climbmix/moe` |
| MoE 60k resume (verified faithful) | job `2576756` |
| Per-rank memory overlay | wandb `apertus-1b-climbmix-mem` (256 runs) |
| TB→wandb exporters | `tb_to_wandb_mp.py`, `mem_to_wandb_runs.py` (+ sbatch), on scratch |
| HF conversion | `hf_export/` (validated 2026-06-15) |
| Tests | `tests/test_replicated.py` (EP=1), `tests/test_ep2.py` (EP=2, 930 LOC) |
