#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=11:59:00
#SBATCH --job-name=moe-head-smoke
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --signal=SIGUSR2@600
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

echo "START TIME: $(date)"

################ Run config ################
# Set USE_MOE_HEAD=false to run an identical baseline with the standard head
# (same interleaved real data) for side-by-side memory/throughput comparison.
# Overridable: sbatch --export=ALL,USE_MOE_HEAD=false ...
USE_MOE_HEAD=${USE_MOE_HEAD:-true}

# CUDA caching-allocator mode. The MoE head has data-dependent per-expert token
# counts (variable activation shapes each step), which fragments the allocator
# and inflates reserved memory. expandable_segments lets the allocator grow one
# segment instead of hoarding many fixed blocks, cutting that fragmentation.
# Overridable: sbatch --export=ALL,EXPANDABLE_SEGMENTS=false ...
EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"   # no-op
fi

# Tokens per batch: 256 * 4096 = 1,048,576. With MBS=2 every micro-batch is
# exactly 1 text sample + 1 vision sample (see --moe-interleave-modality-data).
MBS=2
GBS=${GBS:-256}            # overridable for short validation runs
SEQ_LEN=${SEQ_LEN:-4096}   # overridable: sbatch --export=ALL,SEQ_LEN=8192 ...

# Diagnostic: log the per-sequence modality of the first N micro-batches each
# rank receives (0 = off). Set >0 to verify the 1-text + 1-vision interleaving.
MOE_LOG_ROUTER_INPUTS=${MOE_LOG_ROUTER_INPUTS:-0}

# Parallelism (overridable: sbatch --export=ALL,TP=2,EP=2 ...). PP=CP=1.
# EP=1 -> replicated head (both experts on every rank, no all-to-all).
# EP>1 -> one expert per EP rank; needs --num-experts EP for Megatron validation.
# DP (data parallel) = world_size / TP; expert-DP = DP / EP.
TP=${TP:-1}
EP=${EP:-2}

# Standard-head (dense) baseline: force EP=1 (no expert parallelism, no
# --num-experts, so the transformer FFN stays dense) and tag the run "dense".
# MoE head: tag the run with its EP size. HEAD_TAG keeps the three runs
# (ep2 / ep1 / dense) in distinct, self-describing output dirs.
if [ "$USE_MOE_HEAD" = true ]; then
    HEAD_TAG=ep${EP}
else
    EP=1
    HEAD_TAG=dense
fi

# 8000 iters * ~1M tokens ~= 8.39B tokens total.
TRAINING_STEPS=${TRAINING_STEPS:-8000}   # overridable for short validation runs
CHECKPOINT_STEPS=1000

# Teacher-force ground-truth routing for this many steps so the experts warm up
# on correctly-routed tokens, then hand over to the learned router. Real Stage-1
# data has genuinely separable modalities (text ids < base_vocab, vision ids >=
# base_vocab), so the router learns quickly; a short warmup is plenty.
# Overridable: sbatch --export=ALL,TEACHER_FORCE_STEPS=0 ...
TEACHER_FORCE_STEPS=${TEACHER_FORCE_STEPS:-1000000000}

################ Real Stage-1 data ################
# Two modality roots. We discover every (.bin,.idx) prefix under each, build a
# TEXT blend and a VISION blend independently, then interleave them 1:1 so each
# MBS=2 micro-batch is one text + one vision sample. Audio is ignored for now.
TEXT_DATA_DIR=/iopsstor/scratch/cscs/ahuang/apertus_dataset/prepare-70b/text_stage_1
# emu3p5 Stage-1 vision set (26 valid .bin/.idx prefixes). These are ~pure image:
# >94% of tokens are visual-codebook ids (>= ~131272); the small remainder is
# per-image structure (<s>/</s> + an "H*W" resolution header in digit/'*' text
# tokens), NOT natural-language captions. This is the live target of the old
# (dangling) prepare-70b/vision_stage_1/root symlinks. Phase-matches text_stage_1.
VISION_DATA_DIR=/capstor/store/cscs/swissai/infra01/vision-datasets/Apertus1p5_stage1_tokenized/8B
# Dedicated cache for the interleaved two-blend setup. Kept SEPARATE from the
# shared production cache (.../datasets/cache) so stale/foreign GPTDataset and
# BlendedDataset index files from other runs can't be mismatched into this run
# (which manifests as out-of-bounds document indices during data loading).
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_moe_interleave

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml

MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

if [ "$USE_MOE_HEAD" = true ]; then
    PROJECT_NAME=moe-head-smoke
else
    PROJECT_NAME=moe-head-baseline-smoke
fi

# Self-describing experiment name: <project>-<N>nodes-tp<TP>-<head>-seq<SEQ_LEN>-mbs<MBS>
# where <head> is ep2 / ep1 (MoE head) or dense (standard head).
EXP_NAME=${PROJECT_NAME}-${SLURM_NNODES}nodes-tp${TP}-${HEAD_TAG}-seq${SEQ_LEN}-mbs${MBS}
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=$EXP_DIR/checkpoints
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
METADATA_DIR=$EXP_DIR/metadata
# Every run gets its own self-describing leaf under tb_runs/ (siblings, never
# nested). EXP_NAME already encodes nodes/tp/ep/seq/mbs; the TB leaf adds the
# alloc tag + job id. Point `tensorboard --logdir $LOGGING_DIR/tb_runs` here.
RUN_NAME=${EXP_NAME}-${ALLOC_TAG}-job${SLURM_JOB_ID}
TENSORBOARD_DIR=$LOGGING_DIR/tb_runs/$RUN_NAME

export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/SLURM_GPUS_PER_NODE))
export HF_HUB_OFFLINE=1

TORCH_INDUCTOR_CACHE_DIR=/tmp/.torch_inductor
TRITON_HOME_DIR=/tmp/.triton
PYTHON_CACHE_DIR=/tmp/.python_cache

export TRITON_HOME=$TRITON_HOME_DIR
export TRITON_CACHE_DIR=$TRITON_HOME_DIR/cache

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=8972
export WORLD_SIZE=$SLURM_NPROCS

ulimit -c 0

mkdir -p $CKPT_DIR $PROJECT_DIR $DEBUG_DIR $LOGGING_DIR $METADATA_DIR $TENSORBOARD_DIR $DATASET_CACHE_DIR

cd $MEGATRON_LM_DIR
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH

############################
# Discover dataset prefixes per modality
############################
discover_prefixes() {
    # $1 = root dir. Print every valid (.bin + .idx) prefix beneath it, sorted.
    find -L "$1" -name '*.bin' |
        sed 's/\.bin$//' |
        sort |
        while read -r p; do
            if [ -e "${p}.bin" ] && [ -e "${p}.idx" ]; then
                printf '%s\n' "$p"
            else
                echo "[$(date)] Skipping broken dataset prefix: $p" >&2
            fi
        done
}

mapfile -t TEXT_PATH_LIST   < <(discover_prefixes "$TEXT_DATA_DIR")
mapfile -t VISION_PATH_LIST < <(discover_prefixes "$VISION_DATA_DIR")

if [ ${#TEXT_PATH_LIST[@]} -eq 0 ]; then
    echo "[$(date)] ERROR: No valid text dataset prefixes under $TEXT_DATA_DIR"; exit 1
fi
if [ ${#VISION_PATH_LIST[@]} -eq 0 ]; then
    echo "[$(date)] ERROR: No valid vision dataset prefixes under $VISION_DATA_DIR"; exit 1
fi
printf '%s\n' "${TEXT_PATH_LIST[@]}"   > "$METADATA_DIR/text_data_path_list.txt"
printf '%s\n' "${VISION_PATH_LIST[@]}" > "$METADATA_DIR/vision_data_path_list.txt"
echo "[$(date)] discovered ${#TEXT_PATH_LIST[@]} text + ${#VISION_PATH_LIST[@]} vision dataset prefixes"

#### Megatron Args ####

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
    --log-params-norm
)

# 300M Architecture — identical to production script
NETWORK_SIZE_ARGS=(
    --num-layers 12
    --hidden-size 1024
    --ffn-hidden-size 4096
    --num-attention-heads 16
    --group-query-attention
    --num-query-groups 4
    --max-position-embeddings $SEQ_LEN
    --position-embedding-type rope
    --rotary-base 500000
    --use-rope-scaling
    --rope-scaling-factor 32
    --make-vocab-size-divisible-by 128
    --normalization RMSNorm
    --xielu
)

LOGGING_ARGS=(
    --log-throughput
    # NOTE: --log-progress omitted. In this fork compute_throughputs_and_append_to_
    # progress_log reads args.tokens_so_far, which is only set when loading a
    # checkpoint (training.py:1352). Training from scratch + --save + --log-progress
    # crashes at the first save with AttributeError. Unrelated to the MoE head.
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --no-log-loss-scale-to-tensorboard
    --log-memory-to-tensorboard   # peak allocated/reserved per step
    --timing-log-level 2          # per-op timing breakdown
)

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

TRAINING_ARGS=(
    --micro-batch-size $MBS
    --global-batch-size $GBS
    --train-iters $TRAINING_STEPS
    --log-interval 1
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --manual-gc
    --manual-gc-interval 5000
    --exit-signal-handler
    --eval-interval 10000000
    --eval-iters 0
    # trigger-path defaults to /dev/null, so the end-of-training
    # Path(args.exit_trigger='/dev/null/exit').touch() fails with
    # NotADirectoryError after training completes. Point it at a writable dir.
    --trigger-path $DEBUG_DIR
    # NaN/Inf checking enabled (no --no-check-for-nan-in-loss-and-grad)
)

INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)

LEARNING_RATE_ARGS=(
    --lr 0.0003
    --min-lr 0.00003
    --lr-decay-style cosine
    # Overridable; must be < TRAINING_STEPS (cosine decay steps = train-iters).
    --lr-warmup-iters ${LR_WARMUP_ITERS:-500}
)

CHECKPOINTING_ARGS=(
    --save $CKPT_DIR
    --save-interval $CHECKPOINT_STEPS
    --ckpt-format torch_dist
    # No --async-save: keep it synchronous for debugging
)

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size $TP
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --wgrad-deferral-limit 50
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)
# Expert parallelism only when EP>1. --num-experts EP is required by Megatron's
# EP>1 validation; moe_gpt_builder still forces a DENSE transformer spec, so this
# only creates the expert process groups the output head's all-to-all needs.
if [ "$EP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--expert-model-parallel-size $EP --num-experts $EP)
fi

TOKENIZER_ARGS=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
)

# Real Stage-1 data, interleaved 1:1 by modality. --moe-interleave-modality-data
# builds the text blend and vision blend separately, then interleaves them so
# even sample indices come from text and odd from vision; with the sequential
# `single` dataloader + MBS=2 every micro-batch on every rank is exactly 1 text
# + 1 vision sample. (Works for both the MoE head and the dense baseline, so the
# two share byte-for-byte identical data.)
DATA_ARGS=(
    --split 100,0,0
    --seq-length $SEQ_LEN
    --reset-position-ids
    --use-packed-seq-params
    --no-create-attention-mask-in-dataloader
    --eod-mask-loss
    --num-workers 2
    --num-dataset-builder-threads 4
    --goldfish-loss
    --goldfish-k 50
    --goldfish-h 50
    --data-cache-path "$DATASET_CACHE_DIR"
    --moe-interleave-modality-data
    --moe-text-data-path "${TEXT_PATH_LIST[@]}"
    --moe-vision-data-path "${VISION_PATH_LIST[@]}"
)

MOE_HEAD_ARGS=(
    --moe-output-head
    --moe-router-loss-coeff 0.01
    # Teacher-force routing for the first $TEACHER_FORCE_STEPS steps (experts
    # learn correct projections), then switch to the LEARNED router.
    --moe-teacher-force-steps $TEACHER_FORCE_STEPS
    # Per-rank GPU memory every log-interval (both EP ranks: text vs VA expert).
    --moe-head-log-memory
    # Diagnostic: per-rank modality of the first N micro-batches (0 = off).
    --moe-log-router-inputs $MOE_LOG_ROUTER_INPUTS
)

TRAINING_CMD="python3 $PRETRAIN_GPT_PY \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${NETWORK_SIZE_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${CHECKPOINTING_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    ${DATA_ARGS[@]}"

if [ "$USE_MOE_HEAD" = true ]; then
    TRAINING_CMD="$TRAINING_CMD ${MOE_HEAD_ARGS[@]}"
else
    # Dense baseline still gets the per-rank memory logger for comparable tags.
    TRAINING_CMD="$TRAINING_CMD --moe-head-log-memory"
fi

if [ -n "$WANDB_API_KEY" ]; then
    export WANDB_ENTITY="faruk-zahiragic-epfl"
    TRAINING_CMD="$TRAINING_CMD \
        --wandb-save-dir $LOGGING_DIR \
        --wandb-project $PROJECT_NAME \
        --wandb-exp-name $EXP_NAME-$SLURM_JOB_ID"
else
    export WANDB_MODE=disabled
fi

echo "[$(date)] 300m+MoE-head: nodes=$SLURM_NNODES world=$WORLD_SIZE TP=$TP EP=$EP MBS=$MBS GBS=$GBS SEQ=$SEQ_LEN steps=$TRAINING_STEPS tf=$TEACHER_FORCE_STEPS alloc=$ALLOC_TAG moe=$USE_MOE_HEAD"

srun \
    --cpus-per-task $SLURM_CPUS_PER_TASK \
    --mpi=pmix \
    --environment=$CONTAINER_ENV \
    --network=disable_rdzv_get \
    -lu \
    bash -c "
    mkdir -p $TORCH_INDUCTOR_CACHE_DIR
    mkdir -p $TRITON_HOME_DIR
    mkdir -p $PYTHON_CACHE_DIR
    $ALLOC_CONF_EXPORT
    RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID $TRAINING_CMD
    "

echo "END TIME: $(date)"
