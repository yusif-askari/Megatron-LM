#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=00:30:00
#SBATCH --job-name=moe-head-smoke
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --signal=SIGUSR2@600
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

echo "START TIME: $(date)"

################ Smoke-test config ################
# Set USE_MOE_HEAD=false to run an identical baseline with the standard head
# for side-by-side memory/throughput comparison.
USE_MOE_HEAD=true

# CUDA caching-allocator mode. The MoE head has data-dependent per-expert token
# counts (variable activation shapes each step), which fragments the allocator
# and inflates reserved memory. expandable_segments lets the allocator grow one
# segment instead of hoarding many fixed blocks, cutting that fragmentation.
# Toggle to compare on vs off (the value is baked into the run/TensorBoard name).
# Overridable at submit time: sbatch --export=ALL,EXPANDABLE_SEGMENTS=false ...
EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"   # no-op
fi

MBS=2
GBS=16         # grad_accum = GBS / (MBS * DP) = 16 / (2*4) = 2  (DP=4 on 4 GPUs)
SEQ_LEN=1024

TRAINING_STEPS=100
CHECKPOINT_STEPS=25    # exercise checkpoint save several times during the run

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml

MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

if [ "$USE_MOE_HEAD" = true ]; then
    PROJECT_NAME=moe-head-smoke
else
    PROJECT_NAME=moe-head-baseline-smoke
fi

EXP_NAME=$PROJECT_NAME-$SLURM_NNODES-nodes
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=$EXP_DIR/checkpoints
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
# Every run gets its own self-describing leaf under tb_runs/, e.g.
#   tb_runs/moe-head-smoke-1-nodes-4gpu-expandable-on-2451234/
# Each leaf holds this run's scalars plus its mem_rank{N}/ sub-runs and nothing
# else, so runs are siblings — never ancestors of one another. Point
# `tensorboard --logdir $LOGGING_DIR/tb_runs` at the parent and each run shows up
# cleanly with no nesting. (Avoids the legacy bare-`tensorboard/` dir entirely.)
RUN_NAME=${EXP_NAME}-${SLURM_NPROCS}gpu-${ALLOC_TAG}-${SLURM_JOB_ID}
TENSORBOARD_DIR=$LOGGING_DIR/tb_runs/$RUN_NAME
METADATA_DIR=$EXP_DIR/metadata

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

mkdir -p $CKPT_DIR $PROJECT_DIR $DEBUG_DIR $LOGGING_DIR $METADATA_DIR $TENSORBOARD_DIR

cd $MEGATRON_LM_DIR
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH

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
    --lr-warmup-iters 50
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

# world_size=4, TP=1, PP=1, CP=1, EP=2. Megatron derives:
#   - dense/non-head layers (transformer, embedding, router): DP = 4
#       (replicated on all ranks; grads all-reduced across [0,1,2,3])
#   - expert weights: expert-DP = DP/EP = 2
#       EP groups [0,1] and [2,3]; text expert on ranks 0,2 (DP group [0,2]),
#       VA expert on ranks 1,3 (DP group [1,3]). Each expert replicated x2.
#
# --num-experts 2 is REQUIRED by Megatron's validation whenever EP>1. It does
# NOT make the transformer FFN layers MoE — moe_gpt_builder forces a dense
# transformer spec. It only (a) satisfies the assertion and (b) creates the
# expert-parallel process groups the output head needs for its all-to-all.
DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 2
    --num-experts 2
    --wgrad-deferral-limit 50
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

TOKENIZER_ARGS=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
)

# Mock data. By default the stock mock emits an all-text sequential ramp, but
# --moe-mock-multimodal (below) patches it to a ~50/50 text vs vision/audio mix
# so the VA expert receives real tokens. Token ids: text in [1, base_vocab),
# vision/audio in [base_vocab, padded_vocab).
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
    --mock-data
)

MOE_HEAD_ARGS=(
    --moe-output-head
    --moe-router-loss-coeff 0.01
    # Synthetic ~50/50 text vs vision/audio tokens so the VA expert is exercised.
    --moe-mock-multimodal
    # Teacher-force routing for the first 70 steps (experts learn correct
    # projections), then switch to the LEARNED router. After step 70,
    # moe_router_accuracy reflects the real router quality and the expert
    # fractions reflect what the router actually decides — not ground truth.
    --moe-teacher-force-steps 70
    # Per-rank GPU memory every log-interval (both EP ranks: text vs VA expert),
    # unlike Megatron's built-in report (rank 0 only, first 2 iterations).
    --moe-head-log-memory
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
