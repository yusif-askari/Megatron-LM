#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=00:50:00
#SBATCH --job-name=apertus-8b-moe-head-smoke
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --signal=SIGUSR2@600
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

# ---------------------------------------------------------------------------
# Smoke: the custom two-expert MoE OUTPUT HEAD on the real Apertus-1.5 8B
# architecture (ademamix, qk-layernorm/apex, WSD, xielu, untied embeddings),
# with MOCK multimodal data. Runs against MY Megatron-LM checkout, which has
# BOTH the 8B features AND the MoE head + per-rank memory logging.
# From scratch (no checkpoint load/save), no wandb, no requeue.
#
# Overridable: sbatch --nodes=16 --export=ALL,TP=4,EP=2,SEQ_LEN=8192 ...
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Smoke config ################
TP=${TP:-4}                       # tensor-model-parallel size
EP=${EP:-2}                       # expert-parallel size (1 = replicated head)
MBS=${MBS:-1}                     # micro batch size (8B default = 1)
SEQ_LEN=${SEQ_LEN:-8192}          # sequence length (8B default = 8192)
TRAINING_STEPS=${TRAINING_STEPS:-50}
# Teacher-forced (ground-truth) routing for this many steps, then the learned
# router takes over. Default = effectively infinite (always balanced). Set
# < train-iters to exercise the learned router (will collapse on random mock).
TEACHER_FORCE_STEPS=${TEACHER_FORCE_STEPS:-1000000000}
RECOMPUTE=${RECOMPUTE:-false}     # selective activation recompute if OOM

# USE_MOE_HEAD=false runs the standard dense full-vocab head (same 8B body +
# ademamix + per-rank mem logging) as an apples-to-apples baseline. Dense has no
# experts, so EP is forced to 1.
USE_MOE_HEAD=${USE_MOE_HEAD:-true}
if [ "$USE_MOE_HEAD" = true ]; then
    HEAD_TAG=ep${EP}
else
    EP=1
    HEAD_TAG=dense
fi

EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"
fi

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
# MY checkout: has the MoE head (--moe-output-head, mock-multimodal, mem logger)
# AND the 8B features (ademamix, qknorm apex, WSD, xielu).
MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=8972
export WORLD_SIZE=$SLURM_NPROCS
DP=$((WORLD_SIZE / TP))           # data-parallel size
GBS=$((MBS * DP))                 # grad-accum = 1

PROJECT_NAME=apertus-8b-moe-head-smoke
EXP_NAME=${PROJECT_NAME}-${SLURM_NNODES}nodes-tp${TP}-${HEAD_TAG}-seq${SEQ_LEN}-mbs${MBS}
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
TRIGGER_DIR=$EXP_DIR/triggers
TF_TAG=$([ "$TEACHER_FORCE_STEPS" -ge "$TRAINING_STEPS" ] && echo tfinf || echo tf${TEACHER_FORCE_STEPS})
RUN_NAME=${EXP_NAME}-${TF_TAG}-${ALLOC_TAG}-job${SLURM_JOB_ID}
TENSORBOARD_DIR=$LOGGING_DIR/tb_runs/$RUN_NAME

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/SLURM_GPUS_PER_NODE))
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled

TORCH_INDUCTOR_CACHE_DIR=/tmp/.torch_inductor
TRITON_HOME_DIR=/tmp/.triton
PYTHON_CACHE_DIR=/tmp/.python_cache
export TRITON_HOME=$TRITON_HOME_DIR
export TRITON_CACHE_DIR=$TRITON_HOME_DIR/cache
export PYTHONPATH=$MEGATRON_LM_DIR

ulimit -c 0
mkdir -p $DEBUG_DIR $LOGGING_DIR $TRIGGER_DIR $TENSORBOARD_DIR
rm -f $TRIGGER_DIR/save $TRIGGER_DIR/exit

#### Megatron Args (8B architecture, verbatim) ####
TRANSFORMER_ENGINE_ARGS=(
        --main-grads-dtype fp32
        --log-params-norm
)

NETWORK_SIZE_ARGS=(
        --num-layers 32
        --hidden-size 4096
        --ffn-hidden-size 21504
        --num-attention-heads 32
        --group-query-attention
        --num-query-groups 8
        --max-position-embeddings $SEQ_LEN
        --position-embedding-type rope
        --rotary-base 500000
        --use-rope-scaling
        --rope-scaling-factor 8
        --make-vocab-size-divisible-by 128
        --normalization RMSNorm
        --xielu
        --qk-layernorm
        --qknorm-impl apex
        --untie-embeddings-and-output-weights
)

LOGGING_ARGS=(
        --log-throughput
        --tensorboard-dir $TENSORBOARD_DIR
        --no-log-loss-scale-to-tensorboard
        --log-memory-to-tensorboard
        --log-timers-to-tensorboard
        --timing-log-level 2
)

REGULARIZATION_ARGS=(
        --attention-dropout 0.0
        --hidden-dropout 0.0
        --weight-decay 0.1
        --weight-decay-on-xielu-alphas
        --clip-grad 0.1
        --adam-beta1 0.9
        --adam-beta2 0.999
        --ademamix-alpha 8
        --ademamix-beta3 0.9999
        --ademamix-beta3-warmup 100000
        --ademamix-alpha-warmup 100000
)

TRAINING_ARGS=(
        --micro-batch-size $MBS
        --global-batch-size $GBS
        --no-check-for-nan-in-loss-and-grad
        --train-iters $TRAINING_STEPS
        --log-interval 1
        --cross-entropy-loss-fusion
        --disable-bias-linear
        --optimizer ademamix
        --dataloader-type single
        --manual-gc
        --manual-gc-interval 500
        --exit-signal-handler
        --trigger-path $TRIGGER_DIR
        --eval-interval 100000000000
        --eval-iters 0
)

INITIALIZATION_ARGS=(
        --seed 41
        --init-method-std 0.008944
)

LEARNING_RATE_ARGS=(
        --lr 0.00011
        --min-lr 0.000011
        --lr-decay-style WSD
        --lr-warmup-iters 10
        --lr-wsd-decay-style minus_sqrt
        --lr-wsd-decay-iters 0
)

MIXED_PRECISION_ARGS=(
        --bf16
)

DISTRIBUTED_ARGS=(
        --tensor-model-parallel-size $TP
        --pipeline-model-parallel-size 1
        --context-parallel-size 1
        --use-distributed-optimizer
        --overlap-grad-reduce
        --overlap-param-gather
)
# Expert parallelism only when EP>1 (--num-experts EP required by Megatron's
# EP>1 validation; moe_gpt_builder still forces a DENSE transformer spec).
if [ "$EP" -gt 1 ]; then
        DISTRIBUTED_ARGS+=(--expert-model-parallel-size $EP --num-experts $EP)
fi
if [ "$RECOMPUTE" = true ]; then
        DISTRIBUTED_ARGS+=(--recompute-activations)
fi

TOKENIZER_ARGS=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model /capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
)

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

# Custom MoE output head: ~50/50 text vs vision-audio mock; teacher-forced
# routing left at the default (effectively infinite) so the run stays balanced
# the whole time (clean memory profile, no router-collapse artifact).
if [ "$USE_MOE_HEAD" = true ]; then
        MOE_HEAD_ARGS=(
                --moe-output-head
                --moe-router-loss-coeff 0.01
                --moe-mock-multimodal
                --moe-teacher-force-steps $TEACHER_FORCE_STEPS
                --moe-head-log-memory
        )
else
        # Dense baseline: standard full-vocab head; keep only the per-rank memory
        # logger (head-agnostic) so the memory tags are comparable to the MoE runs.
        MOE_HEAD_ARGS=(
                --moe-head-log-memory
        )
fi

TRAINING_CMD="python3 $PRETRAIN_GPT_PY \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${NETWORK_SIZE_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${MOE_HEAD_ARGS[@]}"

echo "[$(date)] 8B+MoE-head smoke: nodes=$SLURM_NNODES world=$WORLD_SIZE TP=$TP EP=$EP DP=$DP MBS=$MBS GBS=$GBS SEQ=$SEQ_LEN steps=$TRAINING_STEPS recompute=$RECOMPUTE alloc=$ALLOC_TAG"

srun \
    --cpus-per-task $SLURM_CPUS_PER_TASK \
    --mpi=pmix \
    --environment=$CONTAINER_ENV \
    --network=disable_rdzv_get \
    -lu \
    bash -c "
    mkdir -p $TORCH_INDUCTOR_CACHE_DIR
    mkdir -p $TRITON_HOME_DIR
    mkdir -p $TRITON_CACHE_DIR
    mkdir -p $PYTHON_CACHE_DIR
    $ALLOC_CONF_EXPORT
    RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID $TRAINING_CMD
    "

echo "END TIME: $(date)"
