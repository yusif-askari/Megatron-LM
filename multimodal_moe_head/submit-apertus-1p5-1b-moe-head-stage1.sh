#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=11:59:00
#SBATCH --job-name=apertus-1p5-1b-moe-head
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=7
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --signal=SIGUSR2@600
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

# ---------------------------------------------------------------------------
# Apertus-1.5 1B on multimodal data, trained exactly like the 300M MoE-head run
# (submit-apertus-300m-moe-head-stage1.sh): 1:1 interleaved text+vision, MoE
# output head (+ dense/EP toggle), and all the same logging (router metrics,
# per-rank memory + sec/iter, router-input diagnostic). ONLY the model
# architecture and its recipe (1B layers, ademamix + WSD, qk-layernorm) differ.
# ~20B tokens.
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Run config ################
# Set USE_MOE_HEAD=false to run an identical dense baseline (same interleaved data).
USE_MOE_HEAD=${USE_MOE_HEAD:-true}

EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"
fi

# MBS=2 so every micro-batch is 1 text + 1 vision sample (the interleaver pairs
# consecutive even/odd indices). GBS=224 = 4 * (MBS*DP) for 7 nodes (28 GPUs) ->
# grad-accum 4. NOTE: 256 (the 300M GBS) is NOT divisible by MBS*DP=56 at 28 GPUs;
# 224 is the nearest clean value (~0.92M tok/step). Use 8 nodes if you want 256.
MBS=2
GBS=${GBS:-224}
SEQ_LEN=${SEQ_LEN:-4096}

MOE_LOG_ROUTER_INPUTS=${MOE_LOG_ROUTER_INPUTS:-0}

# Parallelism. PP=CP=1. EP=1 -> replicated head; EP>1 -> one expert per EP rank.
TP=${TP:-1}
EP=${EP:-2}
if [ "$USE_MOE_HEAD" = true ]; then
    HEAD_TAG=ep${EP}
else
    EP=1
    HEAD_TAG=dense
fi

# ~20B tokens: 21800 iters * (224*4096 = 917504) ~= 20.0B tokens.
TRAINING_STEPS=${TRAINING_STEPS:-21800}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}

# Teacher-force ground-truth routing for this many steps, then the learned router.
TEACHER_FORCE_STEPS=${TEACHER_FORCE_STEPS:-1000000000}

################ Real Stage-1 data (same as 300M) ################
TEXT_DATA_DIR=/iopsstor/scratch/cscs/ahuang/apertus_dataset/prepare-70b/text_stage_1
VISION_DATA_DIR=/capstor/store/cscs/swissai/infra01/vision-datasets/Apertus1p5_stage1_tokenized/8B
# Dedicated cache for this (1B) interleaved run.
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_moe_interleave_1b

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

if [ "$USE_MOE_HEAD" = true ]; then
    PROJECT_NAME=apertus-1p5-1b-moe-head
else
    PROJECT_NAME=apertus-1p5-1b-dense
fi

EXP_NAME=${PROJECT_NAME}-${SLURM_NNODES}nodes-tp${TP}-${HEAD_TAG}-seq${SEQ_LEN}-mbs${MBS}
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=$EXP_DIR/checkpoints
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
METADATA_DIR=$EXP_DIR/metadata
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
    find -L "$1" -name '*.bin' | sed 's/\.bin$//' | sort |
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
if [ ${#TEXT_PATH_LIST[@]} -eq 0 ]; then echo "[$(date)] ERROR: no text prefixes under $TEXT_DATA_DIR"; exit 1; fi
if [ ${#VISION_PATH_LIST[@]} -eq 0 ]; then echo "[$(date)] ERROR: no vision prefixes under $VISION_DATA_DIR"; exit 1; fi
printf '%s\n' "${TEXT_PATH_LIST[@]}"   > "$METADATA_DIR/text_data_path_list.txt"
printf '%s\n' "${VISION_PATH_LIST[@]}" > "$METADATA_DIR/vision_data_path_list.txt"
echo "[$(date)] discovered ${#TEXT_PATH_LIST[@]} text + ${#VISION_PATH_LIST[@]} vision dataset prefixes"

#### Megatron Args ####
# 1B recipe: fp32 main grads (no precision-aware optimizer / TE-impl flag needed).
TRANSFORMER_ENGINE_ARGS=(
    --main-grads-dtype fp32
    --log-params-norm
)

# 1B Apertus-1.5 architecture (xielu + qk-layernorm/apex + untied embeddings).
NETWORK_SIZE_ARGS=(
    --num-layers 16
    --hidden-size 2048
    --ffn-hidden-size 12288
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --max-position-embeddings $SEQ_LEN
    --position-embedding-type rope
    --rotary-base 500000
    --use-rope-scaling
    --rope-scaling-factor 32
    --make-vocab-size-divisible-by 128
    --normalization RMSNorm
    --xielu
    --qk-layernorm
    --qknorm-impl apex
    --untie-embeddings-and-output-weights
)

# Logging — identical to the 300M MoE-head run.
LOGGING_ARGS=(
    --log-throughput
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --no-log-loss-scale-to-tensorboard
    --log-memory-to-tensorboard
    --timing-log-level 2
)

# Regularization / optimizer — 1B ademamix recipe.
REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.1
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
    --train-iters $TRAINING_STEPS
    --log-interval 1
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer ademamix
    --dataloader-type single
    --manual-gc
    --manual-gc-interval 5000
    --exit-signal-handler
    --eval-interval 10000000
    --eval-iters 0
    --trigger-path $DEBUG_DIR
    # NaN/Inf checking enabled (as in the 300M run).
)

INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)

# LR — 1B WSD recipe (stable LR; decay deferred to a separate cooldown run).
LEARNING_RATE_ARGS=(
    --lr 0.00015
    --min-lr 0.000015
    --lr-decay-style WSD
    --lr-warmup-iters 2000
    --lr-wsd-decay-style 1-sqrt
    --lr-wsd-decay-iters 0
)

# Checkpoint + auto-resume (--load picks up the latest on resubmit; async-save so
# the bigger 1B checkpoints don't block training).
CHECKPOINTING_ARGS=(
    --save $CKPT_DIR
    --save-interval $CHECKPOINT_STEPS
    --ckpt-format torch_dist
    --load $CKPT_DIR
    --async-save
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
if [ "$EP" -gt 1 ]; then
    DISTRIBUTED_ARGS+=(--expert-model-parallel-size $EP --num-experts $EP)
fi

TOKENIZER_ARGS=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model /capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
)

# Interleaved 1:1 multimodal data — identical to the 300M run.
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

# MoE head + all its logging — identical to the 300M run.
MOE_HEAD_ARGS=(
    --moe-output-head
    --moe-router-loss-coeff 0.01
    --moe-teacher-force-steps $TEACHER_FORCE_STEPS
    --moe-head-log-memory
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
    TRAINING_CMD="$TRAINING_CMD --moe-head-log-memory"
fi

if [ -n "$WANDB_API_KEY" ]; then
    export WANDB_ENTITY="yusif-askari-epfl"
    TRAINING_CMD="$TRAINING_CMD \
        --wandb-save-dir $LOGGING_DIR \
        --wandb-project $PROJECT_NAME \
        --wandb-exp-name $EXP_NAME-$SLURM_JOB_ID"
else
    export WANDB_MODE=disabled
fi

echo "[$(date)] 1b+MoE-head: nodes=$SLURM_NNODES world=$WORLD_SIZE TP=$TP EP=$EP MBS=$MBS GBS=$GBS grad_accum=$((GBS/(MBS*WORLD_SIZE))) SEQ=$SEQ_LEN steps=$TRAINING_STEPS tf=$TEACHER_FORCE_STEPS alloc=$ALLOC_TAG moe=$USE_MOE_HEAD"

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
