#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=11:59:00
#SBATCH --job-name=apertus-1b-moe-resume60k
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --signal=SIGUSR2@600
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

# ---------------------------------------------------------------------------
# Apertus-1.5 1B on multimodal data: climbmix (text, re-tokenized to apertus,
# FULL corpus) interleaved 1:1 with emu3p5 (vision). Same data/interleave/logging
# and dense<->MoE toggle as the climbmix 300M run; ONLY the model architecture and
# its recipe (1B layers, ademamix + WSD, qk-layernorm, untied embeddings) differ.
# Pre-flight checks inputs exist and EXITS cleanly if anything is missing.
# Resume-safe (--load + async-save + exit-signal-handler) since a full-corpus pass
# spans several 12h jobs -- just resubmit to continue.
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Run config ################
USE_MOE_HEAD=${USE_MOE_HEAD:-true}    # MoE head EP=2 (this file). Dense variant: submit-...-dense-stage1.sh

EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"
fi

# MBS=2 -> every micro-batch is 1 text + 1 vision. At 32 nodes (128 GPUs) DP=128, so
# GBS must be a multiple of MBS*DP=256. GBS=256 -> grad-accum 1, ~1.05M tok/step.
MBS=2
GBS=${GBS:-256}
SEQ_LEN=${SEQ_LEN:-4096}
MOE_LOG_ROUTER_INPUTS=${MOE_LOG_ROUTER_INPUTS:-0}

TP=${TP:-1}
EP=${EP:-2}
if [ "$USE_MOE_HEAD" = true ]; then HEAD_TAG=ep${EP}; else EP=1; HEAD_TAG=dense; fi

# One pass over the full climbmix text: with 1:1 interleave, text tokens/step =
# (GBS/2)*SEQ = 128*4096 = 524,288. TRAINING_STEPS ~= text_tokens / 524288.
# Full corpus = 32.74B apertus tokens -> 32,739,759,756 / 524,288 = ~62450 (one epoch).
TRAINING_STEPS=${TRAINING_STEPS:-62000}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}
TEACHER_FORCE_STEPS=${TEACHER_FORCE_STEPS:-1000000000}

################ Data ################
TEXT_DATA_DIR=/iopsstor/scratch/cscs/$USER/datasets/climbmix_apertus_full
TEXT_PREFIX=$TEXT_DATA_DIR/climbmix_apertus_full
VISION_DATA_DIR=/capstor/store/cscs/swissai/infra01/vision-datasets/Apertus1p5_stage1_tokenized/8B
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_climbmix_interleave_1b
TOKENIZER_MODEL=/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

################ PRE-FLIGHT: required inputs must exist, else exit cleanly ######
echo "[$(date)] pre-flight: verifying inputs exist..."
fail=0
for f in "$TEXT_PREFIX.bin" "$TEXT_PREFIX.idx"; do
    [ -f "$f" ] || { echo "[$(date)] MISSING text file: $f" >&2; fail=1; }
done
[ -d "$VISION_DATA_DIR" ] || { echo "[$(date)] MISSING vision dir: $VISION_DATA_DIR" >&2; fail=1; }
[ -n "$(find -L "$VISION_DATA_DIR" -name '*.bin' 2>/dev/null | head -1)" ] || { echo "[$(date)] no vision .bin under $VISION_DATA_DIR" >&2; fail=1; }
[ -d "$TOKENIZER_MODEL" ] || { echo "[$(date)] MISSING tokenizer: $TOKENIZER_MODEL" >&2; fail=1; }
[ -f "$PRETRAIN_GPT_PY" ] || { echo "[$(date)] MISSING pretrain_gpt.py: $PRETRAIN_GPT_PY" >&2; fail=1; }
if [ "$fail" -ne 0 ]; then
    echo "[$(date)] PRE-FLIGHT FAILED -> exiting WITHOUT training (allocation freed; any afterok-dependent job will NOT start)."
    exit 1
fi
echo "[$(date)] pre-flight OK."
################################################################################

if [ "$USE_MOE_HEAD" = true ]; then PROJECT_NAME=apertus-1b-climbmix-moe-resume60k; else PROJECT_NAME=apertus-1b-climbmix-dense; fi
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

discover_prefixes() {
    find -L "$1" -name '*.bin' | sed 's/\.bin$//' | sort |
        while read -r p; do
            if [ -e "${p}.bin" ] && [ -e "${p}.idx" ]; then printf '%s\n' "$p"
            else echo "[$(date)] Skipping broken prefix: $p" >&2; fi
        done
}
mapfile -t TEXT_PATH_LIST   < <(discover_prefixes "$TEXT_DATA_DIR")
mapfile -t VISION_PATH_LIST < <(discover_prefixes "$VISION_DATA_DIR")
[ ${#TEXT_PATH_LIST[@]}   -gt 0 ] || { echo "[$(date)] no text prefixes"; exit 1; }
[ ${#VISION_PATH_LIST[@]} -gt 0 ] || { echo "[$(date)] no vision prefixes"; exit 1; }
printf '%s\n' "${TEXT_PATH_LIST[@]}"   > "$METADATA_DIR/text_data_path_list.txt"
printf '%s\n' "${VISION_PATH_LIST[@]}" > "$METADATA_DIR/vision_data_path_list.txt"
echo "[$(date)] discovered ${#TEXT_PATH_LIST[@]} text + ${#VISION_PATH_LIST[@]} vision prefixes"

#### Megatron Args ####
# 1B recipe: fp32 main grads.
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
LOGGING_ARGS=(
    --log-throughput
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --no-log-loss-scale-to-tensorboard
    --log-memory-to-tensorboard
    --timing-log-level 2
)
# 1B ademamix recipe.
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
)
INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)
# 1B WSD recipe (stable LR; cooldown deferred to a separate run).
LEARNING_RATE_ARGS=(
    --lr 0.00015
    --min-lr 0.000015
    --lr-decay-style WSD
    --lr-warmup-iters 2000
    --lr-wsd-decay-style minus_sqrt
    --lr-wsd-decay-iters 0
)
# Resume-safe: --load picks up latest on resubmit; async-save so big 1B ckpts don't block.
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
    --tokenizer-model $TOKENIZER_MODEL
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
    --data-cache-path "$DATASET_CACHE_DIR"
    --moe-interleave-modality-data
    --moe-text-data-path "${TEXT_PATH_LIST[@]}"
    --moe-vision-data-path "${VISION_PATH_LIST[@]}"
)
MOE_HEAD_ARGS=(
    --moe-output-head
    --moe-router-loss-coeff 0.01
    --moe-teacher-force-steps $TEACHER_FORCE_STEPS
    --moe-head-log-memory
    --moe-log-router-inputs $MOE_LOG_ROUTER_INPUTS
)

TRAINING_CMD="python3 $PRETRAIN_GPT_PY \
    ${TRANSFORMER_ENGINE_ARGS[@]} ${NETWORK_SIZE_ARGS[@]} ${LOGGING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} ${TRAINING_ARGS[@]} ${INITIALIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} ${CHECKPOINTING_ARGS[@]} ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} ${TOKENIZER_ARGS[@]} ${DATA_ARGS[@]}"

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

echo "[$(date)] 1b-climbmix: nodes=$SLURM_NNODES world=$WORLD_SIZE TP=$TP EP=$EP MBS=$MBS GBS=$GBS grad_accum=$((GBS/(MBS*WORLD_SIZE))) SEQ=$SEQ_LEN steps=$TRAINING_STEPS moe=$USE_MOE_HEAD"

srun \
    --cpus-per-task $SLURM_CPUS_PER_TASK \
    --mpi=pmix \
    --environment=$CONTAINER_ENV \
    --network=disable_rdzv_get \
    -lu \
    bash -c "
    mkdir -p $TORCH_INDUCTOR_CACHE_DIR $TRITON_HOME_DIR $PYTHON_CACHE_DIR
    $ALLOC_CONF_EXPORT
    RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID $TRAINING_CMD
    "

echo "END TIME: $(date)"
