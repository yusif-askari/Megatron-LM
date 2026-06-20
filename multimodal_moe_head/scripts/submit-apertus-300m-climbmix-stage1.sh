#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=11:59:00
#SBATCH --job-name=apertus-300m-climbmix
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
# 300M on multimodal data, climbmix(text, re-tokenized to apertus) + emu3p5(vision),
# interleaved 1:1 -- same recipe/logging as submit-apertus-300m-moe-head-stage1.sh.
# USE_MOE_HEAD=false -> dense; true -> MoE head (run dense first, then MoE).
# Pre-flight checks all inputs exist and EXITS cleanly if anything is missing
# (this job may be scheduled to start before the re-tokenization finishes).
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Run config ################
USE_MOE_HEAD=${USE_MOE_HEAD:-false}   # dense baseline first

EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"
fi

# MBS=2 -> 1 text + 1 vision sample per micro-batch. GBS=224 = 4*(MBS*DP) for
# 7 nodes (28 GPUs) -> grad-accum 4 (256 isn't divisible by MBS*DP=56 at 28 GPUs).
MBS=2
GBS=${GBS:-224}
SEQ_LEN=${SEQ_LEN:-4096}
MOE_LOG_ROUTER_INPUTS=${MOE_LOG_ROUTER_INPUTS:-0}

TP=${TP:-1}
EP=${EP:-2}
if [ "$USE_MOE_HEAD" = true ]; then HEAD_TAG=ep${EP}; else EP=1; HEAD_TAG=dense; fi

# ~one pass over the ~15B-token climbmix text: with 1:1 interleave, text tokens
# per step = (GBS/2)*SEQ = 112*4096 = 458,752 -> 33000 steps ~= 15.1B text tokens.
TRAINING_STEPS=${TRAINING_STEPS:-33000}
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}
TEACHER_FORCE_STEPS=${TEACHER_FORCE_STEPS:-1000000000}

################ Data ################
# Text: climbmix re-tokenized to the apertus vocab (compatible with the vision data).
TEXT_DATA_DIR=/iopsstor/scratch/cscs/$USER/datasets/climbmix_apertus
TEXT_PREFIX=$TEXT_DATA_DIR/climbmix_apertus
VISION_DATA_DIR=/capstor/store/cscs/swissai/infra01/vision-datasets/Apertus1p5_stage1_tokenized/8B
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_climbmix_interleave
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
    echo "[$(date)] PRE-FLIGHT FAILED -> exiting WITHOUT training (so the allocation is freed and any afterok-dependent MoE job does NOT start)."
    exit 1
fi
echo "[$(date)] pre-flight OK."
################################################################################

if [ "$USE_MOE_HEAD" = true ]; then PROJECT_NAME=apertus-300m-climbmix-moe; else PROJECT_NAME=apertus-300m-climbmix-dense; fi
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

#### Megatron Args (300M recipe — identical to the 300M flagship) ####
TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
    --log-params-norm
)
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
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --no-log-loss-scale-to-tensorboard
    --log-memory-to-tensorboard
    --timing-log-level 2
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
    --trigger-path $DEBUG_DIR
)
INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)
LEARNING_RATE_ARGS=(
    --lr 0.0003
    --min-lr 0.00003
    --lr-decay-style cosine
    --lr-warmup-iters ${LR_WARMUP_ITERS:-500}
)
CHECKPOINTING_ARGS=(
    --save $CKPT_DIR
    --save-interval $CHECKPOINT_STEPS
    --ckpt-format torch_dist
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
export WANDB_MODE=disabled

echo "[$(date)] 300m-climbmix: nodes=$SLURM_NNODES world=$WORLD_SIZE TP=$TP EP=$EP MBS=$MBS GBS=$GBS grad_accum=$((GBS/(MBS*WORLD_SIZE))) SEQ=$SEQ_LEN steps=$TRAINING_STEPS moe=$USE_MOE_HEAD"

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
