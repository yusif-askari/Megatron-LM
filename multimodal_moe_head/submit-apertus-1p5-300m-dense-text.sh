#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=06:00:00
#SBATCH --job-name=apertus-1p5-300m-dense-text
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

# ---------------------------------------------------------------------------
# Apertus-1.5 300M, DENSE standard head, TEXT-ONLY pretraining.
# Plain text blend (text_stage_1) -- no vision/audio, no MoE head, no interleave.
# Runs TRAINING_STEPS (default 4000) and checkpoints so it can be resumed:
#   - first run:  sbatch submit-apertus-1p5-300m-dense-text.sh
#   - continue:   sbatch --export=ALL,RESUME_TRAINING=true,TRAINING_STEPS=8000 \
#                        submit-apertus-1p5-300m-dense-text.sh
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Run config ################
MBS=${MBS:-2}                          # micro batch size
GBS=${GBS:-256}                        # global batch (256*4096 = ~1.05M tokens/step)
SEQ_LEN=${SEQ_LEN:-4096}
TRAINING_STEPS=${TRAINING_STEPS:-4000} # raise this when resuming to continue
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-1000}
RESUME_TRAINING=${RESUME_TRAINING:-false}   # set true to --load and continue

# expandable_segments (standing preference) -- reduces allocator fragmentation.
EXPANDABLE_SEGMENTS=${EXPANDABLE_SEGMENTS:-true}
if [ "$EXPANDABLE_SEGMENTS" = true ]; then
    ALLOC_TAG=expandable-on
    ALLOC_CONF_EXPORT="export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
else
    ALLOC_TAG=expandable-off
    ALLOC_CONF_EXPORT="true"
fi

################ Text-only data ################
TEXT_DATA_DIR=/iopsstor/scratch/cscs/ahuang/apertus_dataset/prepare-70b/text_stage_1
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_text300m

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

PROJECT_NAME=apertus-1p5-300m-dense-text
EXP_NAME=${PROJECT_NAME}-${SLURM_NNODES}nodes-mbs${MBS}-seq${SEQ_LEN}
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=$EXP_DIR/checkpoints
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
METADATA_DIR=$EXP_DIR/metadata
TRIGGER_DIR=$EXP_DIR/triggers
DATA_MANIFEST=$METADATA_DIR/data_path_list.txt
RUN_NAME=${EXP_NAME}-${ALLOC_TAG}-job${SLURM_JOB_ID}
TENSORBOARD_DIR=$LOGGING_DIR/tb_runs/$RUN_NAME

export TORCH_NCCL_AVOID_RECORD_STREAMS=1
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

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=8972
export WORLD_SIZE=$SLURM_NPROCS

ulimit -c 0
mkdir -p $CKPT_DIR $PROJECT_DIR $DEBUG_DIR $LOGGING_DIR $METADATA_DIR $TRIGGER_DIR $TENSORBOARD_DIR $DATASET_CACHE_DIR
rm -f $TRIGGER_DIR/save $TRIGGER_DIR/exit
cd $MEGATRON_LM_DIR
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH

############################
# Text dataset manifest (reused on resume so data order is identical)
############################
if [ "$RESUME_TRAINING" = true ] && [ -f "$DATA_MANIFEST" ]; then
    mapfile -t DATA_PATH_LIST < "$DATA_MANIFEST"
    echo "[$(date)] RESUME: loaded ${#DATA_PATH_LIST[@]} text prefixes from manifest"
else
    mapfile -t DATA_PATH_LIST < <(
        find -L "$TEXT_DATA_DIR" -name '*.bin' | sed 's/\.bin$//' | sort |
        while read -r p; do
            if [ -e "${p}.bin" ] && [ -e "${p}.idx" ]; then printf '%s\n' "$p"; fi
        done
    )
    if [ ${#DATA_PATH_LIST[@]} -eq 0 ]; then
        echo "[$(date)] ERROR: no valid text prefixes under $TEXT_DATA_DIR"; exit 1
    fi
    printf '%s\n' "${DATA_PATH_LIST[@]}" > "$DATA_MANIFEST"
    echo "[$(date)] discovered ${#DATA_PATH_LIST[@]} text prefixes"
fi

#### Megatron Args ####
TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
    --log-params-norm
)

# 300M Apertus-1.5 architecture (tied embeddings, as in the production 300M).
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
    --no-check-for-nan-in-loss-and-grad
    --train-iters $TRAINING_STEPS
    --log-interval 1
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --manual-gc
    --manual-gc-interval 5000
    --exit-signal-handler
    --trigger-path $TRIGGER_DIR
    --eval-interval 10000000
    --eval-iters 0
)

INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)

# LR schedule: cosine, as in the default Apertus 300M baseline script
# (lr 3e-4, min 3e-5 = x10 reduction, warmup 500).
LEARNING_RATE_ARGS=(
    --lr 0.0003
    --min-lr 0.00003
    --lr-decay-style cosine
    --lr-warmup-iters 500
)

CHECKPOINTING_ARGS=(
    --save $CKPT_DIR
    --save-interval $CHECKPOINT_STEPS
    --ckpt-format torch_dist
    --async-save
)
if [ "$RESUME_TRAINING" = true ]; then
    CHECKPOINTING_ARGS+=(
        --load $CKPT_DIR
        --ckpt-fully-parallel-load
        --dist-ckpt-strictness assume_ok_unexpected
    )
fi

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --wgrad-deferral-limit 50
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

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
    --data-path "${DATA_PATH_LIST[@]}"
    --data-cache-path "$DATASET_CACHE_DIR"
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

echo "[$(date)] apertus-1.5 300m dense text: nodes=$SLURM_NNODES world=$WORLD_SIZE MBS=$MBS GBS=$GBS SEQ=$SEQ_LEN steps=$TRAINING_STEPS resume=$RESUME_TRAINING lr_decay=cosine alloc=$ALLOC_TAG"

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
