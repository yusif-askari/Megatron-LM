#!/bin/bash

#SBATCH --account=infra01
#SBATCH --time=11:59:00
#SBATCH --job-name=apertus-1p5-1b-dense-text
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
# Apertus-1.5 1B DENSE, TEXT-ONLY. 1B architecture + ademamix + WSD recipe ported
# from the a06 apertus3-1b main-run script, adapted to this account/infra and to
# our accessible text data (the a06 tokenized datasets are permission-denied).
#
#   data       : text_stage_1 (same as our 300M dense-text run)
#   tokenizer  : apertus_emu3.5_wavtok (what text_stage_1 was tokenized with)
#   parallelism: 7 nodes x 4 = 28 GPUs, TP=PP=CP=1 -> DP=28
#   batch      : MBS=3, GBS=504 -> grad-accum = 504/(3*28) = 6 ; 504*4096 = 2.06M tok/step
#
# Checkpoints + --load make it auto-resume on resubmit. Set AUTO_JOB_REQUEUE=true
# to chain jobs (sbatch --dependency=singleton) across the time limit.
# ---------------------------------------------------------------------------

echo "START TIME: $(date)"

################ Run config ################
MBS=${MBS:-3}
GBS=${GBS:-504}
SEQ_LEN=${SEQ_LEN:-4096}
TRAINING_STEPS=${TRAINING_STEPS:-10000}      # ~20.6B tokens; raise for a longer run
CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-2000}
AUTO_JOB_REQUEUE=${AUTO_JOB_REQUEUE:-false}  # true -> keep resubmitting until done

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
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/datasets/cache_text1b

CONTAINER_ENV=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEGATRON_LM_DIR=/iopsstor/scratch/cscs/$USER/Megatron-LM
PRETRAIN_GPT_PY=$MEGATRON_LM_DIR/pretrain_gpt.py

PROJECT_NAME=apertus-1p5-1b-dense-text
EXP_NAME=${PROJECT_NAME}-${SLURM_NNODES}nodes-mbs${MBS}-seq${SEQ_LEN}
PROJECT_DIR=$MEGATRON_LM_DIR/logs/Meg-Runs/$PROJECT_NAME
EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=$EXP_DIR/checkpoints
TRIGGER_DIR=$EXP_DIR/triggers
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
LOGGING_DIR=$EXP_DIR/logging
METADATA_DIR=$EXP_DIR/metadata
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
export MASTER_PORT=6000
export WORLD_SIZE=$SLURM_NPROCS

ulimit -c 0
mkdir -p $CKPT_DIR $PROJECT_DIR $TRIGGER_DIR $DEBUG_DIR $LOGGING_DIR $METADATA_DIR $TENSORBOARD_DIR $DATASET_CACHE_DIR
rm -f $TRIGGER_DIR/save $TRIGGER_DIR/exit
cd $MEGATRON_LM_DIR
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH

############################
# Text dataset manifest (reused across resubmits so data order stays consistent)
############################
if [ -f "$DATA_MANIFEST" ]; then
    mapfile -t DATA_PATH_LIST < "$DATA_MANIFEST"
    echo "[$(date)] loaded ${#DATA_PATH_LIST[@]} text prefixes from manifest"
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

#### Megatron Args (1B architecture + ademamix + WSD, from the apertus3-1b recipe) ####
TRANSFORMER_ENGINE_ARGS=(
    --main-grads-dtype fp32
    --log-params-norm
)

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
    # --log-progress omitted: fork bug (reads args.tokens_so_far) crashes a
    # from-scratch run at the first save. Re-add once past the first checkpoint.
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --no-log-loss-scale-to-tensorboard
    --log-memory-to-tensorboard
)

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
    --eval-interval 10000000
    --eval-iters 0
)

INITIALIZATION_ARGS=(
    --seed 28
    --init-method-std 0.008944
)

LEARNING_RATE_ARGS=(
    --lr 0.00015
    --min-lr 0.000015
    --lr-decay-style WSD
    --lr-warmup-iters 2000
    --lr-wsd-decay-style 1-sqrt
    --lr-wsd-decay-iters 0
)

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
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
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
    --reset-attention-mask
    --eod-mask-loss
    --num-workers 4
    --num-dataset-builder-threads 1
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

echo "[$(date)] apertus-1.5 1b dense text: nodes=$SLURM_NNODES world=$WORLD_SIZE MBS=$MBS GBS=$GBS grad_accum=$((GBS/(MBS*WORLD_SIZE))) SEQ=$SEQ_LEN steps=$TRAINING_STEPS alloc=$ALLOC_TAG"

# Auto-resubmit a dependent job to continue after this one (off by default).
if [ "$AUTO_JOB_REQUEUE" = true ]; then
    echo "[$(date)] queued continuation: $(sbatch --dependency=singleton $0)"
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

# If an exit trigger was dropped, cancel any pending continuation jobs.
if [ -f $TRIGGER_DIR/exit ]; then
    echo "[$(date)] exit trigger found; cancelling pending '$SLURM_JOB_NAME' jobs"
    rm -f $TRIGGER_DIR/exit
    scancel --jobname $SLURM_JOB_NAME
fi
