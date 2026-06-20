#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=conv-1b-moe-62k
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:50:00
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

# Convert MoE 1B iter_0062000 (EP=2) -> ApertusMoE HF, into persistent eval-checkpoints.
CONTAINER=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEG=/iopsstor/scratch/cscs/$USER/Megatron-LM
CKPT=$MEG/logs/Meg-Runs/apertus-1b-climbmix-moe/apertus-1b-climbmix-moe-32nodes-tp1-ep2-seq4096-mbs2/checkpoints
STEP=62000
ROOT=/iopsstor/scratch/cscs/$USER/.tmp/moe_convert_1b_climbmix_62k
MERGED=$ROOT/torch_merged
WORK=$ROOT/torch_work
HF=$ROOT/hf_out
HEAD=$ROOT/head_weights.pt
DEST=/iopsstor/scratch/cscs/$USER/eval-checkpoints/apertus-1b-climbmix-moe-it62000
CODE=$MEG/multimodal_moe_head/hf_export
TOK=/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
TF_BRANCH=model/apertus+aimv2-fix
export HF_HOME=${HF_HOME:-/iopsstor/scratch/cscs/$USER/hf_home}
export MASTER_ADDR=$(hostname); export MASTER_PORT=25821
rm -rf "$ROOT"; mkdir -p "$ROOT"

srun --mpi=pmix --environment=$CONTAINER --network=disable_rdzv_get -lu bash -c "
set -e
cd $MEG; export PYTHONPATH=$MEG
echo '===== STEP 1: torch-dist -> merged torch (EP2->EP1) ====='
torchrun --nproc-per-node 1 multimodal_moe_head/hf_export/torchdist_2_torch_moe.py \
  --bf16 --load=$CKPT --ckpt-step=$STEP --ckpt-convert-save=$MERGED \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 1 --num-experts 2 --moe-output-head \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model $TOK \
  --seq-length 4096 --max-position-embeddings 4096 --micro-batch-size 1

echo '===== install swiss-ai transformers ====='
TMP=\$(mktemp -d); cd \$TMP
git clone --depth 1 -b $TF_BRANCH https://github.com/swiss-ai/transformers.git >/dev/null 2>&1
cd transformers && pip install -e . --quiet 2>&1 | tail -1
cd $MEG

echo '===== STEP 2: de-head ====='
rm -rf $WORK $HF; cp -r $MERGED $WORK
PT=\$(find $WORK/torch -name model_optim_rng.pt | head -1); echo \"pt=\$PT\"
python multimodal_moe_head/hf_export/dehead_torch_ckpt.py \"\$PT\" $HEAD

echo '===== STEP 3: merged torch -> HF ====='
python tools/checkpoint/convert.py --model-type=GPT --loader=core --saver=swissai_hf \
  --load-dir=$WORK/torch --save-dir=$HF --hf-tokenizer=$TOK

echo '===== STEP 4: finalize ApertusMoE HF ====='
python multimodal_moe_head/hf_export/finalize_moe_hf.py $HF $HEAD $CODE

echo '===== copy to persistent eval-checkpoints ====='
rm -rf $DEST; mkdir -p $DEST; cp -r $HF/. $DEST/
ls $DEST
echo CONVERT_OK
"
echo CONVERT_DONE
