#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=climbmix-dense-33k-gen
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:40:00
#SBATCH --no-requeue

# Convert climbmix DENSE iter_0033000 -> HF (stock pipeline) and generate text.
CONTAINER=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEG=/iopsstor/scratch/cscs/$USER/Megatron-LM
CKPT=$MEG/logs/Meg-Runs/apertus-300m-climbmix-dense/apertus-300m-climbmix-dense-7nodes-tp1-dense-seq4096-mbs2/checkpoints
STEP=33000
ROOT=/iopsstor/scratch/cscs/$USER/.tmp/dense_convert_climbmix_33k
HF=$ROOT/hf_dense
TOK=/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
TF_BRANCH=model/apertus+aimv2-fix
export HF_HOME=${HF_HOME:-/iopsstor/scratch/cscs/$USER/hf_home}
export MASTER_ADDR=$(hostname); export MASTER_PORT=25803

srun --mpi=pmix --environment=$CONTAINER --network=disable_rdzv_get -lu bash -c "
set -e
cd $MEG; export PYTHONPATH=$MEG
echo '===== install swiss-ai transformers ====='
TMP=\$(mktemp -d); cd \$TMP
git clone --depth 1 -b $TF_BRANCH https://github.com/swiss-ai/transformers.git >/dev/null 2>&1
cd transformers && pip install -e . --quiet 2>&1 | tail -1
cd $MEG
rm -rf $ROOT; mkdir -p $ROOT

echo '===== STEP 1 (stock): torchdist_2_torch ====='
torchrun --nproc-per-node 1 scripts/conversion/torchdist_2_torch.py \
  --bf16 --load=$CKPT --ckpt-step=$STEP --ckpt-convert-save=$ROOT/torch_merged \
  --pipeline-model-parallel-size 1

echo '===== STEP 2 (stock): torch -> HF swissai_hf ====='
python tools/checkpoint/convert.py --model-type=GPT --loader=core --saver=swissai_hf \
  --load-dir=$ROOT/torch_merged/torch --save-dir=$HF --hf-tokenizer=$TOK
echo 'HF dense dir:'; ls $HF

echo '===== GENERATE: text samples (DENSE) ====='
python multimodal_moe_head/hf_export/generate.py $HF \
  'The capital of France is' \
  'Once upon a time, there was a' \
  'The three primary colors are' \
  'Water is composed of hydrogen and' \
  'The opposite of hot is' \
  'The largest planet in our solar system is'
echo 'ALL_DONE'
"
echo DONE
