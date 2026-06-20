#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=climbmix-retok
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --time=02:00:00
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

CONTAINER=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEG=/iopsstor/scratch/cscs/$USER/Megatron-LM
N_SHARDS=${N_SHARDS:-56}   # ~56 shards * ~271M apertus tok ~= 15.2B tokens
OUT_PREFIX=/iopsstor/scratch/cscs/$USER/datasets/climbmix_apertus/climbmix_apertus
export HF_HOME=/iopsstor/scratch/cscs/$USER/hf_home
unset HF_HUB_OFFLINE

srun --mpi=pmix --environment=$CONTAINER --network=disable_rdzv_get -lu bash -c "
set -e
cd $MEG; export PYTHONPATH=$MEG
python multimodal_moe_head/retokenize/retokenize_climbmix.py $N_SHARDS $OUT_PREFIX
echo '=== output ==='; ls -lh $(dirname $OUT_PREFIX)
"
echo DONE
