#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=moe-switch-ctl
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

# Fires (via --dependency=afterany:<dense>) the moment the dense job ends.
# If the no-reservation MoE job is STILL queued (never got general nodes), cancel
# it and resubmit MoE on the reservation (whose nodes dense just freed). If the
# no-resv MoE already started/finished, do nothing.

MOE_NORESV=${MOE_NORESV:?must pass MOE_NORESV}
RESV_SCRIPT=/iopsstor/scratch/cscs/$USER/Megatron-LM/multimodal_moe_head/submit-apertus-300m-climbmix-stage1.sh

echo "[$(date)] controller running (dense has ended). Inspecting no-resv MoE $MOE_NORESV ..."
st=$(squeue -j "$MOE_NORESV" -h -o "%T" 2>/dev/null | head -1)
echo "[$(date)] no-resv MoE $MOE_NORESV state: '${st:-<not in queue>}'"

case "$st" in
  PENDING|CONFIGURING)
    scancel "$MOE_NORESV" && echo "[$(date)] cancelled still-queued no-resv MoE $MOE_NORESV"
    sleep 3
    NEW=$(sbatch --parsable --export=ALL,USE_MOE_HEAD=true "$RESV_SCRIPT")
    echo "[$(date)] resubmitted MoE on the RESERVATION: job $NEW"
    ;;
  *)
    echo "[$(date)] no-resv MoE is '${st:-not-queued}' (already running or finished) -> no switch needed"
    ;;
esac
echo "[$(date)] controller done."
