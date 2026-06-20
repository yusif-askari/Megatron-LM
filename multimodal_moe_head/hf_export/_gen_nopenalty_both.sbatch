#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=climbmix-gen-nopenalty
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:25:00
#SBATCH --no-requeue

# Re-generate from BOTH converted HF checkpoints with NO repetition penalty
# (no repetition_penalty, no no_repeat_ngram_size). Same prompts/seed/sampling.
CONTAINER=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
MEG=/iopsstor/scratch/cscs/$USER/Megatron-LM
DENSE=/iopsstor/scratch/cscs/$USER/.tmp/dense_convert_climbmix_33k/hf_dense
MOE=/iopsstor/scratch/cscs/$USER/.tmp/moe_convert_climbmix_33k/hf_out
TF_BRANCH=model/apertus+aimv2-fix
export HF_HOME=${HF_HOME:-/iopsstor/scratch/cscs/$USER/hf_home}

srun --mpi=pmix --environment=$CONTAINER --network=disable_rdzv_get -lu bash -c "
set -e
cd $MEG; export PYTHONPATH=$MEG
TMP=\$(mktemp -d); cd \$TMP
git clone --depth 1 -b $TF_BRANCH https://github.com/swiss-ai/transformers.git >/dev/null 2>&1
cd transformers && pip install -e . --quiet 2>&1 | tail -1
cd $MEG
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
prompts = [
    'The capital of France is',
    'Once upon a time, there was a',
    'The three primary colors are',
    'Water is composed of hydrogen and',
    'The opposite of hot is',
    'The largest planet in our solar system is',
]
# NO penalty terms — raw sampling distribution.
gen = dict(max_new_tokens=50, do_sample=True, temperature=0.8, top_p=0.95)
for tag, path in [('DENSE','$DENSE'), ('MOE','$MOE')]:
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    for p in prompts:
        set_seed(0)
        inp = tok(p, return_tensors='pt').to(m.device)
        with torch.no_grad():
            out = m.generate(**inp, pad_token_id=tok.eos_token_id, **gen)
        cont = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        print(f'ROW\t{tag}\t{p}\t{cont!r}')
    del m
    torch.cuda.empty_cache()
print('ALL_DONE')
PY
"
echo DONE
