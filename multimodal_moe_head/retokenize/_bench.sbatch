#!/bin/bash
#SBATCH --account=infra01
#SBATCH --job-name=climbmix-retok-bench
#SBATCH --output=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/%u/main_run_megatron/Megatron-LM/logs/slurm/training/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:15:00
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --no-requeue

CONTAINER=/capstor/store/cscs/swissai/infra01/containers/ngc_25-12-alps2.toml
AP=/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok
SHARD=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small/shard_0.tokenized.parquet
export HF_HOME=/iopsstor/scratch/cscs/$USER/hf_home
# allow gpt2 tokenizer download (compute nodes have outbound network)
unset HF_HUB_OFFLINE

srun --mpi=pmix --environment=$CONTAINER --network=disable_rdzv_get -lu bash -c "
set -e
python - <<'PY'
import time
import pyarrow.parquet as pq
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained('gpt2')
ap = AutoTokenizer.from_pretrained('$AP', trust_remote_code=True)
print('gpt2 vocab:', gpt2.vocab_size, '| apertus vocab:', ap.vocab_size, '| apertus eos id:', ap.eos_token_id)

tbl = pq.read_table('$SHARD', columns=['tokens','token_count'])
toks = tbl.column('tokens').to_pylist()
shard_gpt2_tokens = sum(int(c) for c in tbl.column('token_count').to_pylist())
print(f'shard rows(docs)={len(toks):,}  shard gpt2 tokens={shard_gpt2_tokens:,}')

N = 5000
sub = toks[:N]
t0=time.time(); texts = gpt2.batch_decode(sub, skip_special_tokens=True); t1=time.time()
enc = ap(texts, add_special_tokens=False)['input_ids']; t2=time.time()
g = sum(len(x) for x in sub); a = sum(len(x) for x in enc)
print(f'sampled {N} docs: gpt2_tokens={g:,} apertus_tokens={a:,}  ratio(ap/gpt2)={a/g:.3f}')
print(f'decode: {t1-t0:.1f}s ({g/(t1-t0):,.0f} gpt2-tok/s)  encode: {t2-t1:.1f}s ({a/(t2-t1):,.0f} ap-tok/s)')
thr = a/((t1-t0)+(t2-t1))
print(f'end-to-end single-process: {thr:,.0f} apertus-tok/s')
print(f'=> for 15B apertus tokens, 1 process ~ {15e9/thr/3600:.1f} h ; ~{15e9/(a/g)/shard_gpt2_tokens:.1f} shards of gpt2 input needed')
print(f'(with ~70 parallel workers, divide the hours by ~tens)')
print('sample text[0]:', repr(texts[0][:160]))
PY
"
echo DONE
