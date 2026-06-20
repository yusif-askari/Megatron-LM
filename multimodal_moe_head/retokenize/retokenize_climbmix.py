"""Re-tokenize climbmix (GPT-2 ids) into apertus tokens -> Megatron .bin/.idx.

Each parquet row is one document of GPT-2 token ids. Per document:
    GPT-2 ids --(decode, skip specials)--> text --(apertus encode)--> apertus ids + [EOS]
EOS (apertus </s> = 2) is appended as the document separator (for --eod-mask-loss).

One worker per shard writes a partition; partitions are merged in order into the
final prefix. Reads parquet in batches to keep per-worker memory small.

    python retokenize_climbmix.py <N_SHARDS> <OUT_PREFIX>
"""
import os
import sys
import time
import multiprocessing as mp

import numpy as np
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from megatron.core.datasets.indexed_dataset import (
    IndexedDatasetBuilder, get_bin_path, get_idx_path,
)

SHARD_DIR = "/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small"
AP_PATH = "/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/apertus_emu3.5_wavtok"
EOS = 2          # apertus </s> document separator
READ_BATCH = 8000  # parquet rows per decode/encode batch (bounds memory)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # process-level parallelism instead

_gpt2 = None
_ap = None


def _init():
    global _gpt2, _ap
    _gpt2 = AutoTokenizer.from_pretrained("gpt2")
    _ap = AutoTokenizer.from_pretrained(AP_PATH, trust_remote_code=True)


def _process_shard(i):
    shard = os.path.join(SHARD_DIR, f"shard_{i}.tokenized.parquet")
    part = f"{OUT_PREFIX}.part{i:03d}"
    builder = IndexedDatasetBuilder(get_bin_path(part), dtype=np.int32)
    total = 0
    pf = pq.ParquetFile(shard)
    for batch in pf.iter_batches(batch_size=READ_BATCH, columns=["tokens"]):
        docs = batch.column("tokens").to_pylist()
        texts = _gpt2.batch_decode(docs, skip_special_tokens=True)
        enc = _ap(texts, add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids = ids + [EOS]
            builder.add_item(torch.IntTensor(ids))
            builder.end_document()
            total += len(ids)
    builder.finalize(get_idx_path(part))
    return i, total


def main():
    global OUT_PREFIX
    n_shards = int(sys.argv[1])
    OUT_PREFIX = sys.argv[2]
    os.makedirs(os.path.dirname(OUT_PREFIX), exist_ok=True)

    nproc = min(n_shards, max(1, (os.cpu_count() or 8) - 2))
    print(f"re-tokenizing {n_shards} shards with {nproc} workers -> {OUT_PREFIX}", flush=True)
    t0 = time.time()
    with mp.Pool(processes=nproc, initializer=_init) as pool:
        results = list(pool.imap_unordered(_process_shard, range(n_shards)))
    print(f"per-shard tokenization done in {(time.time()-t0)/60:.1f} min", flush=True)

    # Merge partitions in shard order into the final dataset.
    final = IndexedDatasetBuilder(get_bin_path(OUT_PREFIX), dtype=np.int32)
    grand = 0
    for i, t in sorted(results):
        final.add_index(f"{OUT_PREFIX}.part{i:03d}")
        grand += t
    final.finalize(get_idx_path(OUT_PREFIX))

    # Clean up partition files.
    for i, _ in results:
        for p in (get_bin_path(f"{OUT_PREFIX}.part{i:03d}"), get_idx_path(f"{OUT_PREFIX}.part{i:03d}")):
            if os.path.exists(p):
                os.remove(p)

    print(f"DONE: {grand:,} apertus tokens (~{grand/1e9:.2f}B) over {n_shards} shards "
          f"in {(time.time()-t0)/60:.1f} min -> {OUT_PREFIX}.bin/.idx", flush=True)


if __name__ == "__main__":
    main()
