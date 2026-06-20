"""Stage 1 of MoE-head checkpoint conversion: torch-dist -> torch (merged).

Identical to scripts/conversion/torchdist_2_torch.py EXCEPT it builds the model
with the MoE-head builder (moe_gpt_builder) instead of the standard gpt_builder,
so the custom two-expert output head (experts.projections.0/1.weight,
router.weight) loads correctly and the EP=2 sharding is merged onto a single
rank (run with --expert-model-parallel-size 1).

Run from the Megatron-LM repo root, e.g.:

    PYTHONPATH=$PWD torchrun --nproc-per-node 1 \
        multimodal_moe_head/hf_export/torchdist_2_torch_moe.py \
        --bf16 --load=<MOE_CKPT_DIR> --ckpt-step=<IT> \
        --ckpt-convert-save=<OUT_TORCH_DIR> \
        --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
        --expert-model-parallel-size 1 --num-experts 2 --moe-output-head

The produced torch checkpoint feeds the rest of the pipeline (see CONVERSION.md).
"""
from functools import partial

from megatron.core.enums import ModelType
from megatron.training.training import setup_model_and_optimizer
from megatron.training.initialize import initialize_megatron
from megatron.training.global_vars import get_args
from megatron.core.tokenizers.text.utils.build_tokenizer import build_tokenizer
from megatron.training.tokenizer.tokenizer_omni_metadata import (
    populate_omni_metadata_from_tokenizer,
)
from model_provider import model_provider
from gpt_builders import moe_gpt_builder
from pretrain_gpt import add_moe_head_args


def main():
    args_defaults = {
        "transformer_impl": "transformer_engine",
        "use_checkpoint_args": True,
        "ckpt_format": "torch_dist",
        "ckpt_convert_format": "torch",
        "no_load_rng": True,
        "no_load_optim": True,
        "no_save_optim": True,
        "untie_embeddings_and_output_weights": True,
        "exit_on_missing_checkpoint": True,
        # fake args
        "micro_batch_size": 1,
        "train_iters": 1,
        "lr": 0.0,
    }
    # add_moe_head_args registers --moe-output-head etc. so the CLI flags parse.
    initialize_megatron(extra_args_provider=add_moe_head_args, args_defaults=args_defaults)
    args = get_args()
    assert args.load is not None, "You must specify --load"
    assert args.ckpt_convert_save is not None, "You must specify --ckpt-convert-save"
    # Populate base_vocab_size / modality offsets from the tokenizer. moe_gpt_builder
    # derives the text/VA vocab split from base_vocab_size; on the training path this
    # is set in core_gpt_dataset_config_from_args, which conversion never hits, so the
    # model would otherwise be built with text_vocab == padded_vocab (va_vocab == 0).
    tokenizer = build_tokenizer(args)
    populate_omni_metadata_from_tokenizer(args, tokenizer)
    setup_model_and_optimizer(partial(model_provider, moe_gpt_builder), ModelType.encoder_or_decoder)


if __name__ == "__main__":
    main()
