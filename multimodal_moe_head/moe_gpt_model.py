"""MoEGPTModel — GPTModel subclass with the two-expert MoE output head.

Drop-in replacement for GPTModel on post-process ranks.  The standard
ColumnParallelLinear output layer is replaced by MoEOutputHead, which routes
tokens to a text expert or a vision/audio expert before computing per-token
cross-entropy loss.

The router auxiliary loss is attached to the autograd graph via
AuxLossAutoScaler — a zero-value-impact custom Function that fires
router_loss.backward(1.0) during the main backward pass without inflating
the reported LM loss scalar.
"""

from typing import Optional

import torch
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

from multimodal_moe_head.config import MoEOutputHeadConfig
from multimodal_moe_head.integration import build_moe_output_head


class AuxLossAutoScaler(torch.autograd.Function):
    """Attach an auxiliary loss to the autograd graph without changing the output value.

    During forward: returns `output` unchanged.
    During backward: passes gradients through to `output` normally, and sends
    a gradient of 1.0 to `aux_loss` so it backprops independently.

    This mirrors the MTPLossAutoScaler pattern used by Megatron for multi-token
    prediction auxiliary losses.
    """

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _aux_loss, = ctx.saved_tensors
        return grad_output, torch.ones_like(_aux_loss)


class MoEGPTModel(GPTModel):
    """GPTModel with the two-expert modality-routed output head.

    The only behavioural difference from GPTModel is the post-process stage:
    instead of a single ColumnParallelLinear projection over the full vocab,
    this model routes each token to a text or vision/audio expert and returns
    the resulting per-token cross-entropy loss [b, s] — the same shape that
    loss_func in pretrain_gpt.py already expects.
    """

    def __init__(
        self,
        *args,
        head_config: MoEOutputHeadConfig,
        **kwargs,
    ):
        # Embedding weights cannot be shared with the MoE head because the
        # experts have different (smaller) vocab sizes.
        kwargs['share_embeddings_and_output_weights'] = False
        super().__init__(*args, **kwargs)

        if self.post_process:
            # Free the full-vocab ColumnParallelLinear that GPTModel just built,
            # then replace it with the two-expert head.
            del self.output_layer
            self.output_layer = build_moe_output_head(
                self.config, head_config, tp_group=self.pg_collection.tp
            )

        # Cached by _postprocess for TensorBoard logging in loss_func.
        self._moe_router_loss: Optional[torch.Tensor] = None
        self._moe_head_stats: Optional[dict] = None

    def _postprocess(
        self,
        hidden_states,
        input_ids,
        position_ids,
        labels,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        mtp_in_postprocess=None,
        loss_mask=None,
        decoder_input=None,
        attention_mask=None,
        inference_params=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        runtime_gather_output=None,
        extra_block_kwargs=None,
        inference_context=None,
    ):
        if not self.post_process:
            return hidden_states

        from megatron.training import get_args
        current_step = get_args().curr_iteration

        result = self.output_layer(
            hidden_states,
            labels=labels,
            current_step=current_step,
            loss_mask=loss_mask,
        )

        if labels is None:
            # Autoregressive generation is not yet supported for this head.
            # Stage-1 pretraining never reaches this path (labels are always
            # provided during training).
            raise NotImplementedError(
                "MoEGPTModel does not support generation yet. "
                "labels=None is only expected during inference."
            )

        lm_loss = result.lm_loss  # [b, s] per-token cross-entropy

        # Attach the router CE loss to the autograd graph so it backprops
        # alongside the LM loss without changing the reported loss value.
        if result.router_loss is not None:
            coeff = self.output_layer.head_config.router_loss_coeff
            lm_loss = AuxLossAutoScaler.apply(lm_loss, coeff * result.router_loss)

        # Cache for logging in loss_func (detach — we only want the scalar value).
        self._moe_router_loss = (
            result.router_loss.detach() if result.router_loss is not None else None
        )

        # Expert utilization and router accuracy — logged per-rank, averaged across DP.
        # flat_labels layout matches head.py: labels [b,s] → transpose → [s,b] → view(-1) → [s*b].
        N = result.routing_decision.numel()
        if N > 0:
            text_frac = torch.tensor(
                result.text_token_indices.numel() / N,
                dtype=torch.float32, device=lm_loss.device,
            )
            va_frac = torch.tensor(
                result.va_token_indices.numel() / N,
                dtype=torch.float32, device=lm_loss.device,
            )
            flat_labels = labels.t().contiguous().view(-1)  # [s*b], same order as routing_decision
            text_vocab_size = self.output_layer.head_config.text_vocab_size
            gt_modality = (flat_labels >= text_vocab_size).long()
            valid = flat_labels >= 0
            if valid.any():
                router_acc = (result.routing_decision[valid] == gt_modality[valid]).float().mean()
            else:
                router_acc = torch.zeros(1, device=lm_loss.device).squeeze()
            self._moe_head_stats = {
                'moe_expert0_frac': text_frac.detach(),
                'moe_expert1_frac': va_frac.detach(),
                'moe_router_accuracy': router_acc.detach(),
            }
        else:
            self._moe_head_stats = None

        return lm_loss  # [b, s] — same format as standard GPTModel training return

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        """Sharded state dict that tolerates the MoE output head.

        GPTModel -> LanguageModule.sharded_state_dict assumes a single
        `output_layer.weight` tensor (to tie with embeddings or to mark
        allow_shape_mismatch). Our head replaces that with
        `output_layer.router.weight` and `output_layer.experts.projections.*`,
        so that code path raises KeyError('output_layer.weight').

        We bypass LanguageModule's output-layer logic by calling MegatronModule's
        default recursive implementation directly (which produces the correct
        MoE-head keys), then reapply GPTModel's only other relevant step: dropping
        the legacy `output_layer._extra_state`. Embedding/output weights are never
        tied here (share_embeddings_and_output_weights is forced False), and MTP
        is unused, so nothing else from the overridden methods is needed.
        """
        from megatron.core.transformer.module import MegatronModule

        sharded_state_dict = MegatronModule.sharded_state_dict(
            self, prefix, sharded_offsets, metadata
        )

        output_layer_extra_state_key = f'{prefix}output_layer._extra_state'
        output_extra_state = sharded_state_dict.pop(output_layer_extra_state_key, None)
        assert not (
            output_extra_state and output_extra_state.data
        ), f'Expected output layer extra state to be empty, got: {output_extra_state}'

        return sharded_state_dict
