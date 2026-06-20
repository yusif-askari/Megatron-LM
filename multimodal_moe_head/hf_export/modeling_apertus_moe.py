"""HF modeling for the two-expert modality-routed Apertus output head.

`ApertusMoEForCausalLM` reuses the stock `ApertusModel` backbone unchanged and
replaces only the output head with the trained MoE head:

    router  : Linear(hidden, 2)                  -> per-token expert choice
    text_head: Linear(hidden, text_vocab_size)   -> logits over [0, text_vocab)
    va_head : Linear(hidden, va_vocab_size)       -> logits over [text_vocab, vocab)

Forward reproduces the model's actual (per-token, exclusive) routing and emits a
standard `[B, S, vocab_size]` logits tensor so lm-evaluation-harness can score it:
each token's logits come ONLY from its routed expert; the other modality's vocab
range is masked to -inf. Routing uses the learned router's argmax (inference
behaviour) -- there is no teacher forcing here. A text token that the router
misroutes to the VA expert therefore gets -inf on the true (text) token, which
correctly penalizes routing errors (faithful eval of the deployed model).

Loaded via auto_map + trust_remote_code; the eval harness needs no changes.
"""

import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation import GenerationMixin
from transformers.models.apertus.modeling_apertus import (
    ApertusModel,
    ApertusPreTrainedModel,
)

from .configuration_apertus_moe import ApertusMoEConfig


class ApertusMoEForCausalLM(ApertusPreTrainedModel, GenerationMixin):
    config_class = ApertusMoEConfig
    # Untied: the routed heads do not share the embedding (different vocabs).
    _tied_weights_keys = {}

    def __init__(self, config: ApertusMoEConfig):
        super().__init__(config)
        self.model = ApertusModel(config)
        self.text_vocab_size = config.text_vocab_size
        self.vocab_size = config.vocab_size
        self.va_vocab_size = config.vocab_size - config.text_vocab_size

        self.router = nn.Linear(config.hidden_size, 2, bias=False)
        self.text_head = nn.Linear(config.hidden_size, self.text_vocab_size, bias=False)
        self.va_head = nn.Linear(config.hidden_size, self.va_vocab_size, bias=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        )
        h = hidden_states[:, slice_indices, :]

        # Per-token routing (learned router argmax) + gated, full-vocab logits.
        pick_text = self.router(h).argmax(dim=-1) == 0          # [B, S] True => text expert
        logits = torch.cat([self.text_head(h), self.va_head(h)], dim=-1)  # [B, S, vocab]
        neg = torch.finfo(logits.dtype).min
        # text-routed tokens: mask the VA vocab range; VA-routed: mask the text range.
        logits[..., self.text_vocab_size:] = logits[..., self.text_vocab_size:].masked_fill(
            pick_text.unsqueeze(-1), neg
        )
        logits[..., : self.text_vocab_size] = logits[..., : self.text_vocab_size].masked_fill(
            (~pick_text).unsqueeze(-1), neg
        )

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["ApertusMoEForCausalLM"]
