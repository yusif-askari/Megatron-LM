"""HF config for the two-expert modality-routed Apertus output head.

`ApertusMoEConfig` is a thin extension of the stock `ApertusConfig`: identical
backbone fields, plus the text/vision-audio vocab split that the routed output
head needs. The embedding still spans the full vocab (`vocab_size`); only the
OUTPUT is split into a text head `[0, text_vocab_size)` and a vision/audio head
`[text_vocab_size, vocab_size)`, gated per token by a learned router.

Shipped inside the converted checkpoint and referenced via `auto_map` +
`trust_remote_code=True`, so lm-eval-harness / AutoModel load this class.
"""

from transformers.models.apertus.configuration_apertus import ApertusConfig


class ApertusMoEConfig(ApertusConfig):
    model_type = "apertus_moe"

    def __init__(self, text_vocab_size: int = 131072, **kwargs):
        super().__init__(**kwargs)
        # Output-vocab boundary: ids < text_vocab_size -> text expert,
        # ids >= text_vocab_size -> vision/audio expert. Total output vocab is
        # self.vocab_size (the embedding/full padded vocab).
        self.text_vocab_size = text_vocab_size

    @property
    def va_vocab_size(self) -> int:
        return self.vocab_size - self.text_vocab_size


__all__ = ["ApertusMoEConfig"]
