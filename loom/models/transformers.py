"""Shared wrapper and initialization for optional Hugging Face causal language models."""

from importlib.metadata import version

import torch
from torch import Tensor

from . import BenchmarkLM


def transformers_library():
    try:
        import transformers
    except ImportError as error:
        raise ImportError(
            "Install the models extra to run Transformers model presets"
        ) from error
    return transformers


def random_causal_lm(config, device, dtype):
    # Initialize weights directly on the target device in the requested dtype.
    with torch.device(device):
        return transformers_library().AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="eager"
        )


class TransformersLM(BenchmarkLM):
    def __init__(self, causal_lm):
        super().__init__()
        self.transformers_version = version("transformers")
        self.pad_token_id = causal_lm.config.pad_token_id or 0
        self.model = causal_lm.model
        self.lm_head = causal_lm.lm_head
        self.vocab_size = causal_lm.config.vocab_size
        self.max_seq_len = causal_lm.config.max_position_embeddings

    @property
    def backbone(self):
        return self.model

    def forward_hidden(self, input_ids: Tensor, *, packed=None) -> Tensor:
        if packed is not None:
            raise ValueError("packed documents require GPT-OSS varlen FA4 attention")
        return self.backbone(input_ids=input_ids, use_cache=False).last_hidden_state

    def estimate_flops(self, sequence_lengths):
        from ..flops import transformers_model_flops

        return transformers_model_flops(self, sequence_lengths)
